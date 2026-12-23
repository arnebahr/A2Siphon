"""Forecast whether the temporary siphon (-100 m) of the Tanne à Paccot (A2) is open.

Model: gradient boosting trained on ~27 years of weather (Open-Meteo / ERA5, Col des Glières) to predict the Fier
proxy (daily flow at Dingy-Saint-Clair < SIPHON_CUTOFF), then calibrated on the real siphon water level measured by
the luirographe in 2012-2013 (digitized). Uncertainty: bootstrap over training years and calibration months
(model uncertainty) x weather-forecast ensemble members (weather uncertainty).
"""
from __future__ import annotations

import json
import pickle
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

LAT, LON = 45.96637, 6.3395          # Col des Glières
STATION = "V121401001"               # Fier at Dingy-Saint-Clair
SIPHON_CUTOFF = 8.0                  # m³/s, Fier proxy: open if below (best match with the real siphon)
SIPHON_HEIGHT = 1.10                 # m, siphon closed when water above this
START = "2000-01-01"
SIPHON_PERIOD = ("2012-01-01", "2013-07-31")   # kept out of proxy training, used for calibration
DATA_DIR = Path(__file__).resolve().parent / "data"
SIPHON_IMG = DATA_DIR / "luirographe_2012-2013.jpg"   # "2012-2013 courbe complète.jpg" from the club report
ENSEMBLE_MODELS = ["ecmwf_ifs025", "icon_seamless", "gfs_seamless", "gem_global"]
# Points spread over the Fier catchment above Dingy-Saint-Clair (each in its own ~9 km reanalysis cell).
# Their mean weather drives the river forecast. The siphon model uses the Col des Glières point only: adding the
# catchment mean did not improve it in tests (it already sees the measured Fier flow).
CATCHMENT = {"glieres": (45.96637, 6.3395), "la_clusaz": (45.905, 6.424), "grand_bornand": (45.975, 6.46),
             "thones": (45.882, 6.325), "manigod": (45.84, 6.40)}
CATCH_VARS = {"precipitation_sum": "precip", "snowfall_sum": "snowfall", "temperature_2m_mean": "temp",
              "temperature_2m_max": "tmax", "snow_depth_mean": "snowdepth"}

DAILY_VARS = ["precipitation_sum", "rain_sum", "snowfall_sum",
              "temperature_2m_mean", "temperature_2m_max", "temperature_2m_min"]
RENAME = {"precipitation_sum": "precip", "rain_sum": "rain", "snowfall_sum": "snowfall",
          "temperature_2m_mean": "temp", "temperature_2m_max": "tmax", "temperature_2m_min": "tmin"}


# ---------------------------------------------------------------- data access
def get_json(url: str, params: dict, tries: int = 6):
    """GET JSON; waits and retries when the free API rate-limits (HTTP 429), on server errors (5xx)
    and on network trouble (timeouts, refused or reset connections, empty or cut-off replies)."""
    import time
    import urllib.error
    for i in range(tries):
        try:
            with urllib.request.urlopen(url + "?" + urllib.parse.urlencode(params), timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if (e.code != 429 and e.code < 500) or i == tries - 1:
                raise
            time.sleep(30 * (i + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            if i == tries - 1:
                raise
            time.sleep(30 * (i + 1))


def openmeteo_daily(url: str, **params) -> pd.DataFrame:
    """Daily weather + daily mean snow depth, indexed by UTC date."""
    js = get_json(url, dict(latitude=LAT, longitude=LON, daily=",".join(DAILY_VARS),
                            hourly="snow_depth", timezone="UTC", **params))
    d = pd.DataFrame(js["daily"]).rename(columns=RENAME)
    d["time"] = pd.to_datetime(d["time"])
    d = d.set_index("time")
    h = pd.DataFrame(js["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    d["snowdepth"] = h.set_index("time")["snow_depth"].resample("D").mean()
    return d


def hubeau_flow(start: str, end: str | None = None) -> pd.Series:
    """Daily mean flow of the Fier in m³/s (Hub'Eau reports l/s)."""
    params = dict(code_entite=STATION, grandeur_hydro_elab="QmnJ", date_debut_obs_elab=start,
                  size=20000, fields="date_obs_elab,resultat_obs_elab")
    if end:
        params["date_fin_obs_elab"] = end
    rows = get_json("https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab", params)["data"]
    s = pd.Series({pd.Timestamp(r["date_obs_elab"]): r["resultat_obs_elab"] for r in rows}, name="flow", dtype=float)
    return (s / 1000).sort_index()


def hubeau_flow_realtime(start: str) -> pd.Series:
    """Provisional daily mean flow (m³/s) from Hub'Eau's real-time readings (every 5 min, kept about a month).

    The daily means (obs_elab) for a day appear only the next morning (~05:45 UTC) or later, so runs after midnight
    would lack yesterday's flow. Only days covered by readings for at least 20 h are returned.
    """
    rows = get_json("https://hubeau.eaufrance.fr/api/v2/hydrometrie/observations_tr",
                    dict(code_entite=STATION, grandeur_hydro="Q", date_debut_obs=start, size=20000, sort="asc",
                         fields="date_obs,resultat_obs"))["data"]
    if not rows:
        return pd.Series(dtype=float, name="flow")
    s = pd.Series({pd.Timestamp(r["date_obs"]).tz_convert("UTC").tz_localize(None): r["resultat_obs"] for r in rows},
                  dtype=float).sort_index()
    hourly = s.resample("h").mean()
    covered = hourly.notna().resample("D").sum() >= 20
    return (hourly.resample("D").mean()[covered] / 1000).rename("flow")


def load_history(refresh: bool = False) -> pd.DataFrame:
    """Daily weather + Fier flow since START on a complete calendar (missing days = NaN). Cached in data/."""
    DATA_DIR.mkdir(exist_ok=True)
    wf, ff = DATA_DIR / "weather_glieres.csv", DATA_DIR / "flow_V121401001.csv"
    if refresh or not wf.exists():
        end = (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        openmeteo_daily("https://archive-api.open-meteo.com/v1/archive", start_date=START, end_date=end).to_csv(wf)
    if refresh or not ff.exists():
        hubeau_flow(START).to_csv(ff)
    w = pd.read_csv(wf, index_col=0, parse_dates=True)
    f = pd.read_csv(ff, index_col=0, parse_dates=True)["flow"]
    days = pd.date_range(max(w.index.min(), f.index.min()), min(w.index.max(), f.index.max()), freq="D")
    return w.reindex(days).join(f.reindex(days))


def digitize_luirographe(path: Path = SIPHON_IMG) -> pd.DataFrame:
    """Daily min/mean/max siphon water height (m) digitized from the 2012-2013 luirographe plot."""
    from PIL import Image
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    blue = (b - np.maximum(r, g)) > 50            # anti-aliased blue curve
    blue[:130, 1380:] = False                     # legend box
    Y9, Ym1 = 93, 560                             # pixel rows of the 9 m and -1 m gridlines
    X0, X1 = 218, 1520                            # pixel columns of 01-Feb-2012 and 15-Jun-2013
    t0, t1 = pd.Timestamp("2012-02-01"), pd.Timestamp("2013-06-15")
    height = lambda y: 9 + (y - Y9) * (-1 - 9) / (Ym1 - Y9)
    cols = []
    for x in range(X0 + 1, X1):
        ys = np.flatnonzero(blue[:, x])
        if len(ys):
            cols.append((t0 + (x - X0) / (X1 - X0) * (t1 - t0), height(ys.max()), height(np.median(ys)), height(ys.min())))
    c = pd.DataFrame(cols, columns=["time", "h_min", "h_med", "h_max"]).set_index("time")
    c = c[((c.index >= "2012-02-21") & (c.index < "2012-10-01")) | ((c.index >= "2012-11-01") & (c.index < "2013-06-15"))]
    d = c.resample("D").agg({"h_min": "min", "h_med": "mean", "h_max": "max"}).dropna()
    d.columns = ["height_min_m", "height_mean_m", "height_max_m"]
    d["closed"] = d["height_max_m"] > SIPHON_HEIGHT    # flooded at any time of the day
    return d


def _catchment_daily(url: str, variables=tuple(CATCH_VARS), **params) -> pd.DataFrame:
    """Daily weather averaged over the CATCHMENT points (one multi-location request)."""
    js = get_json(url, dict(latitude=",".join(str(p[0]) for p in CATCHMENT.values()),
                            longitude=",".join(str(p[1]) for p in CATCHMENT.values()),
                            daily=",".join(variables), timezone="UTC", **params))
    frames = []
    for loc in (js if isinstance(js, list) else [js]):
        d = pd.DataFrame(loc["daily"]).rename(columns=CATCH_VARS)
        d["time"] = pd.to_datetime(d["time"])
        frames.append(d.set_index("time"))
    return sum(frames) / len(frames)


def load_catchment(refresh: bool = False) -> pd.DataFrame:
    """Catchment-mean daily weather since START (cached in data/catchment_mean.csv)."""
    cf = DATA_DIR / "catchment_mean.csv"
    if refresh or not cf.exists():
        end = (pd.Timestamp.today().normalize() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        parts = [_catchment_daily("https://archive-api.open-meteo.com/v1/archive", start_date=f"{y}-01-01",
                                  end_date=min(f"{y + 9}-12-31", end))
                 for y in range(int(START[:4]), int(end[:4]) + 1, 10)]  # 10-year chunks keep requests light
        pd.concat(parts).to_csv(cf)
    return pd.read_csv(cf, index_col=0, parse_dates=True)


def with_weather(df: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Copy of df with its weather columns replaced by those of w (same dates)."""
    out = df.copy()
    cols = [c for c in CATCH_VARS.values() if c in w]
    out[cols] = w[cols].reindex(df.index)
    return out


# ---------------------------------------------------------------- features
def make_features(d: pd.DataFrame, h: int, use_fc: bool = True) -> pd.DataFrame:
    """Features known on the morning of day t (row t) for predicting day t+h.

    Uses weather up to t-1, Fier flow up to t-1 and the (forecast) precipitation / max temperature of t..t+h.
    """
    X = pd.DataFrame(index=d.index)
    past = d["precip"].shift(1)
    for n in [1, 2, 3, 7, 14, 30]:
        X[f"rain_past_{n}d"] = past.rolling(n).sum()
    for k in [0.7, 0.9]:
        X[f"api_{k}"] = past.ewm(alpha=1 - k).mean()
    X["snowdepth"] = d["snowdepth"].shift(1)
    X["dsnow_7d"] = d["snowdepth"].shift(1) - d["snowdepth"].shift(8)
    X["temp_7d"] = d["temp"].shift(1).rolling(7).mean()
    doy = d.index.day_of_year
    X["season_sin"], X["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    for j in range(h + 1 if use_fc else 0):
        X[f"fc_precip_d{j}"] = d["precip"].shift(-j)
        X[f"fc_tmax_d{j}"] = d["tmax"].shift(-j)
    X["logflow_yday"] = np.log(d["flow"].shift(1))
    X["dlogflow_yday"] = X["logflow_yday"] - np.log(d["flow"].shift(2))
    X["logflow_min7"] = np.log(d["flow"].shift(1).rolling(7).min())
    return X


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _gb(seed=0):
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                          min_samples_leaf=30, random_state=seed)


# ---------------------------------------------------------------- training
def train(df: pd.DataFrame, siphon: pd.DataFrame, horizons=range(14), n_boot: int = 15, seed: int = 0) -> dict:
    """Per horizon: n_boot (proxy model, siphon calibration) pairs + out-of-sample siphon validation."""
    rng = np.random.default_rng(seed)
    in_siphon_period = (df.index >= SIPHON_PERIOD[0]) & (df.index <= SIPHON_PERIOD[1])
    years = np.unique(df.index.year[~in_siphon_period])
    siphon_open = (~siphon["closed"]).astype(float)
    out = {"horizons": list(horizons), "models": {}, "validation": {}}
    for h in horizons:
        X = make_features(df, h)
        f_target = df["flow"].shift(-h)
        y_proxy = (f_target < SIPHON_CUTOFF).astype(float).where(f_target.notna())
        ok = X.notna().all(axis=1)
        tr_all = ok & y_proxy.notna() & ~in_siphon_period
        y_sip = siphon_open.reindex(df.index).shift(-h)      # real siphon on day t+h
        cal_rows = ok & y_sip.notna()
        Xc, yc = X[cal_rows], y_sip[cal_rows]
        months = yc.index.to_period("M")
        pairs = []
        for b in range(n_boot):
            if b == 0:                                       # b=0: the un-resampled "best estimate" model
                tr_idx = np.flatnonzero(tr_all)
                cal_idx = np.arange(len(yc))
            else:                                            # block bootstrap: whole years / whole months
                yrs = rng.choice(years, len(years), replace=True)
                tr_idx = np.concatenate([np.flatnonzero(tr_all & (df.index.year == y)) for y in yrs])
                ms = rng.choice(months.unique(), len(months.unique()), replace=True)
                cal_idx = np.concatenate([np.flatnonzero(months == m) for m in ms])
            m = _gb(seed + b).fit(X.iloc[tr_idx], y_proxy.iloc[tr_idx])
            z = _logit(m.predict_proba(Xc)[:, 1]).reshape(-1, 1)
            cal = LogisticRegression().fit(z[cal_idx], yc.iloc[cal_idx])
            pairs.append((m, cal))
            if b == 0:
                # reference without any weather forecast (lower bound of skill; perfect forecast = upper bound)
                Xn = make_features(df, h, use_fc=False)
                mn = _gb(seed).fit(Xn.iloc[tr_idx], y_proxy.iloc[tr_idx])
                out["validation"][h] = pd.DataFrame({"y": yc, "p_proxy": m.predict_proba(Xc)[:, 1],
                                                     "p_nofc": mn.predict_proba(Xn.loc[yc.index])[:, 1]})
        out["models"][h] = pairs
    out["trained_on"] = str(df.index.max().date())
    return out


def validation_table(trained: dict) -> pd.DataFrame:
    """Out-of-sample skill on the real siphon (2012-2013, unseen by the proxy model).

    Calibrated probabilities use month-blocked cross-validation (one fold per measured month, 16) so they are not in-sample.
    """
    from sklearn.metrics import roc_auc_score, brier_score_loss
    def cv_cal(p, v):
        z = _logit(p).reshape(-1, 1)
        months = v.index.to_period("M")
        p_cal = np.zeros(len(v))
        for m in months.unique():
            te = months == m
            p_cal[te] = LogisticRegression().fit(z[~te], v["y"][~te]).predict_proba(z[te])[:, 1]
        return p_cal

    rows = []
    for h, v in trained["validation"].items():
        y = v["y"].to_numpy()
        p_cal = cv_cal(v["p_proxy"].to_numpy(), v)
        row = dict(days_ahead=h, n=len(v), accuracy=((p_cal > 0.5) == y).mean(),
                   auc=roc_auc_score(y, p_cal), brier=brier_score_loss(y, p_cal))
        if "p_nofc" in v:
            p_n = cv_cal(v["p_nofc"].to_numpy(), v)
            row["accuracy_no_forecast"] = ((p_n > 0.5) == y).mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("days_ahead")


def quality_summary(trained: dict, siphon: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Plain-language quality numbers on the real siphon (2012-2013), all out of sample.

    For each lead time: accuracy with a perfect weather forecast (upper bound) and with no forecast at all
    (lower bound), each with a 90 % range from resampling whole months (days within a flood are not independent);
    simple baselines; and go/no-go reliability (how often the siphon was really open when P(open) >= threshold).
    """
    rng = np.random.default_rng(seed)

    def cv_cal(p, v):
        z = _logit(p).reshape(-1, 1)
        months = v.index.to_period("M")
        out = np.zeros(len(v))
        for m in months.unique():
            te = months == m
            out[te] = LogisticRegression().fit(z[~te], v["y"][~te]).predict_proba(z[te])[:, 1]
        return out

    so = (~siphon["closed"]).astype(float)
    res = {"days": int(len(so)), "share_open": float(so.mean()),
           "events": int(((siphon["closed"].astype(int).diff() == 1)).sum()),
           "always_open": float(max(so.mean(), 1 - so.mean())),
           "month_guess": float(((so.groupby(so.index.month).transform("mean") > .5) == so).mean()),
           "by_horizon": []}
    for h, v in trained["validation"].items():
        y = v["y"].to_numpy()
        months = v.index.to_period("M").to_numpy()
        um = np.unique(months)
        row = {"h": int(h)}
        for key, col in [("perfect", "p_proxy"), ("no_fc", "p_nofc")]:
            if col not in v:
                continue
            p = cv_cal(v[col].to_numpy(), v)
            hit = (p > .5) == y
            boots = []
            for _ in range(n_boot):
                pick = rng.choice(um, len(um))
                idx = np.concatenate([np.flatnonzero(months == m) for m in pick])
                boots.append(hit[idx].mean())
            row[key] = dict(acc=float(hit.mean()), lo=float(np.quantile(boots, .05)), hi=float(np.quantile(boots, .95)),
                            missed_closed=float(((p > .5) & (y == 0)).sum() / max((y == 0).sum(), 1)),
                            false_alarm=float(((p <= .5) & (y == 1)).sum() / max((y == 1).sum(), 1)))
            if key == "perfect":
                row["go"] = []
                for thr in (0.5, 0.7, 0.8, 0.9):
                    go = p >= thr
                    if go.sum():
                        row["go"].append(dict(thr=thr, days_go=float(go.mean()), really_open=float(y[go].mean()),
                                              n=int(go.sum())))
        res["by_horizon"].append(row)
    return res


def load_or_train(refresh_data=False, retrain=False, n_boot=15, horizons=range(14)) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    df = load_history(refresh=refresh_data)
    siphon = digitize_luirographe()
    cache = DATA_DIR / "siphon_models.pkl"
    trained = None
    if cache.exists() and not retrain and not refresh_data:
        try:
            trained = pickle.loads(cache.read_bytes())
        except Exception:                                    # e.g. cache from another scikit-learn version
            trained = None
    if trained is not None:
        if (trained["horizons"] == list(horizons) and len(trained["models"][0]) == n_boot
                and "p_nofc" in trained["validation"][0]):
            if trained.get("flow_inputs") != "catchment":
                trained["flow"] = train_flow(with_weather(df, load_catchment()), horizons)
                trained["flow_inputs"] = "catchment"
                cache.write_bytes(pickle.dumps(trained))
            return trained, df, siphon
    trained = train(df, siphon, horizons, n_boot)
    trained["flow"] = train_flow(with_weather(df, load_catchment(refresh_data)), horizons)
    trained["flow_inputs"] = "catchment"
    cache.write_bytes(pickle.dumps(trained))
    return trained, df, siphon


# ---------------------------------------------------------------- live forecast
def recent_history(days: int = 31) -> pd.DataFrame:
    """Last `days` days of weather (archive, last days from the forecast model) + today, and Fier flow up to yesterday."""
    today = pd.Timestamp.today().normalize()
    start = today - pd.Timedelta(days=days)
    fc = openmeteo_daily("https://api.open-meteo.com/v1/forecast", past_days=days, forecast_days=1)
    # Prefer the archive (same source as the training data); it lags a few days behind.
    arch = openmeteo_daily("https://archive-api.open-meteo.com/v1/archive",
                           start_date=start.strftime("%Y-%m-%d"),
                           end_date=(today - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    arch = arch.dropna(subset=["precip", "temp"])
    w = arch.combine_first(fc).loc[start:today]
    if len(arch):
        # The forecast model's snow depth is biased vs. the archive: continue the archive value with the
        # forecast model's day-to-day changes instead of switching to its absolute value.
        last = arch.index.max()
        later = w.index > last
        delta = fc["snowdepth"].reindex(w.index[later]) - fc["snowdepth"].get(last, np.nan)
        w.loc[later, "snowdepth"] = (arch.loc[last, "snowdepth"] + delta).clip(lower=0).to_numpy()
    f = hubeau_flow((start - pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    # Days up to yesterday without a published daily mean yet: use the mean of the real-time readings.
    want = pd.date_range(f.index.max() + pd.Timedelta(days=1) if len(f) else start, today - pd.Timedelta(days=1))
    provisional = []
    if len(want):
        try:
            rt = hubeau_flow_realtime(want[0].strftime("%Y-%m-%d"))
            fill = rt.reindex(want).dropna()
            f = pd.concat([f, fill]).sort_index()
            provisional = [str(d.date()) for d in fill.index]
        except Exception as e:                                # keep going; the check below reports the gap
            print(f"real-time Fier readings unavailable: {e}")
    out = w.join(f.reindex(w.index))
    out.attrs["flow_provisional"] = provisional
    out.attrs["archive_until"] = str(arch.index.max().date()) if len(arch) else None
    return out


def recent_catchment(hist: pd.DataFrame) -> pd.DataFrame:
    """hist (Glières weather + flow) with its weather replaced by the catchment mean for the same days."""
    start, end = hist.index.min(), hist.index.max()
    arch = _catchment_daily("https://archive-api.open-meteo.com/v1/archive", start_date=start.strftime("%Y-%m-%d"),
                            end_date=(end - pd.Timedelta(days=1)).strftime("%Y-%m-%d")).dropna(subset=["precip"])
    fc = _catchment_daily("https://api.open-meteo.com/v1/forecast", past_days=(end - start).days, forecast_days=1,
                          variables=[k for k in CATCH_VARS if k != "snow_depth_mean"])
    w = arch.combine_first(fc).reindex(hist.index)
    w["snowdepth"] = w["snowdepth"].ffill()          # the forecast API has no daily snow depth: carry the last value
    return with_weather(hist, w)


def ensemble_catchment(days: int = 8, models=ENSEMBLE_MODELS) -> dict[str, pd.DataFrame]:
    """Daily precipitation and max temperature per ensemble member, averaged over the CATCHMENT points."""
    members = {}
    for model in models:
        js = get_json("https://ensemble-api.open-meteo.com/v1/ensemble",
                      dict(latitude=",".join(str(p[0]) for p in CATCHMENT.values()),
                           longitude=",".join(str(p[1]) for p in CATCHMENT.values()),
                           hourly="precipitation,temperature_2m", models=model, forecast_days=days, timezone="UTC"))
        per_loc = []
        for loc in (js if isinstance(js, list) else [js]):
            h = pd.DataFrame(loc["hourly"])
            h["time"] = pd.to_datetime(h["time"])
            per_loc.append(h.set_index("time"))
        for col in [c for c in per_loc[0].columns if c.startswith("precipitation")]:
            suffix = col[len("precipitation"):]
            p = sum(h[col] for h in per_loc) / len(per_loc)
            t = sum(h["temperature_2m" + suffix] for h in per_loc) / len(per_loc)
            full_day = p.notna().resample("D").sum() == 24
            members[f"{model}/{suffix.lstrip('_') or 'control'}"] = pd.DataFrame(
                {"precip": p.resample("D").sum(min_count=24), "tmax": t.resample("D").max()})[full_day]
    return members


def ensemble_hourly(days: int = 8, models=ENSEMBLE_MODELS) -> dict[str, pd.DataFrame]:
    """Hourly ensemble forecast: {"precip"|"temp"|"snowfall"|"depth": DataFrame (UTC time x "model/member")}.

    "depth" (snow depth, m) is missing for ICON; its absolute level is biased low at this site, so use only its changes.
    """
    out = {"precip": {}, "temp": {}, "snowfall": {}, "depth": {}}
    api = {"precip": "precipitation", "temp": "temperature_2m", "snowfall": "snowfall", "depth": "snow_depth"}
    for model in models:
        js = get_json("https://ensemble-api.open-meteo.com/v1/ensemble",
                      dict(latitude=LAT, longitude=LON, hourly=",".join(api.values()),
                           models=model, forecast_days=days, timezone="UTC"))
        h = pd.DataFrame(js["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h = h.set_index("time")
        for col in [c for c in h.columns if c.startswith("precipitation")]:
            suffix = col[len("precipitation"):]
            name = f"{model}/{suffix.lstrip('_') or 'control'}"
            for key, var in api.items():
                if var + suffix in h:
                    out[key][name] = h[var + suffix]
    return {k: pd.DataFrame(v) for k, v in out.items()}


def ensemble_forecast(days: int = 8, models=ENSEMBLE_MODELS, hourly: dict | None = None) -> dict[str, pd.DataFrame]:
    """Daily precipitation sum and max temperature per ensemble member: {"model/member": DataFrame}."""
    hourly = hourly or ensemble_hourly(days, models)
    members = {}
    for name in hourly["precip"].columns:
        p, t = hourly["precip"][name], hourly["temp"][name]
        full_day = p.notna().resample("D").sum() == 24              # drop days the member does not fully cover
        members[name] = pd.DataFrame({"precip": p.resample("D").sum(min_count=24),
                                      "tmax": t.resample("D").max()})[full_day]
    return members


# ---------------------------------------------------------------- river (Fier) flow forecast
FLOW_QUANTILES = (0.1, 0.5, 0.9)


def train_flow(df: pd.DataFrame, horizons=range(14)) -> dict:
    """Quantile models of log(Fier flow) on day t+h, per horizon: {h: {q: model}}."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = {}
    for h in horizons:
        X = make_features(df, h)
        y = np.log(df["flow"].shift(-h))
        ok = X.notna().all(axis=1) & y.notna()
        out[h] = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, max_depth=4, learning_rate=0.05,
                                                    max_iter=300, min_samples_leaf=30, random_state=0).fit(X[ok], y[ok])
                  for q in FLOW_QUANTILES}
    return out


def predict_flow(flow_models: dict, hist: pd.DataFrame, members: dict[str, pd.DataFrame],
                 n_draw: int = 200, seed: int = 0) -> pd.DataFrame:
    """Pooled predictive distribution of the Fier flow per day over all ensemble members.

    Each member gives a log-normal (median q50, spread from q10..q90); samples of all members are pooled.
    """
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.today().normalize()
    samples = {}
    for name, fc in members.items():
        d = pd.concat([hist[hist.index < today], fc[fc.index >= today]]).sort_index()
        d = d[~d.index.duplicated(keep="last")]
        for h, qm in flow_models.items():
            day = today + pd.Timedelta(days=h)
            if day not in fc.index:
                continue
            x = make_features(d, h).loc[[today]]
            if x.isna().any(axis=1).iloc[0]:
                continue
            q10, q50, q90 = (qm[q].predict(x)[0] for q in FLOW_QUANTILES)
            sigma = max((q90 - q10) / 2.563, 0.02)
            samples.setdefault(day, []).append(np.exp(rng.normal(q50, sigma, n_draw)))
    rows = []
    for day, arrs in sorted(samples.items()):
        a = np.concatenate(arrs)
        rows.append(dict(date=day, **{f"p{int(q * 100)}": np.quantile(a, q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                         p_below_cutoff=(a < SIPHON_CUTOFF).mean()))
    return pd.DataFrame(rows).set_index("date")


def flow_climatology(df: pd.DataFrame, dates, window: int = 7) -> pd.DataFrame:
    """Typical Fier flow for each calendar date (10/50/90 % over all years, +-window days of the year)."""
    f = df["flow"].dropna()
    doy = f.index.day_of_year.to_numpy()
    rows = []
    for d in dates:
        dd = np.abs(doy - d.day_of_year)
        sel = np.minimum(dd, 366 - dd) <= window
        v = f.to_numpy()[sel]
        rows.append(dict(date=d, p10=np.quantile(v, 0.1), p50=np.quantile(v, 0.5), p90=np.quantile(v, 0.9)))
    return pd.DataFrame(rows).set_index("date")


def hindcast(trained: dict, hist: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """Past `days` days estimated from the observed weather and river (h = 0 models): one row per (day, variant)."""
    today = pd.Timestamp.today().normalize()
    X = make_features(hist, 0)
    X = X.loc[(X.index >= today - pd.Timedelta(days=days)) & (X.index < today)].dropna()
    rows = []
    for b, (m, cal) in enumerate(trained["models"][0]):
        z = _logit(m.predict_proba(X)[:, 1])
        p = cal.predict_proba(z.reshape(-1, 1))[:, 1]
        rows += [dict(date=d, days_ahead=0, member="observed", model="observed", boot=b, p_open=pi, z=zi)
                 for d, pi, zi in zip(X.index, p, z)]
    return pd.DataFrame(rows)


def monthly_chance(trained: dict, hist: pd.DataFrame, siphon: pd.DataFrame) -> list[dict]:
    """Chance the siphon is open by calendar month.

    est: the h = 0 model (variant b = 0, calibrated) run on the observed weather and river of every day since 2000,
    averaged per year and month; mean and 10/90 % spread across years. Most of these days were in the proxy
    training set, so this is a description of the past, not a skill score.
    measured: share of open days per month in the 2012-2013 luirographe record (n = days measured).
    """
    m, cal = trained["models"][0][0]
    X = make_features(hist, 0).dropna()
    p = pd.Series(cal.predict_proba(_logit(m.predict_proba(X)[:, 1]).reshape(-1, 1))[:, 1], index=X.index)
    ym = p.groupby([p.index.year, p.index.month]).mean()
    ym = ym[p.groupby([p.index.year, p.index.month]).size() >= 20]
    so = (~siphon["closed"]).astype(float)
    out = []
    for mo in range(1, 13):
        v = ym.xs(mo, level=1)
        mm = so[so.index.month == mo]
        out.append(dict(m=mo, p=round(float(v.mean()), 3), lo=round(float(v.quantile(.1)), 3),
                        hi=round(float(v.quantile(.9)), 3), years=int(len(v)),
                        meas=round(float(mm.mean()), 3) if len(mm) else None, n=int(len(mm))))
    return out


def predict(trained: dict, hist: pd.DataFrame, members: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """P(siphon open) for every (target day, model variant, ensemble member).

    Also returns z, the logit of the variant's uncalibrated Fier-proxy probability (used for the water height).
    """
    today = pd.Timestamp.today().normalize()
    rows = []
    for h in trained["horizons"]:
        feats, names = [], []
        for name, fc in members.items():
            if today + pd.Timedelta(days=h) not in fc.index:
                continue
            d = pd.concat([hist[hist.index < today], fc[fc.index >= today]]).sort_index()
            d = d[~d.index.duplicated(keep="last")]
            x = make_features(d, h).loc[[today]]
            if not x.isna().any(axis=1).iloc[0]:
                feats.append(x)
                names.append(name)
        if not feats:
            continue
        X = pd.concat(feats)                                   # all members in one batch
        for b, (m, cal) in enumerate(trained["models"][h]):
            z = _logit(m.predict_proba(X)[:, 1])
            p = cal.predict_proba(z.reshape(-1, 1))[:, 1]
            rows += [dict(date=(today + pd.Timedelta(days=h)).date(), days_ahead=h, member=n, model=n.split("/")[0],
                          boot=b, p_open=pi, z=zi) for n, pi, zi in zip(names, p, z)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- water height in the siphon
OVERFLOW_HEIGHT = 8.0     # m: the siphon spills into the Grand Puits (P73) here; the record is flat-topped at ~8 m
# Height band shown on the page. A nominal 10-90 % band of the analog draws held the measured level on only
# ~80 % of days in the month-out check (the spread is too narrow), so the page shows the 5-95 % draws, which
# held it on ~88 % of days. height_validation reports the real coverage of exactly this band.
HEIGHT_BAND = (0.05, 0.95)


def height_table(trained: dict, siphon: pd.DataFrame) -> dict:
    """Per horizon h: labelled days with z (b = 0 proxy model, never trained on these days), the measured
    highest water level of day t+h and whether the siphon was open."""
    out = {}
    for h, v in trained["validation"].items():
        hm = siphon["height_max_m"].reindex(v.index + pd.Timedelta(days=h)).to_numpy()
        out[h] = pd.DataFrame({"z": _logit(v["p_proxy"].to_numpy()), "height": hm,
                               "open": v["y"].to_numpy()}, index=v.index).dropna()
    return out


def sample_heights(tab: pd.DataFrame, z, p_open, n: int, rng, k: int = 30) -> np.ndarray:
    """Draw n water heights per (z, p_open): open with probability p_open, then a measured day of that state
    among the k days whose model output z is closest (nearest-neighbour analogues from the 2012-2013 record)."""
    z, p_open = np.asarray(z, float), np.asarray(p_open, float)
    groups = {s: tab[tab["open"] == s] for s in (0.0, 1.0)}
    nn = {}
    for s, g in groups.items():
        dist = np.abs(z[:, None] - g["z"].to_numpy()[None, :])
        kk = min(k, len(g))
        nn[s] = g["height"].to_numpy()[np.argpartition(dist, kk - 1, axis=1)[:, :kk]]      # (len(z), kk)
    is_open = rng.random((len(z), n)) < p_open[:, None]
    pick = rng.integers(0, nn[1.0].shape[1], (len(z), n))
    h_open = np.take_along_axis(nn[1.0], pick, axis=1)
    pick = rng.integers(0, nn[0.0].shape[1], (len(z), n))
    h_closed = np.take_along_axis(nn[0.0], pick, axis=1)
    return np.clip(np.where(is_open, h_open, h_closed), 0, OVERFLOW_HEIGHT + 0.2).ravel()


def summarize_heights(pred: pd.DataFrame, htab: dict, n: int = 20, seed: int = 0) -> pd.DataFrame:
    """Highest water level of each day: pooled quantiles over members x variants x draws."""
    rng = np.random.default_rng(seed)
    rows = []
    for (d, h), g in pred.groupby(["date", "days_ahead"]):
        hs = sample_heights(htab[min(h, max(htab))], g["z"], g["p_open"], n, rng)
        rows.append(dict(date=d, hlo=np.quantile(hs, HEIGHT_BAND[0]), hhi=np.quantile(hs, HEIGHT_BAND[1]),
                         **{f"h{q}": np.quantile(hs, q / 100) for q in (25, 50, 75)},
                         p_full=(hs >= OVERFLOW_HEIGHT - 0.5).mean()))
    return pd.DataFrame(rows).set_index("date")


def height_validation(trained: dict, siphon: pd.DataFrame, n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Out-of-sample check of the height forecast on the 2012-2013 days (each month predicted from the others)."""
    rng = np.random.default_rng(seed)
    htab = height_table(trained, siphon)
    rows = []
    for h, tab in htab.items():
        months = tab.index.to_period("M")
        med, lo, hi = np.zeros(len(tab)), np.zeros(len(tab)), np.zeros(len(tab))
        for mth in months.unique():
            te, tr = months == mth, months != mth
            cal = LogisticRegression().fit(tab["z"].to_numpy()[tr].reshape(-1, 1), tab["open"][tr])
            p = cal.predict_proba(tab["z"].to_numpy()[te].reshape(-1, 1))[:, 1]
            hs = sample_heights(tab[tr], tab["z"].to_numpy()[te], p, n, rng).reshape(te.sum(), n)
            med[te], lo[te], hi[te] = np.median(hs, 1), np.quantile(hs, HEIGHT_BAND[0], 1), np.quantile(hs, HEIGHT_BAND[1], 1)
        y = tab["height"].to_numpy()
        tol = 0.05                                   # m: reading precision of the digitized chart
        rows.append(dict(days_ahead=h, mae=np.mean(np.abs(med - y)), cover=np.mean((y >= lo - tol) & (y <= hi + tol)),
                         width=np.mean(hi - lo),
                         corr=np.corrcoef(med, y)[0, 1], mae_clim=np.mean(np.abs(np.median(y) - y))))
    return pd.DataFrame(rows).set_index("days_ahead")


def summarize(pred: pd.DataFrame, band=(0.10, 0.90)) -> pd.DataFrame:
    """Per day: mean P(open) in %, band over (model x weather) uncertainty, and per weather model."""
    g = pred.groupby("date")["p_open"]
    s = pd.DataFrame({
        "P_open_%": 100 * g.mean(),
        f"low_{int(band[0] * 100)}%": 100 * g.quantile(band[0]),
        f"high_{int(band[1] * 100)}%": 100 * g.quantile(band[1]),
        "members": pred.groupby("date")["member"].nunique(),
    })
    per_model = pred.groupby(["date", "model"])["p_open"].mean().unstack().mul(100)
    return s.join(per_model.add_prefix("% ")).round(0)
