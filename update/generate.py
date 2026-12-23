"""Regenerate ../data.js for the A2 siphon forecast page.

    pip install -r requirements.txt
    python generate.py                 # uses the cached history and models in data/
    python generate.py --refresh       # re-download the full history and retrain (every few months)

Downloads the recent weather (Open-Meteo), the Fier flow (Hub'Eau) and the 143-member weather ensemble
(ECMWF, ICON, GFS, GEM via Open-Meteo), runs the models and writes everything the page shows to ../data.js.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import siphon_model as M

OUT = Path(__file__).resolve().parent.parent / "data.js"
N_BOOT = 20
r1 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 1)
r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 3)
ds = lambda d: pd.Timestamp(d).strftime("%Y-%m-%d")


def main(refresh: bool):
    print("loading history and models ...")
    trained, df, siphon = M.load_or_train(refresh_data=refresh, retrain=refresh, n_boot=N_BOOT)
    today = pd.Timestamp.today().normalize()

    print("recent weather and river ...")
    hist = M.recent_history(days=60)
    print("ensemble forecast ...")
    hourly = M.ensemble_hourly(days=15)
    members = M.ensemble_forecast(hourly=hourly)
    days = sorted({d for fc in members.values() for d in fc.index if d >= today})[:14]

    print("siphon ...")
    if hist.attrs.get("flow_provisional"):
        print("Fier from real-time readings (daily mean not yet published):", ", ".join(hist.attrs["flow_provisional"]))
    pred = M.predict(trained, hist, members)
    if pred.empty:
        last = hist["flow"].dropna().index.max()
        raise SystemExit(f"No forecast: inputs for {today.date()} are incomplete "
                         f"(Fier flow known up to {last.date() if pd.notna(last) else 'never'}).")
    pred["date"] = pd.to_datetime(pred["date"])
    past_rows = M.hindcast(trained, hist, days=14)
    print("water height ...")
    htab = M.height_table(trained, siphon)
    h_fc = M.summarize_heights(pred.assign(date=pred["date"].dt.date), htab)
    h_past = M.summarize_heights(past_rows.assign(date=past_rows["date"].dt.date), htab)
    h_val = M.height_validation(trained, siphon)
    print("river (weather averaged over the Fier catchment) ...")
    hist_c = M.recent_catchment(hist)
    members_c = M.ensemble_catchment(days=15)
    flow_fc = M.predict_flow(trained["flow"], hist_c, members_c)
    skill = M.validation_table(trained)

    # ---------------- siphon
    def heights(hs, d):
        r = hs.loc[pd.Timestamp(d).date()]
        return dict(**{k: round(float(r[k]), 2) for k in ("hlo", "h25", "h50", "h75", "hhi")}, pFull=r3(r["p_full"]))

    def sip_rows(frame, hs, with_models):
        out = []
        for d, g in frame.groupby("date"):
            p = g["p_open"]
            row = dict(d=ds(d), p=r3(p.mean()), lo=r3(p.quantile(0.1)), q1=r3(p.quantile(0.25)),
                       q3=r3(p.quantile(0.75)), hi=r3(p.quantile(0.9)), **heights(hs, d))
            if with_models:
                row["models"] = {m: r3(v) for m, v in g.groupby("model")["p_open"].mean().items()}
            out.append(row)
        return out

    sip_fc = sip_rows(pred, h_fc, True)
    sip_past = sip_rows(past_rows, h_past, False)

    # ---------------- weather
    past = hist[(hist.index < today) & (hist.index >= today - pd.Timedelta(days=31))]
    w_past = [dict(d=ds(d), rain=r1(r["precip"]), snow=r1(r["snowfall"]), tmin=r1(r["tmin"]), tmax=r1(r["tmax"]),
                   depth=r1(100 * r["snowdepth"])) for d, r in past.iterrows()]
    P, T, S = hourly["precip"], hourly["temp"], hourly["snowfall"]
    w_fc = []
    for d in days:
        sl = slice(d, d + pd.Timedelta(hours=23))
        full = P.loc[sl].notna().sum() == 24
        rain = P.loc[sl, full].sum()
        snow = S.loc[sl, full.reindex(S.columns, fill_value=False)].sum() if len(S.columns) else pd.Series(dtype=float)
        tmin, tmax = T.loc[sl, full].min(), T.loc[sl, full].max()
        q = lambda s, x: r1(s.quantile(x)) if len(s) else None
        w_fc.append(dict(d=ds(d), n=int(full.sum()),
                         rain={k: q(rain, v) for k, v in dict(p10=.1, p25=.25, p50=.5, p75=.75, p90=.9).items()},
                         pRain=r3((rain >= 1).mean()), pHeavy=r3((rain >= 10).mean()),
                         snow=q(snow, .5), snowHi=q(snow, .9),
                         tmin=q(tmin, .5), tmax=q(tmax, .5), tminLo=q(tmin, .1), tmaxHi=q(tmax, .9)))
    # snow depth outlook: today's measured depth + each member's change since the start of its run
    # (the ensembles' absolute snow depth is far too low here, see siphon_model.recent_history)
    dep = hourly["depth"].dropna(axis=1, how="all")
    d0 = 100 * hist["snowdepth"].dropna().iloc[-1]                       # cm, best estimate for today
    dep_cm = (d0 + 100 * (dep - dep.iloc[0])).clip(lower=0).resample("D").mean()
    snow_fc = []
    for d in days:
        if d in dep_cm.index:
            v = dep_cm.loc[d].dropna()
            if len(v) > 20:
                snow_fc.append(dict(d=ds(d), lo=r1(v.quantile(.1)), q1=r1(v.quantile(.25)), md=r1(v.quantile(.5)),
                                    q3=r1(v.quantile(.75)), hi=r1(v.quantile(.9)), n=int(len(v))))
    t3 = T[(T.index >= days[0]) & (T.index < days[-1] + pd.Timedelta(days=1))].iloc[::3]
    w_hourly = [dict(t=t.strftime("%Y-%m-%dT%H:00Z"), lo=r1(row.quantile(.1)), q1=r1(row.quantile(.25)),
                     md=r1(row.quantile(.5)), q3=r1(row.quantile(.75)), hi=r1(row.quantile(.9)))
                for t, row in t3.iterrows() if row.notna().sum() > 20]

    # ---------------- river
    rp = hist[(hist.index < today)]["flow"].dropna()
    river_past = [dict(d=ds(d), q=r1(v)) for d, v in rp.items()]
    clim = M.flow_climatology(df, pd.date_range(rp.index.min(), days[-1]))
    river_clim = [dict(d=ds(d), p10=r1(r["p10"]), p50=r1(r["p50"]), p90=r1(r["p90"])) for d, r in clim.iterrows()]
    river_fc = [dict(d=ds(d), p10=r1(r["p10"]), p25=r1(r["p25"]), p50=r1(r["p50"]), p75=r1(r["p75"]),
                     p90=r1(r["p90"]), pBelow=r3(r["p_below_cutoff"])) for d, r in flow_fc.iterrows()]

    counts = pd.Series([m.split("/")[0] for m in members]).value_counts().to_dict()
    per_day = pred.groupby("date")["member"].nunique()
    data = dict(
        issued=datetime.now(ZoneInfo("Europe/Paris")).strftime("%Y-%m-%d %H:%M"),
        today=ds(today), cutoff=M.SIPHON_CUTOFF, siphonHeight=M.SIPHON_HEIGHT,
        archiveUntil=hist.attrs.get("archive_until"), flowUntil=ds(rp.index.max()), flowProvisional=hist.attrs.get("flow_provisional", []),
        members=len(members), modelCounts=counts, nBoot=N_BOOT, trainedOn=trained["trained_on"],
        skill=[dict(h=int(h), acc=r3(r["accuracy"]), acc0=r3(r.get("accuracy_no_forecast")), auc=r3(r["auc"]),
                    brier=r3(r["brier"])) for h, r in skill.iterrows()],
        siphon=dict(past=sip_past, fc=[dict(r, n=int(per_day[pd.Timestamp(r["d"])])) for r in sip_fc],
                    record=[dict(d=ds(d), h=round(float(v), 2)) for d, v in siphon["height_max_m"].items()],
                    overflow=M.OVERFLOW_HEIGHT,
                    heightSkill=[dict(h=int(h), mae=round(float(r["mae"]), 2), maeClim=round(float(r["mae_clim"]), 2),
                                      cover=r3(r["cover"]), width=round(float(r["width"]), 1)) for h, r in h_val.iterrows()]),
        quality=M.quality_summary(trained, siphon),
        months=M.monthly_chance(trained, df, siphon),
        weather=dict(past=w_past, fc=w_fc, hourly=w_hourly, snowFc=snow_fc, snowNow=r1(d0)),
        river=dict(past=river_past, clim=river_clim, fc=river_fc),
    )
    # ---------------- archive this run's raw inputs and outputs (past ensemble forecasts are not available
    # anywhere for free; keeping them makes it possible to score the real forecast chain later)
    arch = Path(__file__).resolve().parent / "archive" / datetime.now(ZoneInfo("Europe/Paris")).strftime("%Y-%m-%d_%H%M")
    arch.mkdir(parents=True, exist_ok=True)
    for key, frame in hourly.items():
        frame.to_csv(arch / f"ensemble_glieres_hourly_{key}.csv.gz", float_format="%.3f")
    pd.concat({k: v for k, v in members_c.items()}, names=["member", "date"]).to_csv(
        arch / "ensemble_catchment_daily.csv.gz", float_format="%.3f")
    hist.to_csv(arch / "recent_history_glieres.csv.gz", float_format="%.3f")
    hist_c.to_csv(arch / "recent_history_catchment.csv.gz", float_format="%.3f")
    pred.to_csv(arch / "siphon_predictions.csv.gz", index=False, float_format="%.4f")
    flow_fc.to_csv(arch / "river_forecast.csv.gz", float_format="%.3f")
    print(f"archived inputs to {arch}")

    OUT.write_text("// Generated by update/generate.py. Do not edit by hand.\nwindow.A2 = "
                   + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    for r in sip_fc:
        print(f"  {r['d']}  P(open) {100 * r['p']:4.0f} %  (80 % band {100 * r['lo']:.0f}-{100 * r['hi']:.0f} %)"
              f"   water {r['h50']:.1f} m (band {r['hlo']:.1f}-{r['hhi']:.1f} m)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="re-download the full history and retrain the models")
    main(ap.parse_args().refresh)
