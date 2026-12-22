# A2 siphon forecast

Live page: https://arnebahr.github.io/A2Siphon/

Chance that the temporary siphon at −100 m in the Tanne à Paccot (A2, Plateau des Glières) is open, for each of the
next 14 days, with the Col des Glières weather forecast, the Fier river and an estimated water level.

It is not very accurate. At best about 82 % of days are called right, against 73 % for guessing from the month alone,
and week two is barely better than that guess. The page explains the numbers.

## How it updates

A GitHub Actions workflow ([.github/workflows/update.yml](.github/workflows/update.yml)) runs every three hours
(00:17, 03:17, … UTC; GitHub often starts scheduled runs late). It downloads the latest weather ensemble (ECMWF, ICON, GFS, GEM via Open-Meteo) and the
Fier flow (Hub'Eau), reruns the model, commits the new `data.js` plus the raw inputs in `update/archive/`, and
deploys the page. You can also start it by hand under Actions → Update forecast → Run workflow.

## Run it yourself

    cd update
    pip install -r requirements.txt
    python generate.py              # writes ../data.js; the first run trains the models (several minutes)
    python generate.py --refresh    # re-download the full history and retrain

Data: weather © Open-Meteo (CC BY 4.0), river flow © Hub'Eau / Hydroportail (station V121401001).
The siphon record (2012–13) is read off the luirographe chart in the speleo club's report on the exploration of the A2.
