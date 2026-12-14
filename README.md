# Day-ahead hourly bike-share demand: ARIMA vs ridge regression

Forecasts every hour of day D (horizons h = 1..24) from a 00:00 origin, using only counts whose
interval ended by the origin plus the calendar of D. Compares a regression with SARIMA errors
(ARIMA, recursive) with ridge regression on lagged demand (direct), a ridge with a 7-day level
input, a seasonal-naive floor, ablations and realized-weather (privileged-information) models.
Rolling-origin backtest with monthly refits; paired bootstrap intervals that resample whole
days, with 3- and 7-day moving blocks as a dependence check.

## Data

UCI Bike Sharing Dataset (Fanaee-T and Gama, 2013), CC BY 4.0:
https://archive.ics.uci.edu/dataset/275/ . Download it and put `hour.csv` in this folder.
The data file is not redistributed here.

## Install

    pip install -r requirements.txt        # Python 3.12+ (3.13 used)

## Reproduce

    python ts_run.py validation   # Apr-Jun 2012; never reads Jul-Dec 2012 (about 15 min, 2 cores)
    python ts_run.py audit        # timestamp-only audit of the whole file, incl. the test period
    python ts_run.py freeze       # writes FREEZE.json (hashes of code and data, evaluation rules)
    python ts_run.py test         # Jul-Dec 2012; refuses to run if code or data differ from FREEZE.json
    python ts_rescore.py results/validation/predictions_validation.csv   # re-score saved forecasts
    python ts_report.py           # figures (and LaTeX tables once test results exist)

ARIMA fits are cached in `fit_cache/`; delete it to refit. Only the bootstrap is random (seed 0).

## Rules (frozen in FREEZE.json before any test-period scoring)

- Origin 00:00 of day D; horizon h is the interval [D + (h-1) h, D + h h), row `hr = h-1`.
- Inputs: counts of intervals that ended at or before the origin, hour of day and the
  working-day flag of D. No weather in the primary models.
- A case is scored only if its target, its 24/48/168-hour lags and the level input exist;
  every model is scored on the same cases; nothing is imputed.
- Level input: log(1 + mean of the observed counts among the 168 hourly intervals in
  [origin - 168 h, origin)). Missing hours are skipped (not imputed, not zero); undefined only
  if all 168 are missing. Every interval used is asserted to end by the origin.
- July 2012 was inspected in an exploratory run (seasonal naive and ridge with realized
  weather) before the protocol was fixed; August-December 2012 was not.

## Files

| File | Contents |
| --- | --- |
| `ts_data.py` | Reading, audit, timing rules, scored cases, ridge inputs, level input, ARIMA grid |
| `ts_models.py` | Seasonal naive, ridge with time-ordered CV, regression with SARIMA errors, Kalman day-ahead forecasts, leakage checks |
| `ts_eval.py` | Metrics, paired day-block and moving-block bootstrap, loss-differential diagnostics |
| `ts_run.py` | Stages: validation, audit, freeze, test |
| `ts_rescore.py` | Scores a saved predictions file with the frozen evaluation |
| `ts_report.py` | Figures and LaTeX tables from the results files |
| `FREEZE.json` | SHA-256 of the pipeline files and data, evaluation rules, freeze time |
| `results/validation/` | `results.json` (all scores, intervals by block length, diagnostics), forecasts for every validation case, 24-hour trace of 2012-05-16 |
| `results/report/` | Figures |

