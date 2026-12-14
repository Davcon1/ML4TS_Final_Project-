"""Re-score saved validation forecasts with the frozen evaluation (ts_run.evaluate):
day-block and 3-/7-day moving-block intervals, by horizon, by day type, weekly bias.

    python ts_rescore.py PREDICTIONS_CSV [ARIMA_RESULTS_JSON]

PREDICTIONS_CSV is predictions_validation.csv from the draft pipeline (one row per
validation case). Writes results/validation/results.json for ts_report.py.
"""
import csv
import json
import os
import sys
from datetime import datetime

import ts_data as D
import ts_run as R

RENAME = {"ridge_oracle": "ridge_weather", "arima_oracle": "arima_weather"}


def main(pred_path, arima_json=None):
    rows = D.read_rows(R.os.path.join(R.HERE, "hour.csv"), D.TEST_START)
    cases, _, _ = D.build_cases(rows)
    cases = [c for c in cases if c["t"] >= D.VALIDATION_START]
    pos = {c["t"]: i for i, c in enumerate(cases)}
    preds = {}
    with open(pred_path) as fh:
        for r in csv.DictReader(fh):
            t = datetime.strptime(r["target_start"], "%Y-%m-%d %H:%M:%S")
            assert int(r["actual"]) == cases[pos[t]]["cnt"]
            for k, v in r.items():
                if k in ("origin", "h", "target_start", "actual"):
                    continue
                preds.setdefault(RENAME.get(k, k), [None] * len(cases))[pos[t]] = float(v)
    for m, v in preds.items():
        assert None not in v, m
    workingday_of = {r["t"].date(): r["workingday"] for r in rows}
    res = {"meta": {"stage": "validation", "source": os.path.basename(pred_path),
                    "code_sha256": R.code_hashes()},
           "subsets": {"apr_jun": {"label": "Validation, Apr-Jun 2012",
                                   **R.evaluate(cases, preds, D.VALIDATION_MONTHS, workingday_of)}}}
    if arima_json:
        with open(arima_json) as fh:
            old = json.load(fh)
        res["arima_selection"] = {RENAME.get(k, k): v for k, v in old["arima_selection"].items()}
    out = os.path.join(R.RESULTS, "validation")
    os.makedirs(out, exist_ok=True)
    R.write_json(res, os.path.join(out, "results.json"))
    R.print_summary(res)


if __name__ == "__main__":
    main(*sys.argv[1:])
