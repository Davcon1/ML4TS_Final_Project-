"""Day-ahead hourly bike-share demand: ARIMA (regression + SARIMA errors) vs ridge regression.

Stages (run in this order):
  python ts_run.py validation   rolling-origin backtest on Apr-Jun 2012 (never reads Jul-Dec)
  python ts_run.py audit        timestamp-only audit of the whole file, incl. the test period
  python ts_run.py freeze       writes FREEZE.json: SHA-256 of the pipeline files and the data,
                                and the evaluation rules, before any test-period scoring
  python ts_run.py test         rolling-origin test on Jul-Dec 2012; refuses to run if a
                                pipeline file or the data differ from FREEZE.json

Options: --data PATH (default hour.csv), --workers N (default 2).
Outputs go to results/<stage>/. ARIMA fits are cached in fit_cache/ (delete to refit).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")            # one BLAS thread per worker process

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pool

import numpy as np

import ts_data as D
import ts_eval as E
import ts_models as M

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE_FILES = ["ts_data.py", "ts_models.py", "ts_eval.py", "ts_run.py"]
FREEZE_FILE = os.path.join(HERE, "FREEZE.json")
CACHE = os.path.join(HERE, "fit_cache")
RESULTS = os.path.join(HERE, "results")

# ---------------------------------------------------------------- frozen evaluation design
ALL_MODELS = ["naive", "ridge", "ridge_level", "arima",
          "ridge_uncorrected", "arima_uncorrected", "arima_d1", "sarima_nocal",
          "ridge_weather", "arima_weather", "combo"]
ROLE = {"naive": "floor", "ridge": "baseline", "ridge_level": "primary", "arima": "primary",
        "ridge_uncorrected": "ablation", "arima_uncorrected": "ablation", "arima_d1": "ablation",
        "sarima_nocal": "ablation", "ridge_weather": "privileged information (realized weather)",
        "arima_weather": "privileged information (realized weather)",
        "combo": "exploratory (mean of arima and ridge)"}
PRIMARY_PAIR = ("arima", "ridge_level")
SECONDARY_PAIRS = [("arima", "ridge"), ("ridge", "naive"), ("arima", "naive"),
                   ("ridge_level", "naive"), ("ridge_level", "ridge")]
EXPLORATORY_PAIRS = [("ridge", "ridge_uncorrected"), ("arima", "arima_uncorrected"),
                     ("arima_d1", "arima"), ("sarima_nocal", "arima"),
                     ("ridge_weather", "ridge"), ("arima_weather", "arima"),
                     ("combo", "ridge"), ("combo", "arima")]
ALL_PAIRS_ = [PRIMARY_PAIR] + SECONDARY_PAIRS + EXPLORATORY_PAIRS
HORIZON_MODELS = ["naive", "ridge", "ridge_level", "arima"]
HORIZON_PAIRS = [("arima", "ridge_level"), ("arima", "ridge"), ("ridge_level", "ridge")]
PREVIOUSLY_INSPECTED = {
    "2012-07": "Before the protocol was fixed, an exploratory run showed July 2012 RMSE for the "
               "seasonal naive (101.9) and for ridge with realized weather (96.2). No design "
               "choice was made from them. Aug-Dec 2012 was never inspected."}
# Test stage runs only the primary ARIMA design (36 SARIMA fits); the ARIMA ablations and the
# realized-weather ARIMA are validation-only because of compute time (decided before scoring).
ARIMA_DESIGNS = {"validation": ["arima", "arima_weather", "arima_d1", "sarima_nocal"],
                 "test": ["arima"]}
STAGES = {
    "validation": {"months": D.VALIDATION_MONTHS, "subsets": [
        ("apr_jun", "Validation, Apr-Jun 2012", D.VALIDATION_MONTHS)]},
    "test": {"months": D.TEST_MONTHS, "subsets": [
        ("jul_dec", "Test, Jul-Dec 2012 (primary; July previously inspected)", D.TEST_MONTHS),
        ("aug_dec", "Test, Aug-Dec 2012 (never inspected before this run)", D.TEST_MONTHS[1:]),
        ("jul", "Test, Jul 2012 only (previously inspected)", D.TEST_MONTHS[:1])]},
}


def frozen_rules():
    return {
        "origin": "00:00 local clock time of each day D; horizons h = 1..24 are the intervals "
                  "[D + (h-1) h, D + h h)",
        "information_set": "counts of intervals that ended at or before the origin, plus the "
                           "calendar of D (hour of day, working-day flag); no weather",
        "case_rule": "scored iff the target, its 24/48/168-hour lags and the level input exist; "
                     "all models scored on the same cases; no imputation",
        "level_input": "log(1 + mean of observed counts among the 168 hourly intervals in "
                       "[origin - 168 h, origin)); missing hours skipped, not imputed or zeroed; "
                       "undefined only if none of the 168 hours is observed",
        "lags_hours": D.LAGS, "ridge_alpha_grid": M.ALPHAS, "ridge_cv_folds": M.K_FOLDS,
        "arima_orders": [str(o) for o in M.ARIMA_ORDERS], "arima_seasonal": str(M.SEASONAL),
        "arima_order_rule": "lowest AIC among converged fits on the training window; if none "
                            "converged, lowest AIC among fits with estimates (flagged)",
        "arima_d1_order": str(M.D1_ORDER),
        "refit": "at the first day of each evaluation month on all earlier data; parameters "
                 "fixed within the month; new counts enter through the inputs / Kalman filter",
        "validation_months": [D.month_start(*m).strftime("%Y-%m") for m in D.VALIDATION_MONTHS],
        "test_months": [D.month_start(*m).strftime("%Y-%m") for m in D.TEST_MONTHS],
        "test_subsets": {k: lab for k, lab, _ in STAGES["test"]["subsets"]},
        "previously_inspected": PREVIOUSLY_INSPECTED,
        "models": ROLE, "arima_designs_by_stage": ARIMA_DESIGNS,
        "primary_contrast": "RMSE(arima) - RMSE(ridge_level) on the Jul-Dec 2012 test cases, "
                            "with a 95% paired day-block bootstrap interval; also reported on "
                            "Aug-Dec 2012",
        "secondary_contrasts": ["%s - %s" % p for p in SECONDARY_PAIRS],
        "exploratory_contrasts": ["%s - %s" % p for p in EXPLORATORY_PAIRS] +
                                 ["every by-horizon, by-month and by-day-type interval"],
        "bootstrap": {"resamples": E.N_BOOT, "seed": E.SEED, "level": 0.95,
                      "block_lengths_days": E.BLOCK_LENGTHS,
                      "main": "day blocks (length 1); 3- and 7-day moving blocks are a "
                              "sensitivity analysis for dependence between adjacent days"},
        "decision_rule": "a model is called more accurate only if the 95% interval of the "
                         "paired RMSE difference excludes zero; otherwise the comparison is "
                         "inconclusive (not a tie)",
    }


# ---------------------------------------------------------------- helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    return {f: sha256(os.path.join(HERE, f)) for f in PIPELINE_FILES}


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def versions():
    import matplotlib
    import scipy
    import statsmodels
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform()}


def write_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)


def month_label(y, m):
    return D.month_start(y, m).strftime("%Y-%m")


# ---------------------------------------------------------------- ridge family
def run_ridge_family(cases, months):
    preds = {m: [None] * len(cases) for m in M.RIDGE_FAMILY}
    fits = []
    pos = {c["t"]: i for i, c in enumerate(cases)}
    for y, mo in months:
        lo, hi = D.month_start(y, mo), D.month_end(y, mo)
        train = [c for c in cases if c["t"] < lo]
        test = [c for c in cases if lo <= c["t"] < hi]
        assert train[-1]["t"] < lo <= test[0]["t"]
        info = {"month": month_label(y, mo), "train_cases": len(train),
                "train_last_target": str(train[-1]["t"]), "scored_cases": len(test)}
        for name, model in M.RIDGE_FAMILY.items():
            p, extra = model(train, test)
            for c, v in zip(test, p):
                preds[name][pos[c["t"]]] = v
            info[name] = extra
        fits.append(info)
        print("  ridge family %s: alpha ridge %.3g, ridge_level %.3g" % (
            info["month"], info["ridge"]["alpha"], info["ridge_level"]["alpha"]), flush=True)
    return preds, fits


# ---------------------------------------------------------------- ARIMA family
def run_arima_family(rows, cases, months, end, workers, wanted):
    z, cal, weather, _ = D.hourly_grid(rows, end)
    designs = {"arima": cal, "arima_weather": np.hstack([cal, weather]),
               "arima_d1": cal, "sarima_nocal": np.ones((len(z), 1))}
    designs = {k: v for k, v in designs.items() if k in wanted}
    betas, jobs = {}, []
    for y, mo in months:
        lab, end_train = month_label(y, mo), D.grid_index(D.month_start(y, mo))
        for name, X in designs.items():
            beta = M.ols(z, X, end_train)
            betas[(name, lab)] = beta
            e_train = z[:end_train] - X[:end_train] @ beta
            for order in ([M.D1_ORDER] if name == "arima_d1" else M.ARIMA_ORDERS):
                jobs.append((name, lab, e_train, order, CACHE))
    jobs.sort(key=lambda j: (len(j[2]), sum(j[3])), reverse=True)     # longest first
    os.makedirs(CACHE, exist_ok=True)
    t0 = time.time()
    print("  fitting %d SARIMA error models on %d workers" % (len(jobs), workers), flush=True)
    with Pool(workers) as pool:
        fits = []
        for k, res in enumerate(pool.imap_unordered(M.fit_error_model, jobs), 1):
            fits.append(res)
            if k % 10 == 0 or k == len(jobs):
                print("    %d/%d fits done (%.0fs)" % (k, len(jobs), time.time() - t0), flush=True)
    table = {}
    for name, lab, order, info in fits:
        table.setdefault((name, lab), {})[str(order)] = info

    pos = {c["t"]: i for i, c in enumerate(cases)}
    names = list(designs) + ["arima_uncorrected"]
    preds = {n: [None] * len(cases) for n in names}
    selection, checks = {n: [] for n in designs}, {}
    for y, mo in months:
        lab = month_label(y, mo)
        lo, hi = D.grid_index(D.month_start(y, mo)), D.grid_index(D.month_end(y, mo))
        origins = list(range(lo, hi, 24))
        for name, X in designs.items():
            cands = table[(name, lab)]
            best, info, flag = M.select_order(cands)
            order = tuple(int(x) for x in best.strip("()").split(","))
            beta = betas[(name, lab)]
            e = z[:hi] - X[:hi] @ beta
            init = info.get("init", "stationary")
            out, f = M.day_ahead(e, info["params"], order, origins, init)
            selection[name].append({
                "month": lab, "order": best, "selection": flag, "aic": info["aic"],
                "init": init, "params": dict(zip(info["param_names"], info["params"])),
                "ljungbox_p_24": info["ljungbox_p_24"], "ljungbox_p_168": info["ljungbox_p_168"],
                "aic_by_order": {o: v["aic"] for o, v in cands.items()},
                "converged_by_order": {o: v["converged"] for o, v in cands.items()},
                "failed_by_order": {o: v["failed"] for o, v in cands.items()},
                "fit_seconds_by_order": {o: v["seconds"] for o, v in cands.items()},
                "train_hours": info["n_train_hours"]})
            if name == "arima":
                probe = origins[len(origins) // 2]
                checks[lab] = {
                    "origin_checked": str(D.FIRST + timedelta(hours=probe)),
                    "max_abs_change_when_future_blanked":
                        M.leakage_check(e, info["params"], order, probe, out, init),
                    "max_abs_diff_vs_statsmodels_mean_var": M.statsmodels_check(f, probe, out)}
            for i in range(lo, hi):
                t = D.FIRST + timedelta(hours=i)
                if t not in pos:
                    continue
                m, v = out[i]
                m += float(X[i] @ beta)
                preds[name][pos[t]] = max(math.exp(m + v / 2) - 1, 0.0)
                if name == "arima":
                    preds["arima_uncorrected"][pos[t]] = max(math.exp(m) - 1, 0.0)
        print("  ARIMA family %s: orders %s" % (lab, {n: selection[n][-1]["order"] for n in designs}),
              flush=True)
    return preds, selection, checks


# ---------------------------------------------------------------- scoring
def evaluate(cases, preds, months, workingday_of):
    MODELS = [m for m in ALL_MODELS if m in preds]
    ALL_PAIRS = [p for p in ALL_PAIRS_ if p[0] in preds and p[1] in preds]
    keep = [i for i, c in enumerate(cases) if (c["t"].year, c["t"].month) in set(months)]
    sub = [cases[i] for i in keep]
    actual = np.array([c["cnt"] for c in sub], float)
    P = {m: np.asarray(preds[m], float)[keep] for m in MODELS}
    origins = [c["origin"] for c in sub]
    horizons = np.array([c["h"] for c in sub])
    tab = E.DayTables(origins, horizons, actual, P)

    def scores(mask):
        return {m: E.point_scores(actual[mask], P[m][mask]) for m in MODELS}

    everything = np.ones(len(sub), bool)
    pooled = scores(everything)
    boot = {L: E.bootstrap(tab, MODELS, ALL_PAIRS,
                           HORIZON_MODELS if L == 1 else (), HORIZON_PAIRS if L == 1 else (), block=L)
            for L in E.BLOCK_LENGTHS}
    for m in MODELS:
        pooled[m]["role"] = ROLE[m]
        pooled[m]["rmse_ci"] = boot[1]["rmse_ci"][m]
        pooled[m]["mae_ci"] = boot[1]["mae_ci"][m]
        pooled[m]["rmse_ci_by_block"] = {str(L): boot[L]["rmse_ci"][m] for L in E.BLOCK_LENGTHS}
    differences = {}
    for a, b in ALL_PAIRS:
        key = a + "_minus_" + b
        role = ("primary" if (a, b) == PRIMARY_PAIR else
                "secondary" if (a, b) in SECONDARY_PAIRS else "exploratory")
        ci = {str(L): boot[L]["diff_ci"][key] for L in E.BLOCK_LENGTHS}
        differences[key] = {"diff": pooled[a]["rmse"] - pooled[b]["rmse"], "role": role,
                            "ci": ci["1"], "ci_by_block": ci,
                            "excludes_zero_by_block": {L: not (lo <= 0 <= hi) for L, (lo, hi) in ci.items()}}

    month_of = np.array([c["t"].month for c in sub])
    by_month = {month_label(y, mo): {"cases": int((month_of == mo).sum()), **scores(month_of == mo)}
                for y, mo in months}
    by_h = {"cases": [int((horizons == h).sum()) for h in range(1, 25)],
            "rmse": {m: [pooled_h["rmse"] for pooled_h in
                         (E.point_scores(actual[horizons == h], P[m][horizons == h]) for h in range(1, 25))]
                     for m in MODELS},
            "bias": {m: [float(np.mean(P[m][horizons == h] - actual[horizons == h])) for h in range(1, 25)]
                     for m in MODELS},
            "rmse_ci": boot[1]["rmse_by_h_ci"], "diff_ci": boot[1]["diff_by_h_ci"]}
    wd = np.array([c["workingday"] for c in sub])
    hol = np.array([c["holiday"] for c in sub])
    after_off = np.array([c["workingday"] == 1 and
                          workingday_of[(c["origin"] - timedelta(days=1)).date()] == 0 for c in sub])
    by_day_type = {"working_day": {"cases": int(wd.sum()), **scores(wd == 1)},
                   "non_working_day": {"cases": int((wd == 0).sum()), **scores(wd == 0)},
                   "working_day_after_non_working_day": {"cases": int(after_off.sum()), **scores(after_off)}}
    if hol.any():
        by_day_type["holiday"] = {"cases": int(hol.sum()), **scores(hol == 1)}
    blocks = {lab: scores((horizons >= lo) & (horizons <= hi))
              for lo, hi, lab in [(1, 6, "h1-6"), (7, 12, "h7-12"), (13, 18, "h13-18"), (19, 24, "h19-24")]}
    bias_h_daytype = {m: {k: [float(np.mean(P[m][(horizons == h) & (wd == f)] - actual[(horizons == h) & (wd == f)]))
                              if ((horizons == h) & (wd == f)).any() else None for h in range(1, 25)]
                          for k, f in [("working_day", 1), ("non_working_day", 0)]}
                      for m in HORIZON_MODELS}
    # weekly bias (weeks counted from the first day of the subset)
    start = min(origins)
    week = np.array([(o - start).days // 7 for o in origins])
    weekly = [{"week_start": str((start + timedelta(days=7 * w)).date()), "cases": int((week == w).sum()),
               **{m: float(np.mean(P[m][week == w] - actual[week == w])) for m in HORIZON_MODELS}}
              for w in sorted(set(week.tolist()))]
    # dependence between adjacent days in the primary loss differential
    dependence = {}
    for a, b in [PRIMARY_PAIR, ("arima", "ridge")]:
        d = tab.sse[a] - tab.sse[b]
        dependence[a + "_minus_" + b] = {"acf_lags_1_to_7": E.acf(d, range(1, 8)),
                                         "acf_se_approx": 1 / np.sqrt(len(d)),
                                         "dm_test_daily_sse_difference": E.dm_test(d)}
    misses = {}
    for m in ["arima", "ridge_level"]:
        err = P[m] - actual
        top = np.argsort(-np.abs(err))[:10]
        misses[m] = [{"target_start": str(sub[i]["t"]), "h": int(sub[i]["h"]),
                      "workingday": int(wd[i]), "holiday": int(hol[i]), "actual": int(actual[i]),
                      "forecast": round(float(P[m][i]), 1), "error": round(float(err[i]), 1)} for i in top]
    return {"months": [month_label(*m) for m in months], "cases": len(sub), "origins": len(tab.days),
            "pooled": pooled, "differences": differences, "by_month": by_month, "by_horizon": by_h,
            "by_day_type": by_day_type, "by_horizon_block": blocks,
            "bias_by_horizon_and_day_type": bias_h_daytype, "weekly_bias": weekly,
            "dependence": dependence, "largest_misses": misses}


# ---------------------------------------------------------------- outputs
def write_predictions(cases, preds, stage, path):
    MODELS = [m for m in ALL_MODELS if m in preds]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "forecast_origin", "parameters_estimated_through", "h",
                    "target_start", "target_end", "workingday", "holiday", "actual"] + MODELS)
        for i, c in enumerate(cases):
            refit = D.month_start(c["t"].year, c["t"].month)
            w.writerow([stage, c["origin"], refit, c["h"], c["t"], c["t"] + D.ONE_HOUR,
                        c["workingday"], c["holiday"], c["cnt"]] +
                       [round(float(preds[m][i]), 2) for m in MODELS])


def write_trace(cases, preds, path):
    origin = datetime(D.TRACE_DAY.year, D.TRACE_DAY.month, D.TRACE_DAY.day)
    lines = []
    for i, c in enumerate(cases):
        if c["origin"] != origin:
            continue
        line = {"origin": origin, "h": c["h"], "target_start": c["t"], "target_end": c["t"] + D.ONE_HOUR}
        for l, lt, lc in zip(D.LAGS, c["lag_times"], c["lag_counts"]):
            line["lag%d_start" % l], line["lag%d_end" % l], line["lag%d_cnt" % l] = lt, lt + D.ONE_HOUR, lc
        line["level_window_start"] = origin - D.LEVEL_HOURS * D.ONE_HOUR
        line["level_window_end"] = origin
        line["level_hours_observed"] = c["level_hours"]
        line["level_mean_cnt"] = round(float(np.expm1(c["level_value"])), 2)
        line["all_inputs_end_by_origin"] = all(lt + D.ONE_HOUR <= origin for lt in c["lag_times"])
        for m in HORIZON_MODELS:
            line[m] = round(float(preds[m][i]), 1)
        line["actual"] = c["cnt"]
        lines.append(line)
    assert len(lines) == 24, "trace day is not complete"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)


def print_summary(res):
    for key, s in res["subsets"].items():
        print("\n%s: %d cases, %d origins" % (s["label"], s["cases"], s["origins"]))
        for m in s["pooled"]:
            p = s["pooled"][m]
            print("  %-18s RMSE %6.1f [%5.1f, %5.1f]  MAE %5.1f  bias %+6.1f" % (
                m, p["rmse"], *p["rmse_ci"], p["mae"], p["bias"]))
        print("  paired RMSE differences (first minus second): day / 3-day / 7-day blocks")
        for k, d in s["differences"].items():
            c = d["ci_by_block"]
            print("  %-32s %+6.1f  [%5.1f, %5.1f]  [%5.1f, %5.1f]  [%5.1f, %5.1f]  %s" % (
                k, d["diff"], *c["1"], *c["3"], *c["7"], d["role"]))


# ---------------------------------------------------------------- stages
def run_stage(stage, data, workers):
    t_start = time.time()
    started = now_utc()
    cfg = STAGES[stage]
    months = cfg["months"]
    end = D.month_end(*months[-1])
    stamps, duplicates, flags = D.read_timestamps(data)
    audit = D.audit(stamps, duplicates, flags)
    rows = D.read_rows(data, end)                     # validation: nothing from Jul 2012 on
    assert rows[-1]["t"] < end
    workingday_of = {r["t"].date(): r["workingday"] for r in rows}
    cases, count_at, dropped = D.build_cases(rows)
    audit["rows_with_cnt_zero_loaded"] = sum(1 for r in rows if r["cnt"] == 0)
    audit["cases_dropped_before_%s" % end.date()] = dropped
    eval_cases = [c for c in cases if c["t"] >= D.month_start(*months[0])]
    print("%s: %d rows loaded (< %s), %d scorable cases in the evaluation months" % (
        stage, len(rows), end, len(eval_cases)), flush=True)

    blind = {}
    for y, mo in months:
        probe = D.month_start(y, mo) + timedelta(days=15)
        blind[month_label(y, mo)] = {"origin_checked": str(probe),
                                     "cases_with_unchanged_inputs": D.future_blind_check(rows, count_at, cases, probe)}

    ridge_preds, ridge_fits = run_ridge_family(cases, months)
    arima_preds, selection, checks = run_arima_family(rows, cases, months, end, workers, ARIMA_DESIGNS[stage])
    first = len(cases) - len(eval_cases)
    preds = {m: v[first:] for m, v in {**ridge_preds, **arima_preds}.items()}
    for m, v in preds.items():
        assert None not in v, m
    preds["combo"] = [(a + b) / 2 for a, b in zip(preds["arima"], preds["ridge"])]

    level_hours = {c["origin"]: c["level_hours"] for c in eval_cases}
    result = {
        "meta": {"stage": stage, "run_started_utc": started, "versions": versions(),
                 "code_sha256": code_hashes(), "data_sha256": sha256(data),
                 "rows_loaded_through": str(rows[-1]["t"])},
        "rules": frozen_rules(), "audit": audit,
        "coverage_by_month": D.coverage(stamps, months),
        "level_input_coverage": {"origins": len(level_hours),
                                 "origins_with_missing_hours": sum(1 for v in level_hours.values() if v < D.LEVEL_HOURS),
                                 "min_hours_observed": min(level_hours.values())},
        "checks": {"arima_future_blanked": checks, "ridge_inputs_future_poisoned": blind},
        "ridge_fits": ridge_fits, "arima_selection": selection,
        "subsets": {}}
    for key, label, sub_months in cfg["subsets"]:
        result["subsets"][key] = {"label": label, **evaluate(eval_cases, preds, sub_months, workingday_of)}
    out = os.path.join(RESULTS, stage)
    os.makedirs(out, exist_ok=True)
    write_predictions(eval_cases, preds, stage, os.path.join(out, "predictions_%s.csv" % stage))
    if stage == "validation":
        write_trace(eval_cases, preds, os.path.join(out, "trace_%s.csv" % D.TRACE_DAY))
    result["meta"]["run_finished_utc"] = now_utc()
    result["meta"]["runtime_seconds"] = round(time.time() - t_start)
    write_json(result, os.path.join(out, "results.json"))
    print_summary(result)
    print("\nchecks:", json.dumps(result["checks"], default=str))
    print("runtime %.0fs; results in %s" % (time.time() - t_start, out))
    return result


def run_audit(data):
    stamps, duplicates, flags = D.read_timestamps(data)
    res = {"audit": D.audit(stamps, duplicates, flags),
           "coverage_validation": D.coverage(stamps, D.VALIDATION_MONTHS),
           "coverage_test": D.coverage(stamps, D.TEST_MONTHS),
           "note": "timestamps and calendar flags only; no counts or weather were read"}
    os.makedirs(RESULTS, exist_ok=True)
    write_json(res, os.path.join(RESULTS, "audit.json"))
    print(json.dumps(res, indent=2, default=str))


def run_freeze(data, force):
    if os.path.exists(FREEZE_FILE) and not force:
        sys.exit("FREEZE.json exists; re-freezing needs --force and must be reported.")
    val = os.path.join(RESULTS, "validation")
    record = {"frozen_utc": now_utc(), "code_sha256": code_hashes(), "data_sha256": sha256(data),
              "validation_outputs_sha256": {f: sha256(os.path.join(val, f)) for f in
                                            ("results.json", "predictions_validation.csv")
                                            if os.path.exists(os.path.join(val, f))},
              "test_scored_before_freeze": False, "rules": frozen_rules(), "versions": versions()}
    write_json(record, FREEZE_FILE)
    print(json.dumps(record["code_sha256"], indent=2))
    print("frozen at", record["frozen_utc"])


def check_freeze(data):
    if not os.path.exists(FREEZE_FILE):
        sys.exit("No FREEZE.json: run `python ts_run.py freeze` before the test stage.")
    with open(FREEZE_FILE) as fh:
        frozen = json.load(fh)
    now = code_hashes()
    bad = [f for f in PIPELINE_FILES if now[f] != frozen["code_sha256"][f]]
    if sha256(data) != frozen["data_sha256"]:
        bad.append(data)
    if bad:
        sys.exit("Changed since FREEZE.json: %s. The test stage only runs the frozen pipeline." % bad)
    return frozen


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["validation", "audit", "freeze", "test"])
    ap.add_argument("--data", default=os.path.join(HERE, "hour.csv"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="overwrite FREEZE.json (freeze stage)")
    args = ap.parse_args()
    if args.stage == "validation":
        run_stage("validation", args.data, args.workers)
    elif args.stage == "audit":
        run_audit(args.data)
    elif args.stage == "freeze":
        run_freeze(args.data, args.force)
    else:
        frozen = check_freeze(args.data)
        log_path = os.path.join(RESULTS, "test", "RUN_LOG.json")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        log = json.load(open(log_path)) if os.path.exists(log_path) else []
        log.append({"started_utc": now_utc(), "freeze_utc": frozen["frozen_utc"],
                    "code_sha256": code_hashes()})
        write_json(log, log_path)
        run_stage("test", args.data, args.workers)
