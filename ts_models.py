"""Forecasting models: seasonal naive, ridge family (direct) and ARIMA family (recursive).

All models forecast z = log(1 + y) except the seasonal naive, and every forecast is returned
in rentals per hour.

Ridge (direct strategy): one model serves all 24 horizons and maps inputs known at the origin
to the target; no forecast is fed back as an input. alpha is tuned by 5-fold time-ordered CV
inside the training window. Back-transform: Duan's smearing factor from training residuals.

ARIMA (recursive strategy): regression with SARIMA errors. Mean = the same 48 calendar
indicators as ridge (OLS on the training window); errors = SARIMA(p,0,q)(1,0,1)_24, fitted by
exact Gaussian MLE with the Kalman filter (missing hours stay missing). (p, q) is chosen by AIC
on the training window. Forecasts start from the Kalman predicted state at the origin, which
conditions on every hour that ended at or before the origin, and iterate the state equation
24 times. Back-transform: lognormal adjustment exp(m_h + v_h / 2) - 1.
"""
import hashlib
import json
import math
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")             # statsmodels convergence chatter; flags are recorded

# ---------------------------------------------------------------- frozen settings
ALPHAS = [10 ** (-3 + 0.5 * i) for i in range(15)]    # 0.001 ... 10000
K_FOLDS = 5
SEASONAL = (1, 0, 1, 24)
ARIMA_ORDERS = [(p, 0, q) for p in (1, 2, 3) for q in (0, 1)]   # 6 candidates, AIC
D1_ORDER = (1, 1, 1)                          # ablation: fixed order with differencing
MAXITER = 300


# ---------------------------------------------------------------- metrics (plain Python on purpose:
# the CV choice of alpha must not depend on summation order)
def rmse(actual, predicted):
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


# ---------------------------------------------------------------- seasonal naive
def naive(train_cases, test_cases):
    """Same hour one week earlier (the 168-hour lag)."""
    return [c["lag_counts"][2] for c in test_cases], {}


# ---------------------------------------------------------------- ridge family
def ridge_fit_predict(train, test, alpha, key, n_numeric, correct):
    """Fit ridge on log(1 + cnt), predict rentals. Returns (predictions, smearing factor)."""
    X = np.array([c[key] for c in train])
    y = np.array([math.log(1 + c["cnt"]) for c in train])
    X_test = np.array([c[key] for c in test])
    # Scale the numeric (last n_numeric) columns with TRAINING statistics only.
    mean = X[:, -n_numeric:].mean(axis=0)
    std = X[:, -n_numeric:].std(axis=0)
    X[:, -n_numeric:] = (X[:, -n_numeric:] - mean) / std
    X_test[:, -n_numeric:] = (X_test[:, -n_numeric:] - mean) / std
    # Ridge with an unpenalised intercept: centre X and y, solve (X'X + alpha I) w = X'y.
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc = X - x_mean
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - y_mean))
    intercept = y_mean - x_mean @ w
    # exp(prediction) estimates the median of 1 + cnt; Duan's smearing factor (mean of
    # exp(training residual), training rows only) turns it into a mean.
    smear = 1.0
    if correct:
        smear = float(np.mean(np.exp(y - (X @ w + intercept))))
    log_pred = X_test @ w + intercept
    return [max(math.exp(v) * smear - 1, 0.0) for v in log_pred], smear


def time_ordered_folds(cases, k):
    """Fold i trains on cases [0, start) and validates on the next block. Boundaries are moved
    forward to the next midnight, so a fold never trains on part of a day it forecasts."""
    n = len(cases)
    size = n // (k + 1)

    def snap(i):
        while 0 < i < n and cases[i]["origin"] == cases[i - 1]["origin"]:
            i += 1
        return i

    return [(snap(n - (k - i) * size), snap(n - (k - i) * size + size)) for i in range(k)]


def make_ridge(key, n_numeric, correct=True):
    """Model function: tune alpha by time-ordered CV inside the training cases, then predict."""
    def model(train, test):
        folds = time_ordered_folds(train, K_FOLDS)
        cv = []
        for alpha in ALPHAS:
            scores = []
            for fit_end, valid_end in folds:
                fit_part, valid_part = train[:fit_end], train[fit_end:valid_end]
                pred, _ = ridge_fit_predict(fit_part, valid_part, alpha, key, n_numeric, correct)
                scores.append(rmse([c["cnt"] for c in valid_part], pred))
            cv.append(sum(scores) / len(scores))
        best = cv.index(min(cv))
        pred, smear = ridge_fit_predict(train, test, ALPHAS[best], key, n_numeric, correct)
        return pred, {"alpha": ALPHAS[best], "inner_cv_rmse": cv[best], "smear": smear}
    return model


RIDGE_FAMILY = {
    "naive": naive,
    "ridge": make_ridge("x_plain", 3),                         # primary: no weather
    "ridge_uncorrected": make_ridge("x_plain", 3, correct=False),   # ablation: no smearing
    "ridge_level": make_ridge("x_level", 4),                   # primary: + 7-day level input
    "ridge_weather": make_ridge("x_weather", 7),               # privileged: realized weather
}


# ---------------------------------------------------------------- ARIMA family
def ols(z, X, end):
    ok = ~np.isnan(z[:end])
    return np.linalg.lstsq(X[:end][ok], z[:end][ok], rcond=None)[0]


def fit_error_model(job):
    """Fit one SARIMA error model on training residuals (run in a worker process).
    Fits are deterministic, so a finished fit is cached as JSON and reused when the residual
    series is byte-identical (checked with a fingerprint)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    warnings.filterwarnings("ignore")
    design, month, e_train, order, cache_dir = job
    fingerprint = hashlib.sha256(np.ascontiguousarray(e_train).tobytes()).hexdigest()[:16]
    path = os.path.join(cache_dir, "%s_%s_%s.json" % (design, month, "".join(map(str, order))))
    if os.path.exists(path):
        with open(path) as fh:
            info = json.load(fh)
        if info.get("fingerprint") == fingerprint:
            return design, month, order, info
    t0 = time.time()
    try:
        try:
            init = "stationary"
            res = SARIMAX(e_train, order=order, seasonal_order=SEASONAL, trend="n").fit(
                disp=False, maxiter=MAXITER)
        except np.linalg.LinAlgError:
            # Exact stationary initialisation failed (parameters at the edge of the
            # stationary region): retry once with an approximate diffuse initial state.
            init = "approximate_diffuse"
            res = SARIMAX(e_train, order=order, seasonal_order=SEASONAL, trend="n",
                          initialization="approximate_diffuse").fit(disp=False, maxiter=MAXITER)
        lb = res.test_serial_correlation("ljungbox", lags=[24, 168])[0]
        info = {"aic": float(res.aic), "params": res.params.tolist(),
                "param_names": list(res.param_names),
                "converged": bool(res.mle_retvals.get("converged", False)), "failed": False,
                "init": init, "ljungbox_p_24": float(lb[1][0]), "ljungbox_p_168": float(lb[1][1])}
    except Exception as exc:                  # e.g. the optimiser left the stationary region
        info = {"aic": float("inf"), "params": [], "param_names": [], "converged": False,
                "failed": True, "error": repr(exc)[:200]}
    info["seconds"] = round(time.time() - t0, 1)
    info["fingerprint"] = fingerprint
    info["n_train_hours"] = int(len(e_train))
    with open(path, "w") as fh:
        json.dump(info, fh)
    return design, month, order, info


def select_order(candidates):
    """Frozen rule: lowest AIC among converged fits; if none converged, lowest AIC among fits
    that returned estimates (flagged). Returns (order string, info, flag)."""
    ok = {o: v for o, v in candidates.items() if v["converged"] and not v["failed"]}
    flag = "converged"
    if not ok:
        ok = {o: v for o, v in candidates.items() if not v["failed"]}
        flag = "selected_without_convergence"
    assert ok, "every candidate failed"
    best = min(ok, key=lambda o: ok[o]["aic"])
    return best, candidates[best], flag


def _ssm_matrices(mod):
    def m(name):
        a = np.asarray(mod.ssm[name])
        return a[..., 0] if a.ndim == 3 else a
    T, Z, R, Q, H = m("transition"), m("design"), m("selection"), m("state_cov"), m("obs_cov")
    return T, Z, R @ Q @ R.T, H


def day_ahead(e, params, order, origins, init="stationary"):
    """e: error series (NaN where missing) up to the end of the forecast month.
    For each origin index i, forecast e[i .. i+23] from the predicted state at i, which uses
    e[0 .. i-1] only. Returns ({i + k: (mean, variance)}, filter results)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    kw = {"initialization": "approximate_diffuse"} if init == "approximate_diffuse" else {}
    mod = SARIMAX(e, order=order, seasonal_order=SEASONAL, trend="n", **kw)
    f = mod.filter(np.asarray(params))
    T, Z, RQR, H = _ssm_matrices(mod)
    out = {}
    for i in origins:
        a = f.predicted_state[:, i].copy()
        P = f.predicted_state_cov[:, :, i].copy()
        for k in range(24):
            out[i + k] = ((Z @ a).item(), (Z @ P @ Z.T + H).item())
            a = T @ a
            P = T @ P @ T.T + RQR
    return out, f


def leakage_check(e, params, order, origin, out, init="stationary"):
    """Blank every observation from the origin on and re-filter: forecasts must not change."""
    e_cut = e.copy()
    e_cut[origin:] = np.nan
    cut, _ = day_ahead(e_cut, params, order, [origin], init)
    return max(abs(cut[origin + k][0] - out[origin + k][0]) for k in range(24))


def statsmodels_check(f, origin, out):
    """Compare the hand-written recursion with statsmodels' own dynamic prediction."""
    p = f.get_prediction(start=origin, end=origin + 23, dynamic=True)
    m, v = np.asarray(p.predicted_mean), np.asarray(p.var_pred_mean)
    return (max(abs(m[k] - out[origin + k][0]) for k in range(24)),
            max(abs(v[k] - out[origin + k][1]) for k in range(24)))
