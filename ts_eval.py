"""Scoring and uncertainty.

Accuracy is in rentals per hour: RMSE (main), MAE and bias = mean(forecast - actual).

Uncertainty: paired bootstrap over forecast origins (days). Every resample keeps all 24
horizons of a drawn day, and the same draws are used for every model, so RMSE differences
are paired. 95% percentile intervals, 1,000 resamples, seed 0.
  * Day blocks (block length 1): days drawn independently (the main intervals).
  * Moving blocks of L = 3 and 7 consecutive days (sensitivity to dependence between
    adjacent days): ceil(n / L) block starts drawn uniformly from the n - L + 1 possible
    starts, blocks concatenated and cut to n days.
Days are the forecast origins that have at least one scored case, in calendar order.
"""
import math

import numpy as np

N_BOOT = 1000
SEED = 0
BLOCK_LENGTHS = [1, 3, 7]


def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def point_scores(actual, pred):
    e = pred - actual
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)), "cases": int(len(e))}


class DayTables:
    """Per-day (and per day x horizon) sums of squared and absolute errors for each model."""

    def __init__(self, origins, horizons, actual, preds):
        self.days = sorted(set(origins))
        pos = {d: i for i, d in enumerate(self.days)}
        di = np.array([pos[o] for o in origins])
        hi = np.asarray(horizons) - 1
        nd = len(self.days)
        self.n = np.bincount(di, minlength=nd).astype(float)
        self.n_h = np.zeros((nd, 24))
        np.add.at(self.n_h, (di, hi), 1.0)
        self.sse, self.sae, self.sse_h = {}, {}, {}
        for m, p in preds.items():
            e = actual - p
            self.sse[m] = np.bincount(di, weights=e ** 2, minlength=nd)
            self.sae[m] = np.bincount(di, weights=np.abs(e), minlength=nd)
            self.sse_h[m] = np.zeros((nd, 24))
            np.add.at(self.sse_h[m], (di, hi), e ** 2)


def draw_days(n_days, block, rng, n_boot=N_BOOT):
    """Index matrix (n_boot x n_days) of resampled days."""
    if block == 1:
        return rng.integers(0, n_days, size=(n_boot, n_days))
    n_blocks = -(-n_days // block)
    starts = rng.integers(0, n_days - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n_days]


def day_weights(draws, n_days):
    return np.stack([np.bincount(d, minlength=n_days) for d in draws]).astype(float)


def rng_for(block):
    """Block length 1 uses seed 0 (the main intervals); longer blocks get their own stream."""
    return np.random.default_rng(SEED if block == 1 else [SEED, block])


def bootstrap(tab, models, pairs, by_horizon_models=(), by_horizon_pairs=(), block=1):
    W = day_weights(draw_days(len(tab.days), block, rng_for(block)), len(tab.days))
    n = W @ tab.n
    b_rmse = {m: np.sqrt((W @ tab.sse[m]) / n) for m in models}
    out = {"block_days": block,
           "rmse_ci": {m: interval(b_rmse[m]) for m in models},
           "mae_ci": {m: interval((W @ tab.sae[m]) / n) for m in models},
           "diff_ci": {a + "_minus_" + b: interval(b_rmse[a] - b_rmse[b]) for a, b in pairs}}
    if by_horizon_models or by_horizon_pairs:
        with np.errstate(invalid="ignore", divide="ignore"):
            n_h = W @ tab.n_h
            bh = {m: np.sqrt((W @ tab.sse_h[m]) / n_h)
                  for m in set(by_horizon_models) | {x for p in by_horizon_pairs for x in p}}
        out["rmse_by_h_ci"] = {m: [interval(bh[m][:, h]) for h in range(24)] for m in by_horizon_models}
        out["diff_by_h_ci"] = {a + "_minus_" + b: [interval(bh[a][:, h] - bh[b][:, h]) for h in range(24)]
                               for a, b in by_horizon_pairs}
    return out


def acf(x, lags):
    x = np.asarray(x, float) - np.mean(x)
    denom = float(x @ x)
    return [float(x[k:] @ x[:-k] / denom) for k in lags]


def dm_test(d, max_lag=6):
    """Diebold-Mariano style test that the mean daily loss differential is zero, with a
    Newey-West (Bartlett) long-run variance. d: daily sum of squared-error differences."""
    d = np.asarray(d, float)
    n = len(d)
    dc = d - d.mean()
    gamma = [float(dc[k:] @ dc[:n - k]) / n for k in range(max_lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (max_lag + 1)) * gamma[k] for k in range(1, max_lag + 1))
    stat = float(d.mean() / math.sqrt(lrv / n))
    return {"statistic": stat, "p_two_sided": math.erfc(abs(stat) / math.sqrt(2)),
            "max_lag_days": max_lag, "days": n}
