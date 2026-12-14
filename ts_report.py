"""Figures and LaTeX tables for the paper, read from results/<stage>/results.json.

    python ts_report.py          (after ts_run.py validation and ts_run.py test)

Post-processing only: it reads results files and never refits or rescores, so it is not
part of the frozen pipeline. Outputs go to results/report/.
Figures are drawn at the NeurIPS text width (5.5 in), smallest text 7 pt.
"""
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "report")
WIDTH = 5.5

# one colour, marker and line style per model, used in every figure
STYLE = {
    "naive": dict(color="#7a7a7a", marker="o", ls="--", label="Seasonal naive"),
    "ridge": dict(color="#6b8fbf", marker="s", ls="-", label="Ridge (baseline)"),
    "ridge_level": dict(color="#1d4f91", marker="D", ls="-", label="Ridge + level"),
    "arima": dict(color="#cf4f14", marker="^", ls="-", label="ARIMA"),
}
LABEL = {"naive": "Seasonal naive", "ridge": "Ridge (baseline)", "ridge_level": "Ridge + level",
         "arima": "ARIMA", "ridge_uncorrected": "Ridge, no smearing",
         "arima_uncorrected": "ARIMA, no bias adjustment", "arima_d1": "ARIMA, $d=1$",
         "sarima_nocal": "SARIMA, no calendar", "ridge_weather": "Ridge, realized weather$^\\dagger$",
         "arima_weather": "ARIMA, realized weather$^\\dagger$", "combo": "Mean of ARIMA and ridge"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def load(stage):
    with open(os.path.join(RES, stage, "results.json")) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- figures
def fig_horizon(val, test, path):
    """RMSE by horizon (top) and paired difference ARIMA - ridge + level (bottom)."""
    panels = [(val["subsets"]["apr_jun"], "Validation, Apr–Jun 2012")]
    if test:
        panels.append((test["subsets"]["jul_dec"], "Test, Jul–Dec 2012"))
    fig, axes = plt.subplots(2, len(panels), figsize=(WIDTH, 4.0), sharex=True, sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [1.6, 1], "wspace": 0.06, "hspace": 0.12})
    hs = list(range(1, 25))
    for col, (s, title) in enumerate(panels):
        top, bot = axes[0, col], axes[1, col]
        bh = s["by_horizon"]
        for m in ["naive", "ridge", "ridge_level", "arima"]:
            st = STYLE[m]
            top.plot(hs, bh["rmse"][m], color=st["color"], marker=st["marker"], ls=st["ls"],
                     lw=1.8 if m in ("arima", "ridge_level") else 1.1, ms=3, label=st["label"])
            if m in ("arima", "ridge_level"):
                ci = bh["rmse_ci"][m]
                top.fill_between(hs, [c[0] for c in ci], [c[1] for c in ci], color=st["color"],
                                 alpha=0.13, lw=0)
        top.set_title("%s (%d origins)" % (title, s["origins"]))
        diff = [a - b for a, b in zip(bh["rmse"]["arima"], bh["rmse"]["ridge_level"])]
        ci = bh["diff_ci"]["arima_minus_ridge_level"]
        bot.fill_between(hs, [c[0] for c in ci], [c[1] for c in ci], color=STYLE["arima"]["color"],
                         alpha=0.18, lw=0)
        bot.plot(hs, diff, color=STYLE["arima"]["color"], marker="^", ms=3, lw=1.5)
        bot.axhline(0, color="black", lw=0.7, ls=":")
        bot.set_xticks([1, 4, 8, 12, 16, 20, 24])
        bot.set_xlabel("Horizon $h$ (hours after the 00:00 origin)")
        for ax in (top, bot):
            ax.margins(x=0.02)
    axes[0, 0].set_ylim(0, None)
    axes[0, 0].set_ylabel("RMSE (rentals per hour)")
    axes[1, 0].set_ylabel("ARIMA $-$ ridge + level\n(below 0: ARIMA better)")
    axes[0, 0].legend(loc="upper left", ncol=1, handlelength=2.2)
    fig.savefig(path)
    return fig


def fig_bias(val, test, path):
    """Weekly bias of the forecasts, validation and test."""
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    for m in ["ridge", "ridge_level", "arima"]:
        st = STYLE[m]
        xs, ys = [], []
        for res, key in [(val, "apr_jun")] + ([(test, "jul_dec")] if test else []):
            for w in res["subsets"][key]["weekly_bias"]:
                xs.append(datetime.strptime(w["week_start"], "%Y-%m-%d"))
                ys.append(w[m])
        ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"], ms=2.5,
                lw=1.6 if m != "ridge" else 1.1, label=st["label"])
    ax.axhline(0, color="black", lw=0.7, ls=":")
    if test:
        ax.axvspan(datetime(2012, 7, 1), datetime(2012, 8, 1), color="#bbbbbb", alpha=0.25, lw=0)
        ax.axvline(datetime(2012, 7, 1), color="#6b6b6b", lw=0.8)
        ax.text(datetime(2012, 7, 3), 0.97, "test starts\n(July previously inspected)", transform=ax.get_xaxis_transform(),
                va="top", fontsize=7, color="#6b6b6b")
    ax.set_ylabel("Mean error, forecast $-$ actual\n(rentals per hour, by week)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(loc="lower left", ncol=3)
    ax.margins(x=0.01)
    fig.savefig(path)
    return fig


def fig_trace(val, path):
    import csv
    path_trace = os.path.join(RES, "validation", "trace_2012-05-16.csv")
    rows = list(csv.DictReader(open(path_trace))) if os.path.exists(path_trace) else []
    if not rows or "arima" not in rows[0]:
        rows = list(csv.DictReader(open(os.path.join(RES, "validation", "trace_arima_2012-05-16.csv"))))
    hs = [int(r["h"]) for r in rows]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    ax.plot(hs, [int(r["actual"]) for r in rows], color="black", lw=1.8, marker="o", ms=3, label="Actual")
    for m in ["naive", "ridge", "ridge_level", "arima"]:
        st = STYLE[m]
        ax.plot(hs, [float(r[m]) for r in rows], color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=1.2, ms=3, label=st["label"])
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Horizon $h$ (target interval is hour $h-1$ to $h$ on 16 May 2012)")
    ax.set_ylabel("Rentals per hour")
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", ncol=1)
    fig.savefig(path)
    return fig


# ---------------------------------------------------------------- tables
def ci(c, fmt="%.1f"):
    return "[%s, %s]" % (fmt % c[0], fmt % c[1])


def signed(x):
    return ("$+%.1f$" % x) if x >= 0 else ("$-%.1f$" % -x)


def sci(c):
    return "[%s, %s]" % (signed(c[0]), signed(c[1]))


def tab_pooled(val, test, path):
    v, t, a = (val["subsets"]["apr_jun"], test["subsets"]["jul_dec"], test["subsets"]["aug_dec"])
    lines = [r"\begin{tabular}{@{}lccrcr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Validation, Apr--Jun} & \multicolumn{3}{c}{Test, Jul--Dec} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
             r"Model & RMSE [95\% CI] & Bias & RMSE [95\% CI] & MAE & Bias \\", r"\midrule"]
    groups = [["naive", "ridge", "ridge_level", "arima"],
              ["ridge_uncorrected", "arima_uncorrected", "arima_d1", "sarima_nocal", "combo"],
              ["ridge_weather", "arima_weather"]]
    for gi, g in enumerate(groups):
        for m in g:
            pv, pt = v["pooled"][m], t["pooled"][m]
            name = (r"\textbf{%s}" % LABEL[m]) if m in ("ridge_level", "arima") else LABEL[m]
            lines.append("%s & %.1f %s & %s & %.1f %s & %.1f & %s \\\\" % (
                name, pv["rmse"], ci(pv["rmse_ci"]), signed(pv["bias"]), pt["rmse"], ci(pt["rmse_ci"]),
                pt["mae"], signed(pt["bias"])))
        if gi < len(groups) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(path, lines)


def tab_contrasts(val, test, path):
    subs = [val["subsets"]["apr_jun"], test["subsets"]["jul_dec"], test["subsets"]["aug_dec"]]
    keys = ["arima_minus_ridge_level", "arima_minus_ridge", "ridge_level_minus_ridge",
            "ridge_minus_naive", "ridge_level_minus_naive", "arima_minus_naive"]
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Contrast & Blocks & Validation & Test, Jul--Dec & Test, Aug--Dec \\", r"\midrule"]
    for k in keys:
        a, b = k.split("_minus_")
        name = "%s $-$ %s" % (LABEL[a], LABEL[b])
        for L in ["1", "3", "7"]:
            cells = []
            for s in subs:
                d = s["differences"][k]
                c = d["ci_by_block"][L]
                star = "$^\\ast$" if not (c[0] <= 0 <= c[1]) else ""
                cells.append(("%s " % signed(d["diff"]) if L == "1" else "") + sci(c) + star)
            lines.append("%s & %s-day & %s \\\\" % (name if L == "1" else "", L, " & ".join(cells)))
        if k != keys[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(path, lines)


def tab_month(val, test, path):
    models = ["naive", "ridge", "ridge_level", "arima"]
    months = [(val, "apr_jun"), (test, "jul_dec")]
    cols = []
    for res, key in months:
        for lab, sc in res["subsets"][key]["by_month"].items():
            cols.append((lab, sc))
    head = " & ".join(datetime.strptime(l, "%Y-%m").strftime("%b") for l, _ in cols)
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", r"\toprule",
             "Model & " + head + r" \\", r"\midrule",
             "Cases & " + " & ".join(str(sc["cases"]) for _, sc in cols) + r" \\"]
    for m in models:
        lines.append(LABEL[m] + " & " + " & ".join("%.1f" % sc[m]["rmse"] for _, sc in cols) + r" \\")
    lines.append(r"\midrule")
    for m in models[1:]:
        lines.append(LABEL[m] + " bias & " + " & ".join(signed(sc[m]["bias"]) for _, sc in cols) + r" \\")
    lines.append(r"\midrule")
    orders = [s["order"] for s in val["arima_selection"]["arima"]] + [s["order"] for s in test["arima_selection"]["arima"]]
    lines.append("ARIMA order & " + " & ".join("(%s)" % o.strip("()").replace(" ", "") for o in orders) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    _write(path, lines)


def _write(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    style()
    val = load("validation")
    test = load("test") if os.path.exists(os.path.join(RES, "test", "results.json")) else None
    figs = {"fig_horizon.png": fig_horizon(val, test, os.path.join(OUT, "fig_horizon.png")),
            "fig_bias.png": fig_bias(val, test, os.path.join(OUT, "fig_bias.png")),
            "fig_trace.png": fig_trace(val, os.path.join(OUT, "fig_trace.png"))}
    if test:
        tab_pooled(val, test, os.path.join(OUT, "tab_pooled.tex"))
        tab_contrasts(val, test, os.path.join(OUT, "tab_contrasts.tex"))
        tab_month(val, test, os.path.join(OUT, "tab_month.tex"))
    print("wrote", sorted(os.listdir(OUT)))
    return figs


if __name__ == "__main__":
    main()
