"""Step 16 - Tables and figure of the Bloomberg-history extension (HISTORY_PLAN.md).
Reads the predictions of realtime_history.py (declared run: outputs/history; robustness run on the completed download:
outputs/history_complete) and of realtime.py (SEC-only, outputs/corrected). Writes outputs/history/summary.csv,
auc_by_year.csv, alert_rule.csv, quintiles.csv and outputs/figures/fig6_history.png. No Bloomberg values are written.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import model as md

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
RUNS = {"SEC only": O / "corrected" / "predictions_final.csv",
        "History, declared run": O / "history" / "predictions.csv",
        "History, complete data": O / "history_complete" / "predictions.csv"}
M, B = "Logit (all) tuned", "Literature"


def load(run):
    d = pd.read_csv(RUNS[run])
    return d[d["fail"].notna()]


def main():
    rows, years, alert, quint = [], [], [], []
    for run in RUNS:
        d = load(run)
        for period, lo in [("2017-2022", 2017), ("2010-2022", 2010)]:
            x = d[d["fyear"] >= lo]
            if x["fyear"].min() > lo:            # SEC-only run scores 2017-2022 only (final) -> skip 2010-2022
                continue
            for m in [B, "GBM", M]:
                a, l, h = md.auc_ci(x, m)
                rows.append(dict(run=run, period=period, n=len(x), model=m, auc=a, lo=l, hi=h))
            for m in ["GBM", M]:
                v, l, h = md.auc_diff_ci(x, m, B)
                rows.append(dict(run=run, period=period, n=len(x), model=f"{m} - {B}", auc=v, lo=l, hi=h))
        t = d[d["fyear"] >= 2017]
        for y, g in t.groupby("fyear"):
            years.append(dict(run=run, fyear=y, n=len(g), literature=roc_auc_score(g["fail"], g[B]),
                              ai=roc_auc_score(g["fail"], g[M])))
        for m in [B, "GBM", M]:
            f = t[m] >= t[m + "_hi"]
            imp = t["impair_next3"].clip(lower=0)
            alert.append(dict(run=run, model=m, flagged=int(f.sum()), share=f.mean(), fail_flagged=t["fail"][f].mean(),
                              fail_not=t["fail"][~f].mean(), failures_caught=t["fail"][f].sum() / t["fail"].sum(),
                              impair_caught_bn=imp[f].sum() / 1e9, impair_total_bn=imp.sum() / 1e9))
        q = pd.qcut(t[M].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        quint.append(pd.Series(t.groupby(q, observed=False)["fail"].mean().values, index=[1, 2, 3, 4, 5], name=run))
    s = pd.DataFrame(rows)
    s.to_csv(O / "history" / "summary.csv", index=False)
    pd.DataFrame(years).to_csv(O / "history" / "auc_by_year.csv", index=False)
    pd.DataFrame(alert).to_csv(O / "history" / "alert_rule.csv", index=False)
    pd.DataFrame(quint).to_csv(O / "history" / "quintiles.csv")
    print(s.round(3).to_string(index=False))
    print(pd.DataFrame(years).round(3).to_string(index=False))
    print(pd.DataFrame(alert).round(3).to_string(index=False))
    print(pd.DataFrame(quint).round(3).to_string())
    figure(s)


def figure(s):
    d = s[s["model"] == f"{M} - {B}"].reset_index(drop=True)
    lab = [f"{r.run}\n{r.period} ({r.n:,} deals)" for r in d.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axvline(0, color="#666666", lw=1, ls=(0, (3, 3)))
    for i, r in enumerate(d.itertuples()):
        sig = r.lo > 0
        col = "#257de0" if sig else ("#8a8a8a" if r.run == "SEC only" else "#84b9f3")
        y = len(d) - 1 - i
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=2.5, solid_capstyle="round")
        ax.plot(r.auc, y, "o", color=col, ms=8, mec="white", mew=1.5)
        ax.text(r.hi + 0.004, y, f"{r.auc:+.3f}" + ("  significant" if sig else ""), va="center", fontsize=8.5,
                color="#191919")
    ax.set_yticks(range(len(d))[::-1], lab, fontsize=8.5)
    ax.set_xlim(-0.045, 0.1)
    ax.set_xlabel("AUC of the AI tool minus AUC of the literature benchmark (95% bootstrap interval)")
    ax.grid(axis="x", color="#e6e6e6")
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.set_title("Adding 2002-2009 Bloomberg history to the training data", loc="left", fontweight="bold", fontsize=11)
    fig.savefig(O / "figures" / "fig6_history.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
