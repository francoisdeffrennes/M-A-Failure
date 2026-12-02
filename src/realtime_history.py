"""HISTORY_PLAN.md test, run once: the real-time walk-forward of realtime.py with the Bloomberg 2002-2009 events added
to the TRAINING data. Scores every SEC deal of fiscal 2010-2022 (primary test: 2017-2022; secondary: 2010-2022).

Output: outputs/history/predictions.csv, chosen_settings.csv, results.txt
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import model as md
import realtime as rt
from run_all import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "history"


def _blank_unseen(f):
    """Training sets made only of history deals (early years) have features that are entirely missing; such a
    feature carries no information the model could have learned, so it is set to 0 in training and scored rows."""
    def g(a, tr, te):
        dead = [c for c in md.NUMERIC if tr[c].isna().all()]
        if dead:
            tr, te = tr.copy(), te.copy()
            tr[dead] = 0.0
            te[dead] = 0.0
        return f(a, tr, te)
    return g


def _blank_unseen_tuning(f):
    def g(kind, params, tr, te):
        return _blank_unseen(lambda k, a, b: f(k, params, a, b))(kind, tr, te)
    return g


md.fit_predict = _blank_unseen(md.fit_predict)
rt.md.fit_predict = md.fit_predict
rt.tuning.predict = _blank_unseen_tuning(rt.tuning.predict)

MODELS = ["Base rate", "Literature", "Logit (all)", "GBM", "Logit (all) tuned", "GBM tuned"]


def report(pred, lines):
    for label, d in [("PRIMARY 2017-2022", pred[pred["fyear"] >= 2017]), ("SECONDARY 2010-2022", pred)]:
        d = d[d["fail"].notna()]
        lines.append(f"\n{label}: {len(d):,} deals, failure rate {d['fail'].mean():.1%}")
        for m in MODELS:
            a, lo, hi = md.auc_ci(d, m)
            lines.append(f"  AUC {m:<20} {a:.3f} [{lo:.3f}, {hi:.3f}]")
        for a, b in [("Logit (all) tuned", "Literature"), ("GBM", "Literature"), ("Logit (all)", "Literature")]:
            v, lo, hi = md.auc_diff_ci(d, a, b)
            lines.append(f"  {a} - {b}: {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--complete", action="store_true", help="robustness run on the completed download")
    args = ap.parse_args()
    global OUT
    if args.complete:
        OUT = ROOT / "outputs" / "history_complete"
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / ".run_lock"
    if lock.exists() and not args.force:
        raise SystemExit("History test already run.")
    lock.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))

    ev = load()
    ev = ev[ev["fyear"] <= 2022].copy()
    ev["filed_dt"] = pd.to_datetime(ev["filed"])
    ev["resolved"] = rt.resolved_dates(ev)
    ev["source"] = "sec"
    hist = pd.read_parquet(ROOT / "data" / "bloomberg" / "history" / ("history_events_complete.parquet" if args.complete else "history_events.parquet"))
    hist = hist[hist["fail"].notna()]
    allev = pd.concat([ev, hist[[c for c in hist.columns if c in ev.columns or c == "source"]]], ignore_index=True)
    lines = [f"run {time.strftime('%Y-%m-%d %H:%M:%S')} force={args.force}",
             f"SEC deals 2010-2022: {len(ev):,}; Bloomberg history training deals 2002-2009: {len(hist):,} "
             f"(failure rate {hist['fail'].mean():.1%})"]
    log = []
    pred = rt.score_period(allev, range(2010, 2023), log)
    pred = pred[pred["source"] == "sec"]
    pred.drop(columns=["filed_dt"]).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(log).to_csv(OUT / "chosen_settings.csv", index=False)
    report(pred, lines)
    lines.append("\n" + pd.DataFrame(log).round(3).to_string(index=False))
    (OUT / "results.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
