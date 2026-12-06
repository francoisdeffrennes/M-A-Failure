"""Step 18 - EXPLORATORY (added after the history results, during the second audit): is the gain from the 2002-2009
history due to the extra deals, or to the stronger regularisation that tuning can choose once it has validation years?

With the history, real-time tuning finds validation folds from 2017 and picks a strong penalty (C = 0.01) in most test
years (outputs/history/chosen_settings.csv); with SEC data only, 2017-2018 have no usable fold and keep C = 1.
Here the SEC-only real-time walk-forward of realtime.py is re-run with the all-indicator logit at FIXED penalties
(same monthly training sets, preprocessing and test deals). The penalty C = 0.01 is chosen with hindsight, so this is
not a test: it only shows how much of the history gain can be obtained without the history.
Output: outputs/corrected/regularisation_check.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import model as md
import realtime as rt
import tuning
from run_all import load

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PENALTIES = (0.01, 0.1, 1.0)


def main():
    ev = load()
    ev = ev[ev["fyear"] <= 2022].copy()
    ev["filed_dt"] = pd.to_datetime(ev["filed"])
    ev["resolved"] = rt.resolved_dates(ev)
    out = []
    for Y in range(2017, 2023):
        te_all = ev[ev["fyear"] == Y]
        for month, te in te_all.groupby(te_all["filed_dt"].dt.to_period("M")):
            tr = rt.train_set(ev, Y, month.start_time)
            te = te.copy()
            te["Literature"] = md.fit_predict("Literature", tr, te)
            for C in PENALTIES:
                te[f"Logit C={C}"] = tuning.predict("Logit", {"C": C}, tr, te)
            out.append(te)
    k = pd.concat(out)
    k = k[k["fail"].notna()]
    rows = []
    for m in ["Literature"] + [f"Logit C={C}" for C in PENALTIES]:
        r = dict(model=m, auc_2017_2022=roc_auc_score(k["fail"], k[m]))
        r.update({f"auc_{y}": roc_auc_score(g["fail"], g[m]) for y, g in k.groupby("fyear")})
        if m != "Literature":
            r["diff_vs_literature"], r["ci_lo"], r["ci_hi"] = md.auc_diff_ci(k, m, "Literature")
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "outputs" / "corrected" / "regularisation_check.csv", index=False)
    print(f"SEC-only real-time walk-forward, {len(k):,} test deals (exploratory, penalties fixed with hindsight)")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
