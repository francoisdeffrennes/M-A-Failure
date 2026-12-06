"""Step 17 - How well does the goodwill-decline proxy used for the 2002-2009 Bloomberg history match the impairment label?

On the SEC deals (where both are available) the proxy is built exactly as in bloomberg_history.py: a deal fails if
goodwill at the end of any of the years t+1..t+3 is at most 90% of goodwill at the end of the acquisition year t;
unknown if a year is missing without such a fall. It is compared with the impairment label (fail_acct).
Output: outputs/history/proxy_agreement.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from bloomberg_history import DROP
from run_all import load

ROOT = Path(__file__).resolve().parents[1]


def main():
    ev = load()
    panel = pd.read_parquet(ROOT / "data" / "panel_firmyears.parquet")
    gw = panel.set_index(["cik", "fyear"])["goodwill"]
    gw = gw[~gw.index.duplicated()]
    fut = np.column_stack([gw.reindex(list(zip(ev["cik"], ev["fyear"] + k))).values for k in (1, 2, 3)])
    fallen = (fut <= DROP * ev["goodwill"].values[:, None]).any(axis=1)
    complete = (~np.isnan(fut)).all(axis=1)
    ev["proxy"] = np.where(fallen, 1.0, np.where(complete, 0.0, np.nan))
    rows = []
    for label, d in [("2010-2022", ev), ("2010-2021", ev[ev["fyear"] <= 2021])]:
        k = d[d["fail"].notna() & d["proxy"].notna()]
        rows.append(dict(period=label, deals=len(k), agreement=(k["fail"] == k["proxy"]).mean(),
                         proxy_failure_rate=k["proxy"].mean(), impairment_failure_rate=k["fail"].mean(),
                         proxy_only=int(((k["proxy"] == 1) & (k["fail"] == 0)).sum()),
                         impairment_only=int(((k["proxy"] == 0) & (k["fail"] == 1)).sum())))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs" / "history" / "proxy_agreement.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
