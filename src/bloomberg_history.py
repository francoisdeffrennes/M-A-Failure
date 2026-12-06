"""Bloomberg history (HISTORY_PLAN.md): acquisition events of fiscal 2002-2009 from Bloomberg total assets and
goodwill, with the goodwill-decline proxy label. Training data only.

Input : data/bloomberg/history/FD1..FD5.xlsx (licensed; not in the repository)
Output: data/bloomberg/history/history_events.parquet
"""
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "bloomberg" / "history"
YEARS = range(2001, 2013)
FIN_NAME = re.compile(r"\b(?:BANK|BANC|BANCORP|BANCSHARES|FINANCIAL|INSURANCE|ASSURANCE|TRUST|REIT|SAVINGS|PROPERTIES|REALTY)\b"
                      r"|CAPITAL CORP")
EVENT_SIZE, MIN_ASSETS, DROP = 0.10, 50e6, 0.90


def read(src=SRC):
    d = []
    for f in sorted(src.glob("FD*.xlsx")):
        rows = list(openpyxl.load_workbook(f, data_only=True)["data"].iter_rows(values_only=True))
        d.append(pd.DataFrame(rows[1:], columns=rows[0]))
    d = pd.concat(d, ignore_index=True)
    d = d[~d["figi"].astype(str).str.startswith("#")].drop_duplicates("figi")
    d["industry_sector"] = None
    for f in sorted(SRC.glob("C*.xlsx")):                      # complement files (robustness run only)
        rows = list(openpyxl.load_workbook(f, data_only=True)["data"].iter_rows(values_only=True))
        c = pd.DataFrame(rows[1:], columns=rows[0]).set_index("bloomberg_ticker")["industry_sector"]
        d["industry_sector"] = d["industry_sector"].fillna(d["bloomberg_ticker"].map(c))
    long = []
    for y in YEARS:
        long.append(pd.DataFrame({"figi": d["figi"], "name": d["name"], "gics": d["gics_sector"], "isector": d["industry_sector"],
                                  "first_index_year": d["first_index_year"], "fyear": y,
                                  **{v: pd.to_numeric(d[f"{v}_{y}"], errors="coerce") * 1e6
                                     for v in ("assets", "goodwill", "cash_acq")}}))
    p = pd.concat(long, ignore_index=True)
    p["goodwill"] = p["goodwill"].where(p["assets"].notna())   # goodwill without assets = misaligned year
    # no goodwill reported = none. Known limitation (second audit): when Bloomberg returns "#N/A N/A" for goodwill in a
    # year after the deal, this 0 counts as a fall in goodwill; 21 of the 398 failures of the declared run (22 of 457
    # in the robustness run) come only from such a cell. Kept as declared; reported as a limitation.
    p.loc[p["assets"].notna() & p["goodwill"].isna(), "goodwill"] = 0.0
    return p.sort_values(["figi", "fyear"]).reset_index(drop=True)


def events(p, use_isector=False):
    g = p.groupby("figi")
    p["assets_lag"] = g["assets"].shift(1)
    p["goodwill_lag"] = g["goodwill"].shift(1)
    p["gw_added"] = p["goodwill"] - p["goodwill_lag"]
    paid = (-p["cash_acq"]).clip(lower=0)                       # Bloomberg reports cash paid as a negative flow
    p["deal_value"] = np.maximum(paid.fillna(0), p["gw_added"].fillna(0))
    p["acq_size"] = p["deal_value"] / p["assets_lag"]
    fut = [g["goodwill"].shift(-k) for k in (1, 2, 3)]
    fallen = np.column_stack([(f <= DROP * p["goodwill"]).values for f in fut]).any(axis=1)
    complete = np.column_stack([f.notna().values for f in fut]).all(axis=1)
    p["fail"] = np.where(fallen, 1.0, np.where(complete, 0.0, np.nan))
    # serial acquirer: other large acquisition years in t-3..t-1 (same 5% threshold as SEC)
    big = (p["acq_size"] >= 0.05).astype(float)
    p["serial"] = sum(big.groupby(p["figi"]).shift(k).fillna(0) for k in (1, 2, 3))
    fin = p["gics"].isin(["Financials", "Real Estate"]) | p["name"].astype(str).str.upper().str.contains(FIN_NAME)
    if use_isector:
        fin = fin | (p["isector"] == "Financial")
    ev = p[(p["fyear"].between(2002, 2009)) & (p["acq_size"] >= EVENT_SIZE) & (p["gw_added"] > 0)
           & (p["assets_lag"] >= MIN_ASSETS) & (p["first_index_year"] <= p["fyear"]) & ~fin].copy()
    return ev, fin


def features(ev):
    e = ev.copy()
    e["acq_size"] = e["acq_size"].clip(upper=3)
    e["log_assets"] = np.log(e["assets_lag"])
    e["gw_assets"] = (e["goodwill"] / e["assets"]).clip(0, 1)
    for c in ["gw_share", "stock_share", "leverage", "cash_assets", "roa", "ocf_assets", "op_margin", "rev_growth",
              "gw_equity", "intang_assets", "valuation", "prior_impair"]:
        e[c] = np.nan
    e["sector"] = "Unknown"
    e["filed_dt"] = pd.to_datetime((e["fyear"] + 1).astype(str) + "-03-01")
    e["resolved"] = pd.to_datetime((e["fyear"] + 4).astype(str) + "-03-31")
    e["source"] = "bloomberg_history"
    e["cik"] = e["figi"]
    return e


def main():
    import sys
    complete = "--complete" in sys.argv
    p = read(SRC / "complete" if complete else SRC)
    ev, fin = events(p, use_isector=complete)
    e = features(ev)
    e.to_parquet(SRC / ("history_events_complete.parquet" if complete else "history_events.parquet"), index=False)
    print(f"companies {p['figi'].nunique():,}; financial excluded {p.loc[fin,'figi'].nunique():,}")
    print(f"events 2002-2009: {len(e):,}; outcome known {e['fail'].notna().sum():,}; failure rate {e['fail'].mean():.1%}")
    print(e.groupby("fyear")["fail"].agg(["size", "count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
