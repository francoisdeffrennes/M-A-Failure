"""Step 10b - Turnover and trading-cost check of the calendar-time portfolios (corrected predictions).

Same holdings as corrected_results.py (enter the month after the acquisition-year 10-K, hold 36 months, equal
weight, Yahoo prices). Monthly turnover = (stocks entering + stocks leaving) / (2 x stocks held), the share of the
portfolio replaced each month, plus the drift back to equal weights. Also re-computes the low-minus-high alpha with
50 and 100 bps per trade instead of 20. Note: portfolio.py charges the cost on entries and exits only (about 55% of the
turnover); the monthly rebalancing drift (about 45%) is reported here but not charged in the alpha.
Output: outputs/corrected/turnover.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import portfolio as pf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "corrected"


def turnover(h, rets, months):
    R = rets.copy()
    R.index = pd.PeriodIndex(R.index, freq="M")
    rows = []
    for m in months:
        live = h[(h["entry"] <= m) & (h["exit"] >= m)]
        live = live[live["ticker"].isin(R.columns)]
        live = live[[pd.notna(R.at[m, t]) if m in R.index else False for t in live["ticker"]]]
        for k, g in {"All acquirers": live, "Low risk": live[live["group"] == "Low risk"],
                     "High risk": live[live["group"] == "High risk"]}.items():
            n = len(g)
            if n:
                rows.append(dict(month=m, portfolio=k, n=n,
                                 replaced=((g["entry"] == m).sum() + (g["exit"] == m).sum()) / (2 * n),
                                 drift=0.5 * np.abs(R.loc[m, g["ticker"]].values - R.loc[m, g["ticker"]].mean()).mean()
                                 / (1 + R.loc[m, g["ticker"]].mean())))
    return pd.DataFrame(rows)


def main():
    f = pd.read_csv(OUT / "predictions_final.csv")
    px = pd.read_csv(ROOT / "data" / "prices" / "monthly_adjclose.csv", index_col=0)
    ff = pd.read_csv(ROOT / "data" / "prices" / "ff_monthly.csv", index_col=0)
    ff.index = pd.PeriodIndex(ff.index, freq="M")
    rets = pf.monthly_returns(px)
    f = f.assign(ticker=f["tickers"].fillna("").str.split("|").str[0].replace("", np.nan))
    f["ticker"] = f["ticker"].where(f["ticker"].isin(px.columns))
    res = []
    for mname in ["GBM", "Logit (all) tuned"]:
        h = pf.holdings(f, mname, mname + "_lo", mname + "_hi")
        months = pd.period_range(h["entry"].min(), min(h["exit"].max(), ff.index[-1]), freq="M")
        t = turnover(h, rets, months)
        g = t.groupby("portfolio")[["n", "replaced", "drift"]].mean()
        for k, r in g.iterrows():
            res.append(dict(model=mname, portfolio=k, avg_stocks=r["n"], monthly_turnover=r["replaced"] + r["drift"],
                            annual_turnover=12 * (r["replaced"] + r["drift"]),
                            annual_cost_20bps=12 * (r["replaced"] + r["drift"]) * 2 * 0.002))
        for bps in (20, 50, 100):
            pf.COST_BPS = bps
            port = pf.portfolio_returns(h, rets, months)
            s = pf.stats(port["Low - High"], ff["rf"].reindex(months), ff["mkt_rf"].reindex(months))
            res.append(dict(model=mname, portfolio=f"Low - High, {bps} bps", alpha_ann=s["alpha_ann"],
                            alpha_t=s["alpha_t"], sharpe=s["sharpe"]))
        pf.COST_BPS = 20
    out = pd.DataFrame(res)
    out.to_csv(OUT / "turnover.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
