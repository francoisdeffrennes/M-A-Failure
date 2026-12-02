# Extension with Bloomberg history (2002-2009): declared before the data are downloaded

Written 2026-11-26, before any Bloomberg fundamentals were pulled. Complementary to the main study; run once and
reported whatever the result.

## Motivation (stated honestly)
Under the real-time design, the tuned logistic model and the literature benchmark have the same AUC on the 2017-2022
test (+0.004). The by-year pattern (benchmark better in 2017-2018, when tuning had too little history; model better
from 2019) was noticed after seeing the results. Adding older history is the only way to test, with data the model
has not used, whether more history changes the comparison.

## Data
Annual fundamentals of US-listed non-financial companies for fiscal 2001-2012 from Bloomberg, original-reported values
where available (FILING_STATUS = OR), universe = historical members of the Russell 3000 at each year end 2001-2009
(survivorship-free). Variables mapped one-to-one to the SEC variables; variables Bloomberg does not provide are left
missing and handled by the same imputation. Acquisition events, failure labels and features use exactly the SEC
definitions (build_panel.py, features.py). Fiscal years 2002-2009 only (goodwill impairment-only regime from 2002).

## Use
The Bloomberg events are added to the TRAINING data only. The test set is unchanged: SEC deals of fiscal 2017-2022,
real-time rule (a training label counts only if resolved before the month the test deal is filed; Bloomberg deals of
2002-2009 are all resolved by 2013). Tuning as in realtime.py.

## Hypothesis and test (one specification)
H6: with the 2002-2009 history added, the tuned logistic model's AUC exceeds the literature benchmark's AUC on the
2017-2022 test. Reported: AUC of every model with 95% bootstrap intervals, the difference tuned logistic - literature
with its 95% bootstrap interval (2,000 resamples), and Table 2 (alert rule). H6 is supported only if the interval of
the difference is above zero.

## Secondary analysis (declared 2026-11-26 13:15, still before any Bloomberg data)
With the 2002-2009 history, deals of fiscal 2010-2016 can also be scored under the same real-time rule. Reported as
secondary: the same AUC difference (tuned logistic - literature) on all scored SEC deals of fiscal 2010-2022.
The primary test remains 2017-2022.

## Amendment (2026-11-27 12:50, after the Bloomberg download, before any model was fitted on it)
What the terminal actually delivered, and how the plan adapts. Nothing below was chosen by looking at model results.
- Universe: 5,301 tickers (Russell 3000 members at year ends 2001-2009, live tickers collapsed to the US composite).
- Fields obtained: total assets and goodwill, fiscal 2001-2012, original-reported. One of five files (1,061 companies)
  was saved before Bloomberg finished: its fiscal 2001, 2005, 2009 and 2010 values are missing; it is used as is.
- Not obtained: cash paid for acquisitions before fiscal 2009 (the original-reported series starts in 2009), and the
  stage-2 fields (equity, liabilities, cash, intangibles, revenue, income, operating cash flow, market value); the Excel
  add-in stopped working on the terminal. The user asked to proceed with the data in hand.
- Consequences (fixed now): deal value = max(cash paid where available, goodwill increase); gw_share and stock_share are
  left missing (gw_share would otherwise be 1 by construction); sector = "Unknown" (no SIC; it acts as a history
  indicator); prior_impair missing; leverage, cash, profitability, growth, intangibles, valuation missing. All missing
  values go through the unchanged training-only imputation with missing-value flags.
- Financial companies excluded where Bloomberg's GICS sector is Financials or Real Estate, or the name contains
  BANK, BANC, FINANCIAL, INSURANCE, ASSURANCE, TRUST, REIT, CAPITAL CORP, SAVINGS, HOLDINGS BANK, PROPERTIES, REALTY.
- Events: as SEC (beginning assets >= $50m, goodwill increase > 0, deal value >= 10% of beginning assets), fiscal
  2002-2009, and only years in which the company had already been an index member at a year end <= that year.
- Label: the validated proxy (goodwill falls to <= 90% of its post-deal level within three years); unknown if the
  company stops reporting before t+3 without such a fall. Outcome treated as public on 31 March of t+4.
- Test, decision rule and secondary analysis unchanged. Run once (src/realtime_history.py, lock file).

## Robustness run with the completed download (declared 2026-11-27 13:05, after the main history run above)
After the main history run, the user re-downloaded file 3 completely and the two complement files. Complement 1 came
back empty; complement 2 shows that Bloomberg has no cash-paid-for-acquisitions data before fiscal 2009 even without the
original-reported override, so the deal-value rule above stays. Declared before running: the main history result above
remains the reported test (it was the pre-declared single run). One robustness run is made with (a) the complete file 3
and (b) financial companies also excluded when Bloomberg's INDUSTRY_SECTOR is "Financial" (available for half of the
companies). Everything else identical. Reported whatever the result, next to the main run.
