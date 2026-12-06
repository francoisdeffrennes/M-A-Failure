# Final audit (2026-11-26)

The whole project was re-run from the raw inputs in a clean directory (SEC archive, SEC metadata, Yahoo and
Kenneth French downloads, Bloomberg file). Every intermediate file and every output table and figure of the
pre-registered pipeline was reproduced exactly.

## Inputs checked
- SEC company-facts archive: 20,620 company files, none unparseable; extraction gives the same 2,958,885 facts.
- Kenneth French factors: identical to a fresh download (1,203 months).
- Yahoo prices: 14 of 15 randomly chosen tickers re-downloaded with identical monthly returns (one request rate-limited).
- SEC industry codes: 15 of 15 random companies identical to a fresh query.
- Labels spot-checked against company releases: Baker Hughes 2020 goodwill impairment $14,773m (exact);
  FIS 2022 impairment $17.6bn (pipeline: $17.7bn over 2020-2022).
- Citations checked: Kroll 2026 study, Lev and Gu (Fortune 2024), Gu and Lev (2011), Loughran and Vijh (1997),
  Moeller et al. (2005), FASB goodwill project (2018-2022).

## Problem found: label timing (look-ahead)
The pre-registered design trained the model for fiscal year Y on all deals of years <= Y-3. The outcome of a Y-3 deal
needs the company's fiscal-Y 10-K, which can be filed after some year-Y deals are reported. On average 4-10% of the
training labels (35-40% of the most recent cohort) were not yet public at the scored deal's filing date.

## Fix
`src/realtime.py` scores every deal with a model trained only on deals whose outcome was filed before the first day
of the month in which the deal's own 10-K was filed (tuning validation folds follow the same rule; years without a
usable validation fold keep the default settings). `src/corrected_results.py` recomputes every table on these
predictions; the manuscript reports them as the main results. `tests/test_pipeline.py` checks the rule.

## Effect
- AUC of all trained models: about 0.69-0.70 (pre-registered run: 0.69-0.73).
- Tuned logistic model vs literature benchmark: +0.004 [-0.028, +0.035] (pre-registered run: +0.034 [+0.005, +0.060]).
  The earlier advantage is not claimed. Restricting training to deals <= Y-4 (`src/robustness_lag.py`) gives the same
  conclusion (+0.005).
- Alert rule (tuned logistic): flags 37% of deals, catches 58% of failures and $117bn of $286bn of impairments
  (pre-registered run: 38%, 60%, $143bn).
- Stock tests: declared mean test unchanged (it was run once on the pre-registered predictions: -8.3 pts, p = 0.28);
  same specification on corrected predictions -7.5 pts (p = 0.32); exploratory median -23.0 pts (p = 0.004).

## Other fixes
- Numbers quoted in the manuscript that no script produced (Table 1 metrics for tuned models, market-label AUCs,
  share of acquirers trailing the market) are now written by `tuning.py`, `market_checks.py` and
  `corrected_results.py`.
- Presentation script shortened from 533 to 292 words to fit the strict two-minute limit.
- Manuscript wording: success metrics vs what was pre-registered, public-float definition of valuation, combined
  impairment tag, Bloomberg manual name review (18 companies), case-study deal values.

# Second audit (2026-12-06)

Clean reproduction from a fresh clone (Python 3.13, pinned requirements, SEC/Yahoo/French re-downloaded, Bloomberg
files supplied locally and never committed). All main results reproduce: Tables 1, 2, 4 and 5, quintiles, case
studies, drivers, portfolios and turnover match the committed outputs; real-time AUCs are identical.

## Problems found and fixed in the code
- **Runs without Bloomberg overwrote the declared stock test.** `run_everything.sh` (and notebook cell B5) ran
  `stock_test.py --force` even without `data/bloomberg/bloomberg_prices.xlsx`, replacing Table 3 with a Yahoo-only
  result (N = 1,544, OLS -12.0, p = 0.17). The declared test is now re-run only when the Bloomberg file exists;
  otherwise Table 3 is rebuilt from the saved event-level returns.
- **Silent Yahoo truncation.** Some Yahoo answers contain only a few recent months (ROKU, PCRX, UTZ, ACA, ITGR, RAMP,
  CBZ); in the committed run Arcosa, Integer and LiveRamp silently lost their BHAR. `fetch_prices.py` now warns.
- **Numbers without a producing script.** The 88% proxy agreement (Section 2.7) is now written by
  `history_proxy_check.py`; the Section 3.2 driver rates by `figures.py` (`drivers.csv`); the regularisation
  diagnostic (Section 3.6) by `regularisation_check.py` (exploratory, penalty chosen with hindsight).
- **Tests.** New check that real-time tuning folds use only labels public at the decision date; the history check now
  runs before "all checks passed"; tests run once, at the end of `run_everything.sh`.
- Removed the orphan `outputs/history/table2_alert_rule.csv` (not produced or read by any script).
- Documented limitations: trading costs are charged on entries and exits only (about 55% of turnover); Bloomberg
  "#N/A" goodwill after a deal counts as a fall to zero (21 of 398 history failures).

## Manuscript and slides
Corrected: Table 3 real-time median CI upper bound -10.1 (not -10.2); alert rule catches 36% (not 37%) of failures in
Section 3.6; proxy agreement 88% (not 87.5%). Wording: alert flags 37% of deals; `prior_impair` window t-2..t; serial
threshold 5%; plans were committed together with their results (dates self-reported); the history run's two earlier
launches crashed before scoring. Slides: history training set "up to 3,261 deals with known outcomes" (not 4,442).
