# Can AI Warn an Acquirer? Predicting goodwill-impairment failures in US acquisitions

Capstone project, AI for Finance (Prof. Josep Gisbert), Type A: free application.

**Question.** Can a machine-learning tool tell an acquirer, at the time of the deal, how likely it is that the
acquisition will end in a goodwill impairment (the accounting trace of synergies that did not materialise), and which
losses would such a warning have flagged?

**Answer (out-of-sample test, acquisitions of fiscal 2017-2022, 1,379 deals, real-time design).**

| | Result |
| --- | --- |
| Ranking quality (AUC), regularised logistic model | 0.700 [0.668, 0.730]; literature benchmark 0.696 (difference +0.004 [-0.028, +0.035], not significant) |
| Failure rate, safest to riskiest fifth | 11% -> 20% -> 23% -> 36% -> 50% |
| Alert rule (flag the top third by past deals) | flags 37% of deals, catches 58% of failures and $117bn of $286bn of impairments; flagged deals fail 2.3x as often |
| With 2002-2009 Bloomberg history in training | AUC 0.730 vs 0.699, difference +0.031 [+0.002, +0.057] (declared run); robustness run on the completed download +0.022 [-0.008, +0.049]; over 2010-2022 +0.019 / +0.029 [+0.007, +0.050] |
| Stock market (2,067 deals, 2014-2022) | median riskiest vs safest: -23 pts over 3 years (p = 0.004, exploratory); declared mean test: -8 pts (p = 0.28) |

**Audit note.** The pre-registered run trained the model for fiscal year Y on all deals of years <= Y-3. A final audit
found that 4-10% of those training labels were filed after some year-Y deals were reported (look-ahead). The main
results now use `realtime.py`: every deal is scored by a model trained only on outcomes public before the month its
10-K was filed. The pre-registered run (AUC 0.707 for gradient boosting; 0.727 for a tuned logistic model, +0.034 over
the literature) is kept in `outputs/final`, `outputs/tuning` for transparency; its advantage over the literature does
not survive the correction.

**Extension with longer history (`HISTORY_PLAN.md`).** Bloomberg fundamentals of Russell 3000 members (2001-2012)
give 1,153-1,397 older acquisitions (fiscal 2002-2009, goodwill-decline label), added to the training data only. The
test was declared before the download, amended (data actually obtained) before any model was fitted on it, and run
once; a robustness run on the completed download was declared before it was run. Both are reported in
`outputs/history`, `outputs/history_complete` and `outputs/history/summary.csv` (Figure 6). With more history the
AI tool beats the literature benchmark in all four comparisons by 2-3 AUC points; the difference is significant in two
of the four. Logs of the run attempts: `outputs/history_note.txt`.

The manuscript gives the full analysis, the benchmarks and the limitations.

## Repository layout

```
src/                     all code, one script per step (each file starts with a description)
  extract_sec.py         1  SEC XBRL archive -> 10-K facts as first reported (no restatement look-ahead)
  build_panel.py         2  firm-year panel, acquisition events, failure labels
  fetch_meta.py          3a SIC codes and tickers (SEC submissions API)
  fetch_prices.py        3b Yahoo monthly prices, Fama-French market factor
  features.py               16 deal and buyer indicators + sector
  model.py                  models, walk-forward validation, metrics
  portfolio.py              calendar-time portfolios, BHAR
  run_all.py             4  walk-forward predictions, benchmarks, robustness, portfolios (dev and locked final)
  fetch_old_tickers.py   5  historical tickers of delisted acquirers (read from their own 10-Ks)
  make_bloomberg_template.py  Excel template that downloads their prices on a Bloomberg terminal
  merge_bloomberg.py        name and date checks, Bloomberg monthly returns
  stock_test.py          6  declared stock-market test (STOCK_TEST_PLAN.md)
  stock_test_median.py      exploratory median regression
  market_checks.py          descriptive market checks, Table 3 re-derived from event-level returns
  tuning.py              7  pre-registered design with hyperparameters chosen by time-series CV
  losses_avoided.py      8  alert rule and case studies (pre-registered design)
  robustness_lag.py         robustness: training on deals <= Y-4
  realtime.py            9  CORRECTED real-time walk-forward (main results)
  corrected_results.py  10  Tables 1-4, alert rule, case studies, stock tests on the corrected predictions
  turnover.py              portfolio turnover and trading-cost sensitivity (20/50/100 bps)
  figures.py            11  Figures 1-5
  make_bloomberg_history.py, make_bloomberg_history_complement.py  Bloomberg Excel files for the 2001-2012 history
  bloomberg_history.py  12  history acquisition events and goodwill-decline labels (licensed input, not included)
  realtime_history.py   13  real-time walk-forward with the history added to training (declared run + robustness)
  history_results.py    14  history tables and Figure 6
  history_proxy_check.py 17 agreement of the goodwill-decline proxy with the SEC impairment label (88%, Section 2.7)
  regularisation_check.py 18 exploratory: SEC-only real-time logit with fixed penalties (Section 3.6)
tests/test_pipeline.py  19  checks: real-time labels and tuning folds, training windows, training-only preprocessing,
                            BHAR, history used for training only
HISTORY_PLAN.md             history extension: plan, amendment and robustness run, each written before its run
PREREGISTRATION.md          hypotheses, models and settings frozen before the final test (code hash 8a18c19d6666548c)
STOCK_TEST_PLAN.md          stock test declared before the Bloomberg data were downloaded
outputs/                    every result table (CSV), console logs and figures used in the manuscript
run_everything.sh           reproduces everything in order
```

## How to reproduce

In Google Colab: open `MA_failure_colab.ipynb` (File > Open notebook > GitHub) and run the cells.
On a computer:

```bash
git clone https://github.com/francoisdeffrennes/M-A-Failure.git
cd M-A-Failure
pip install -r requirements.txt     # Python 3.12 or later (the pinned versions need it)
./run_everything.sh
```

`requirements.txt` pins the exact library versions used for the manuscript. With other versions everything runs,
but the gradient-boosting results can move slightly (for example, AUC 0.702 instead of 0.707 with an older
scikit-learn); the logistic models and the literature benchmark are unaffected.

Steps 1-4 need only free data and an internet connection (about 1.4 GB from the SEC). Everything runs on a laptop:
building the dataset takes under an hour; the models, tuning and real-time walk-forward take a few minutes.

### Data sources

| Data | Source | Licence |
| --- | --- | --- |
| Accounting facts (10-K, 2009-2026) | [SEC XBRL company facts](https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip) | public |
| Industry codes, tickers | SEC submissions API | public |
| Monthly prices of listed acquirers | Yahoo Finance chart API (downloaded 2026-11-25) | public, re-downloaded by the code |
| US market and risk-free returns | [Kenneth French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | public |
| Monthly total-return index of delisted acquirers | Bloomberg (`TOT_RETURN_INDEX_GROSS_DVDS`) | licensed: **not included** |
| Total assets, goodwill, cash paid for acquisitions 2001-2012, Russell 3000 members 2001-2009 | Bloomberg (`BS_TOT_ASSET`, `BS_GOODWILL`, `CF_CASH_FOR_ACQUIS_SUBSIDIARIES`, original-reported) | licensed: **not included**; saved predictions are |

**Reproducing without a Bloomberg terminal.** The repository is public. Everything built from free data (SEC, Yahoo,
Kenneth French) is re-downloaded and recomputed by the code. Bloomberg data are licensed, so they are not included;
instead the repository keeps the derived files every Bloomberg-based result needs - event-level three-year returns
(`outputs/stock_test/stock_test_events.csv`, Table 3) and the model predictions of the history extension
(`outputs/history*/predictions.csv`, Table 5 and Figure 6) - so all tables and figures can be checked without a terminal.
The Excel templates (`outputs/bloomberg_template.xlsx`, `src/make_bloomberg_history.py`) re-download the raw data on
any Bloomberg terminal.

The Bloomberg prices are not redistributed. `outputs/bloomberg_template.xlsx` re-downloads them on any Bloomberg
terminal (save the filled file as `data/bloomberg/bloomberg_prices.xlsx`). Without it, the stock test runs on Yahoo
prices only, which covers 63% of deals instead of 85% and is biased toward surviving acquirers. For that reason
`run_everything.sh` re-runs the declared stock test only when the Bloomberg file is present; otherwise it keeps the
saved Table 3 and rebuilds it from the event-level returns (so a run without a terminal never overwrites the declared
result with a Yahoo-only one).
`outputs/stock_test/stock_test_events.csv` holds the event-level three-year returns (derived values, no prices), so
`src/market_checks.py` reproduces Table 3's pre-registered rows without Bloomberg access.
Yahoo prices are re-downloaded at run time, so the stock-market figures depend on the download date and can move
slightly if Yahoo revises its history or answers with a truncated series; `fetch_prices.py` now prints a warning for
any series shorter than 12 months (in the committed run, Arcosa, Integer and LiveRamp were affected).

### One-shot tests

The final walk-forward test and the declared stock test were each run once; a lock file prevented re-runs and
`run_log.txt` records the code hash and every run. `run_everything.sh` passes `--force` so the results can be
reproduced; forced runs are logged as such.

## Timing rule (why there is no look-ahead)

A deal's outcome is known only when the company has filed its 10-K three fiscal years later. In the main design
(`realtime.py`) each deal is scored by a model trained only on deals whose outcome had been filed before the first day
of the month in which the deal's own 10-K was filed. Features use facts as first reported, preprocessing is fitted on
training rows, alert thresholds come from training predictions, and tuning uses validation years whose labels were
also public at the decision date. `tests/test_pipeline.py` checks these rules.

## Use of generative AI

The research idea, design decisions and Bloomberg data extraction are the author's. Claude (Anthropic) wrote the
code and drafted the manuscript; ChatGPT (OpenAI) was used for wording. See the manuscript's acknowledgement.
