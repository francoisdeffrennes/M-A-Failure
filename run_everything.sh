#!/usr/bin/env bash
# Reproduces every table and figure of the manuscript, in order. About 1-2 hours, mostly downloads.
# Steps marked (once) were run a single time for the study; --force re-runs them for reproduction and logs it.
set -euo pipefail
cd "$(dirname "$0")"

python src/extract_sec.py            # 1. SEC XBRL archive (downloaded if missing, ~1.4 GB) -> 10-K facts as first reported
python src/build_panel.py            # 2. firm-year panel and acquisition events
python src/fetch_meta.py             # 3a. SIC codes and tickers (SEC submissions API)
python src/fetch_prices.py           # 3b. Yahoo monthly prices and Fama-French market factor

python src/run_all.py --period dev   # 4a. development walk-forward 2014-2016
python src/run_all.py --period final --force   # 4b. locked final test 2017-2022 (once; --force = reproduction)

# 5. Delisted acquirers: historical tickers from their 10-Ks and a Bloomberg Excel template.
python src/fetch_old_tickers.py
python src/make_bloomberg_template.py
#    Manual step (licensed data, not in this repository): open outputs/bloomberg_template.xlsx on a Bloomberg
#    terminal, let the formulas fill, paste as values and save it as data/bloomberg/bloomberg_prices.xlsx.
if [ -f data/bloomberg/bloomberg_prices.xlsx ]; then
  python src/merge_bloomberg.py
  python src/stock_test.py --force   # 6a. declared stock-market test (once; --force = reproduction) -> Table 3
else
  # Without the licensed prices, keep the saved event-level returns (outputs/stock_test/stock_test_events.csv):
  # re-running the test on Yahoo prices alone would replace them with a survivorship-biased sample.
  echo "No Bloomberg file: Table 3 is rebuilt from the saved event-level returns (stock test not re-run)."
fi
python src/stock_test_median.py      # 6b. exploratory median regression -> Table 3 (reads the event-level returns)
python src/tuning.py                 # 7. hyperparameters chosen inside each training window -> Table 1
python src/losses_avoided.py         # 8. alert rule and case studies -> Table 2
python src/market_checks.py          # 9. descriptive market checks quoted in the manuscript
python src/robustness_lag.py         # 10. robustness: training on deals <= Y-4
python src/realtime.py               # 11. CORRECTED real-time walk-forward (main results after the audit)
python src/corrected_results.py      # 12. Tables 1-3 and case studies on the corrected predictions
python src/turnover.py               # 12b. portfolio turnover and trading-cost check
python src/figures.py                # 13. Figures 1-5 (and the Figure 3 values in outputs/corrected/drivers.csv)

# 15-16. Extension with Bloomberg history 2002-2009 (HISTORY_PLAN.md). Needs licensed data, not in this repository:
#   python src/make_bloomberg_history.py  -> outputs/bloomberg_history/stage1_part*.xlsx (needs
#   data/bloomberg/bloomberg_univers.xlsx, the Russell 3000 members from BDS("RAY Index","INDX_MWEIGHT_HIST")).
#   Open each file on a Bloomberg terminal, paste values, save as data/bloomberg/history/FD1..FD5.xlsx.
if ls data/bloomberg/history/FD*.xlsx >/dev/null 2>&1; then
  python src/bloomberg_history.py               # history events and goodwill-decline labels
  python src/realtime_history.py --force        # 15a. declared run (once; --force = reproduction)
  if [ -d data/bloomberg/history/complete ]; then
    python src/bloomberg_history.py --complete
    python src/realtime_history.py --complete --force   # 15b. robustness run on the completed download
  fi
else
  echo "No Bloomberg history files: using the saved predictions in outputs/history*."
fi
python src/history_results.py        # 16. summary tables and Figure 6 from the saved history predictions
python src/history_proxy_check.py    # 17. agreement of the goodwill-decline proxy with the impairment label (SEC deals)
python src/regularisation_check.py   # 18. exploratory: SEC-only real-time logit with fixed penalties (Section 3.6)
python tests/test_pipeline.py        # 19. checks: no look-ahead, real-time labels and tuning folds, preprocessing, BHAR, history
