# S2 v2 universe

Point-in-time S&P 500 names from `data.ingestion.sp500_universe.constituents_on_or_before`.
Prices from `data.ingestion.equity_fetcher.fetch_ohlcv` (`auto_adjust=False`), frozen in the raw vintage `s2v2-20261128` (`01_data/data_files/s2_coint/v2/redundant/` holds the manifest and panel hashes; raw bars live in the external data store).
GICS sector / industry from `data.ingestion.equity_gics.fetch_yahoo_gics` (**current** Yahoo labels, not historical). This is a classification look-ahead and is documented, not removed.

## Fold-local point-in-time screens

The 1d research window is cut into three purged expanding folds. Each fold screens only the names that were S&P members at that fold's train end, with enough history and an ADV floor, and forms pairs inside the same GICS leaf (pool: `sector` or `industry`, frozen by H-001; no unrestricted cross-sector arm). The sealed holdout has its own screen at the research cut (2017-04-27) and is not used for selection.

Each screen chooses the orientation `ticker_y|ticker_x` of a pair; ids carry that orientation. The panel (`s2_panel_1d_{train,full}.parquet`, gitignored) stores rolling OLS / z / half-life / ADF on closes for every pair a registered book rule can select.

## Data policy

- Raw bars: immutable vintage in the external store, listed in a git-tracked manifest.
- Small derived artifacts are in git: `s2_candidates_1d.csv`, `s2_folds_1d.json`, `s2_rebalance_1d.csv`, `s2_cuts.json`.
- Panels are not in git. They are rebuilt by `python -m backtest.s2_coint.vintage_build` and checked against the registered hashes (`verify-a`). Hashes quantise floats so BLAS differences do not matter.
- Only the 1d bar is supported. Yahoo 1h bars are a rolling two-year window and cannot be reproduced; the 1h flow was removed.

## Limits

Survivorship: names without yfinance history (about 38% of the historical members) are dropped and cannot be filled. Liquidity: ADV floor at each screen date. There is no volume column in the panel, so the illiquid-fill rule never triggers.
