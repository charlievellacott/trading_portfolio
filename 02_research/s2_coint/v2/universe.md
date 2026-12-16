# S2 v2 universe

> Sleeve shelved 2026-12-16. Record only; see `02_research/s2_coint/s2_shelving.md`.

Point-in-time S&P 500 names from `data.ingestion.sp500_universe.constituents_on_or_before`.
Prices from `data.ingestion.equity_fetcher.fetch_ohlcv` with `auto_adjust=False` and `split_adjust=True`: split-adjusted, dividend-unadjusted. A raw split is not a cointegration break. Dividends stay in the close.
GICS industry from `data.ingestion.equity_gics.fetch_yahoo_gics` (**current** Yahoo labels, not historical). That is classification look-ahead. There is no PIT GICS source in this repo.

Pairs are unordered names that share an industry, including industries with only two names. No cross-industry pairs. No sector fallback.

Discovery is Engle-Granger on log prices, both directions, intercept, p < 0.05, both legs I(1), trailing 252 trading days, re-run at quarter-end. The starting book is every passer. H-002 may cap it at the 50 smallest p-values. H-003 may keep only pairs whose 63-day OU half-life on the quarter-end date is in `[5, 30]` trading days.

Liquidity: ADV floor `$5_000_000` at the research cut; report the share dropped.
Survivorship: names without yfinance history are dropped and the drop rate is reported. They are not filled. yfinance has no delisted prices.

Research IS, sealed holdout, and `PAPER_START` stay in `01_data/data_files/s2_coint/v2/s2_cuts.json`. Do not use a v1 letter-universe end date.

Panel artifacts under `01_data/data_files/s2_coint/v2/`:
`s2_candidates_1d.csv`, `s2_panel_1d_{train,full}.parquet`, `s2_rebalance_1d.csv`.
Built by `s2_v2_pair_panel.ipynb` on 1-day bars. Hourly artifacts from the archived ladder are unused.
