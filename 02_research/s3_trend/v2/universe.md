# S3 v2 — universe

`UNIVERSE_STAR` is locked to **B** (`ETF_MULTI`): the same 19 ETFs as v1.

| Sleeve | Tickers |
|---|---|
| Equities | SPY, QQQ, IWM, EFA, EEM, EWJ, FXI |
| Bonds and credit | SHY, IEF, TLT, TIP, LQD, HYG |
| Commodities | GLD, SLV, DBC, USO, DBA |
| USD | UUP |

Costs: `B_ETF_ALPACA`. Signal at the close of `t`, fill at the next session open.

## Sample cut

| Window | Dates |
|---|---|
| Research IS | 2007-01-01 through **2019-12-31** (`S3_RESEARCH_IS_END`) |
| Out-of-sample | **2020-01-01 onward** — opened only in the final OOS notebook |

Note: the 2020+ window was previously viewed on the **v1** algorithm (simple sign TSMOM).
v2 is a different strategy (vol-scaled EWMAC book). Document this when reading OOS.

FX book A and the event sleeve stay in **v1 only**.
