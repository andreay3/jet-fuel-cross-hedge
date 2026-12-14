# Jet fuel cross-hedge with NYMEX heating oil futures

Estimates the minimum-variance hedge ratio for hedging U.S. Gulf Coast jet fuel spot with NYMEX
heating oil / ULSD futures (HO), for a 6-month buy-and-hold hedge in a single contract (no rolling).

- `cross_hedge.ipynb`: the analysis (hedge episodes, regression A on 6-month changes, regression B on
  weekly changes vs days to expiry, number of contracts, caveats)
- `ag_spreads/`: z-score mean-reversion backtests on CBOT micro grain spreads, using IBKR individual contracts
  - `grains_spread_backtest.ipynb`: Micro Wheat (MZW) vs Micro Corn (MZC), 1 against 1
  - `crush_spread_backtest.ipynb`: soybean crush with Micro Soybeans (MZS), Meal (MZM) and Oil (MZL)
- `energy_spreads/gasoline_diesel_spread_backtest.ipynb`: the same z-score backtest on NYMEX Micro RBOB (MRB) vs
  Micro NY Harbor ULSD (MHO), 1 against 1, with the RBOB summer/winter grade switch at the rolls
- `hedge_helpers.py`: data loading, episode construction, regressions and plots used by the notebook
- `data/raw/EER_EPJK_PF4_RGC_DPGd.xls`: EIA Gulf Coast jet fuel spot price (public data)
- `results/`: summary tables and charts

## Data not included
The HO futures prices come from Interactive Brokers and are not in this repo, because exchange data
licences don't allow redistribution. To download them, run IB Gateway or TWS with API access and NYMEX
market data permissions, then:

```python
import hedge_helpers as ch
ch.fetch_ibkr_contracts(port=4002)   # HO: writes data/raw/ibkr_ho_contracts.csv and ibkr_<oldest>_full.csv
for sym in ("MZW", "MZC", "MZS", "MZM", "MZL"):   # micro grains for ag_spreads/
    ch.fetch_ibkr_futures(sym)
for sym in ("MRB", "MHO"):                         # micro gasoline / ULSD for energy_spreads/
    ch.fetch_ibkr_futures(sym, exchange="NYMEX")
```

IBKR only keeps contracts that expired within about the last 2 years, so a fresh download covers a
different window from the one in the committed results.

## Requirements
Python 3, pandas, numpy, statsmodels, matplotlib, xlrd, jupyter, and ib_async (only for the download).
