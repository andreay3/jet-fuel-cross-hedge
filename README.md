# Jet fuel cross-hedge with NYMEX heating oil futures

Estimates the minimum-variance hedge ratio for hedging U.S. Gulf Coast jet fuel spot with NYMEX
heating oil / ULSD futures (HO), for a 6-month buy-and-hold hedge in a single contract (no rolling).

- `cross_hedge.ipynb`: the analysis (hedge episodes, regression A on 6-month changes, regression B on
  weekly changes vs days to expiry, number of contracts, caveats)
- `archive/` (archived, no longer maintained): z-score mean-reversion backtests on micro futures spreads,
  using IBKR individual contracts
  - `ag_spreads/grains_spread_backtest.ipynb`: CBOT Micro Wheat (MZW) vs Micro Corn (MZC), 1 against 1
  - `ag_spreads/crush_spread_backtest.ipynb`: soybean crush with Micro Soybeans (MZS), Meal (MZM) and Oil (MZL)
  - `energy_spreads/gasoline_diesel_spread_backtest.ipynb`: NYMEX Micro RBOB (MRB) vs Micro NY Harbor ULSD (MHO),
    1 against 1, with the RBOB summer/winter grade switch at the rolls
  - `energy_spreads/paper_trade.py`: runs that gasoline/diesel strategy once a day on an IBKR paper account
- `helper_functions.py`: shared functions for the notebooks (data loading, episodes, regressions, plots, IBKR download); each one is described in the file
- `data/raw/eia_gulf_coast_jet_fuel_spot_daily.xls`: EIA U.S. Gulf Coast jet fuel spot price, $/gal, daily since 1990 (public data, EIA series `EER_EPJK_PF4_RGC_DPG`)

## Data not included
The HO futures prices come from Interactive Brokers and are not in this repo, because exchange data
licences don't allow redistribution. To download them, run IB Gateway or TWS with API access and NYMEX
market data permissions, then:

```python
import helper_functions as ch
ch.fetch_ibkr_contracts(port=4002)   # HO: writes data/raw/ibkr_ho_contracts.csv and ibkr_<oldest>_full.csv
for sym in ("MZW", "MZC", "MZS", "MZM", "MZL"):   # micro grains for archive/ag_spreads/
    ch.fetch_ibkr_futures(sym)
for sym in ("MRB", "MHO"):                         # micro gasoline / ULSD for archive/energy_spreads/
    ch.fetch_ibkr_futures(sym, exchange="NYMEX")
```

IBKR only keeps contracts that expired within about the last 2 years, so a fresh download covers a
different window from the one in the committed results.

## Requirements
Python 3, pandas, numpy, statsmodels, matplotlib, xlrd, jupyter, and ib_async (only for the download).
