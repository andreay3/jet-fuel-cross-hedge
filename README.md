# Jet fuel cross-hedge with NYMEX heating oil futures

Estimates the minimum-variance hedge ratio for hedging U.S. Gulf Coast jet fuel spot with NYMEX
heating oil / ULSD futures (HO), for a 6-month buy-and-hold hedge in a single contract (no rolling).

- `cross_hedge.ipynb`: the analysis (hedge trades, the hedge ratio for a 6-month hedge, the hedge ratio by
  days to expiry from weekly changes, caveats)
- `spread_backtest.ipynb`: a simple trading strategy assuming the spread always mean-reverts
- `helper_functions.py`: shared functions for the notebooks (data loading, trades, regressions, plots, IBKR download)
- `in_progress` folder: work in progress extensions

## Data not included
The HO futures prices come from Interactive Brokers and are not in this repo, because exchange data
licences don't allow redistribution. To download them, run IB Gateway or TWS with API access and NYMEX
market data permissions, then:

```python
import helper_functions as ch
ch.fetch_ibkr_contracts(port=4002)   # HO: writes data/raw/ibkr_ho_contracts.csv and ibkr_<oldest>_full.csv
```

IBKR only keeps contracts that expired within about the last 2 years, so a fresh download covers a
different window from the one in the committed results.

## Requirements
Python 3, pandas, numpy, scipy, statsmodels, matplotlib, xlrd, jupyter, arch, scikit-learn and xgboost (the last three
for `in_progress/spot_returns_regression.ipynb`), and ib_async (only for the download).
