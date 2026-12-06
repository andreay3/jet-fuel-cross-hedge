# Jet fuel cross-hedge with NYMEX heating oil futures

Estimates the minimum-variance hedge ratio for hedging U.S. Gulf Coast jet fuel spot with NYMEX
heating oil / ULSD futures (HO), for a 6-month buy-and-hold hedge in a single contract (no rolling).

- `cross_hedge.ipynb`: the analysis (hedge episodes, regression A on 6-month changes, regression B on
  weekly changes vs days to expiry, number of contracts, caveats)
- `hedge_helpers.py`: data loading, episode construction, regressions and plots used by the notebook
- `data/raw/EER_EPJK_PF4_RGC_DPGd.xls`: EIA Gulf Coast jet fuel spot price (public data)
- `results/`: summary tables and charts

## Data not included
The HO futures prices come from Interactive Brokers and are not in this repo, because exchange data
licences don't allow redistribution. To download them, run IB Gateway or TWS with API access and NYMEX
market data permissions, then:

```python
import hedge_helpers as ch
ch.fetch_ibkr_contracts(port=4002)   # writes data/raw/ibkr_ho_contracts.csv and ibkr_<oldest>_full.csv
```

IBKR only keeps contracts that expired within about the last 2 years, so a fresh download covers a
different window from the one in the committed results.

## Requirements
Python 3, pandas, numpy, statsmodels, matplotlib, xlrd, jupyter, and ib_async (only for the download).
