# Jet fuel cross-hedge with NYMEX heating oil futures

Estimates the minimum-variance hedge ratio for hedging U.S. Gulf Coast jet fuel spot with NYMEX
heating oil / ULSD futures (HO), for a 6-month buy-and-hold hedge in a single contract (no rolling).

- `cross_hedge.ipynb`: the analysis (hedge trades, the hedge ratio for a 6-month hedge, the hedge ratio by
  days to expiry from weekly changes, caveats)
- `spot_returns_regression.ipynb`: jet fuel spot returns regressed on Gulf Coast ULSD, NY Harbor ULSD and NY Harbor
  heating oil spot returns (daily, weekly, monthly; EIA data back to 1990 / 2006), the spreads and their distributions,
  an AR-GARCH time-series model of the spread, and an XGBoost forecast
- `heating_oil_forecast.ipynb`: a linear regression forecasting next week's NY Harbor ULSD spot change from refining spreads,
  other product prices, season, EIA inventories and refinery data, and geopolitical / volatility indices; walk-forward test
  against a random walk, Lasso, and GARCH forecast intervals
- `helper_functions.py`: shared functions for the notebooks (data loading, trades, regressions, plots, IBKR download); each one is described in the file
- `data/raw/eia_gulf_coast_jet_fuel_spot_daily.xls`: EIA U.S. Gulf Coast jet fuel spot price, $/gal, daily since 1990 (public data, EIA series `EER_EPJK_PF4_RGC_DPG`)
- `data/raw/eia_ny_harbor_ulsd_spot_daily.xls`: EIA New York Harbor ultra-low-sulfur diesel spot price, $/gal, daily since
  June 2006; the product HO futures deliver (EIA series `EER_EPD2DXL0_PF4_Y35NY_DPG`)
- `data/raw/eia_gulf_coast_ulsd_spot_daily.xls`: EIA U.S. Gulf Coast ultra-low-sulfur diesel spot price, $/gal, daily since
  June 2006 (EIA series `EER_EPD2DXL0_PF4_RGC_DPG`)
- `data/raw/eia_ny_harbor_heating_oil_spot_daily.xls`: EIA New York Harbor No. 2 heating oil spot price, $/gal, daily since
  1986 (EIA series `EER_EPD2F_PF4_Y35NY_DPG`)
- `data/raw/eia_brent_spot_daily.xls`, `eia_wti_cushing_spot_daily.xls`: Brent and WTI crude spot, $/bbl (EIA `RBRTE`, `RWTC`)
- `data/raw/eia_ny_harbor_gasoline_spot_daily.xls`, `eia_gulf_coast_gasoline_spot_daily.xls`: conventional regular gasoline spot,
  $/gal (EIA `EER_EPMRU_PF4_Y35NY_DPG`, `EER_EPMRU_PF4_RGC_DPG`)
- `data/raw/eia_mont_belvieu_propane_spot_daily.xls`: Mont Belvieu propane spot, $/gal (EIA `EER_EPLLPA_PF4_Y44MB_DPG`)
- `data/raw/eia_us_distillate_stocks_weekly.xls`, `eia_us_refinery_utilization_weekly.xls`,
  `eia_us_distillate_product_supplied_weekly.xls`: EIA Weekly Petroleum Status Report (`WDISTUS1`, `WPULEUS3`, `WDIUPUS2`)
- `data/raw/gpr_daily.xls`: daily Geopolitical Risk index, Caldara and Iacoviello (matteoiacoviello.com/gpr.htm)
- `data/raw/cboe_ovx_daily.csv`: CBOE Crude Oil Volatility Index (OVX) history, from Sep 2009 (cboe.com)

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
for `spot_returns_regression.ipynb`), and ib_async (only for the download).
