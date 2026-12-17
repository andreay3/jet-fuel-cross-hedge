"""
Shared helper functions for the notebooks in this repo.

Functions
  Contract calendar
    contract_month_of_contract(code)    delivery month of an HO contract, e.g. HOF5 -> Jan 2025
    first_trading_day_of_contract(code) first trading day of an HO contract (CME listing rule)
    last_trading_day_of_contract(code)  last trading day of an HO contract, e.g. HOF5
    next_contract_after_date(after)     nearest HO contract that is still trading after a date
    find_contract_column(F, code)       find a contract's column whatever the year format (HOF25 / HOF5)
  Data loading
    load_eia_spot_data(filename)        any EIA series file in data/raw/ (daily spot prices, weekly stocks)
    load_jet_fuel_spot_data()           EIA Gulf Coast jet fuel spot, daily $/gal
    load_ho_contracts_data(path)        HO prices, one column per contract
  Hedge trades
    build_trades(S, F, months, buffer_bd)   one buy-and-hold trade per month + weekly changes
  Regressions
    regression_hold_contract_over_life(trades, lags)
                                        hedge ratio for a 6-month hedge with no rebalancing
    regression_DTE_impact_on_hedgeratio(wk, bucket_days)
                                        hedge ratio by days-to-expiry bucket, from weekly changes
  Plots
    plot_scatter(trades, fit)           6-month hedge: spot change vs futures change per trade
    plot_h_vs_dte(buckets)              hedge ratio by days-to-expiry bucket
  IBKR download (needs TWS / IB Gateway)
    fetch_ibkr_contracts(...)           all HO contracts -> data/raw/ibkr_ho_contracts.csv
    fetch_ibkr_futures(symbol, ...)     all contracts of any futures symbol -> data/raw/ibkr_<symbol>_*.csv

Inputs (data/raw/)
  eia_gulf_coast_jet_fuel_spot_daily.xls   EIA Gulf Coast jet fuel spot, $/gal (EIA series EER_EPJK_PF4_RGC_DPG)
  ibkr_ho_contracts.csv       IBKR individual HO contracts, one column per contract (HOF5 ...)
                              (download with fetch_ibkr_contracts(); not in the repo)
  ibkr_<contract>_full.csv    optional longer history for a contract (e.g. ibkr_HOF5_full.csv)
  or any CSV passed to load_ho_contracts_data(), columns named like HOF5 / HOZ26
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)
from pandas.tseries.offsets import CustomBusinessDay, CustomBusinessMonthEnd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
GAL_PER_CONTRACT = 42_000
MONTH_CODES = "FGHJKMNQUVXZ"


class CMEHolidayCalendar(AbstractHolidayCalendar):
    """Approximate NYMEX holiday calendar: U.S. federal holidays, plus Good Friday, minus Columbus Day
    and Veterans Day (NYMEX trades on both). New Year's Day on a Saturday is not observed on the Friday
    before (NYMEX trades on 31 December). Checked against CME's last trade dates for HOF27-HOF31."""
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


CAL = CMEHolidayCalendar()
BDAY = CustomBusinessDay(calendar=CAL)

# reference palette (light mode)
BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------ data
def contract_month_of_contract(code: str) -> pd.Timestamp:
    """Delivery month of a NYMEX heating oil (HO) contract.

    Input:
        code: contract code "HO" + month letter (F=Jan, G=Feb, H=Mar, J=Apr, K=May, M=Jun,
              N=Jul, Q=Aug, U=Sep, V=Oct, X=Nov, Z=Dec) + year, 1 or 2 digits (1 digit = 2020s).
    Returns:
        pd.Timestamp of the first day of the delivery month.
    Example:
        contract_month_of_contract("HOF5")    -> 2025-01-01   (January 2025)
        contract_month_of_contract("HOH27")   -> 2027-03-01   (March 2027)
    """
    month = MONTH_CODES.index(code[2]) + 1
    yy = code[3:]
    year = 2020 + int(yy) if len(yy) == 1 else 2000 + int(yy)
    return pd.Timestamp(year, month, 1)


def first_trading_day_of_contract(code: str) -> pd.Timestamp:
    """First trading day of a NYMEX heating oil (HO) contract, from CME's listing pattern.

    CME lists a year of HO contracts on the first business day of December: February of year Y+4
    through January of year Y+5. So a January contract trades for about 4.1 years and a February
    contract for about 3.2 years. Checked against CME's first trade dates for HOF27-HOF31.

    Input:
        code: contract code, as in contract_month_of_contract().
    Returns:
        pd.Timestamp of the first trading day.
    Example:
        first_trading_day_of_contract("HOF5")    -> 2020-12-01   (listed with Feb 2024 - Jan 2025)
        first_trading_day_of_contract("HOG27")   -> 2023-12-01   (listed with Feb 2027 - Jan 2028)
    """
    delivery = contract_month_of_contract(code)
    listing_year = delivery.year - (5 if delivery.month == 1 else 4)
    return pd.Timestamp(listing_year, 12, 1) + 0 * BDAY          # rolls forward to a business day


def last_trading_day_of_contract(code: str) -> pd.Timestamp:
    """Last trading day of a NYMEX heating oil (HO) contract. The final settlement is on the same day.

    HO stops trading on the last business day of the month before the delivery month, using
    CMEHolidayCalendar. Checked against CME's last trade dates for HOF27-HOF31.

    Input:
        code: contract code "HO" + month letter (F=Jan, G=Feb, H=Mar, J=Apr, K=May, M=Jun,
              N=Jul, Q=Aug, U=Sep, V=Oct, X=Nov, Z=Dec) + year, 1 or 2 digits (1 digit = 2020s).
    Returns:
        pd.Timestamp of the last trading day.
    Example:
        last_trading_day_of_contract("HOF5")    -> 2024-12-31   (January 2025 contract stops at the end of December)
        last_trading_day_of_contract("HOK25")   -> 2025-04-30   (May 2025 contract)
    """
    prev_month_end = contract_month_of_contract(code) - pd.Timedelta(days=1)
    return CustomBusinessMonthEnd(calendar=CAL).rollback(prev_month_end)


def next_contract_after_date(after: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    """The nearest HO contract that is still trading after a given date.

    Input:
        after: pd.Timestamp; the contract's last trading day must be strictly later than this.
    Returns:
        (code, ltd): contract code with a 2-digit year, and its last trading day.
    Example:
        next_contract_after_date(pd.Timestamp("2025-09-10")) -> ("HOV25", 2025-09-30)
    """
    m = pd.Timestamp(after.year, after.month, 1)
    while True:
        delivery = m + pd.DateOffset(months=1)
        code = f"HO{MONTH_CODES[delivery.month - 1]}{delivery.year % 100:02d}"
        ltd = last_trading_day_of_contract(code)
        if ltd > after:
            return code, ltd
        m += pd.DateOffset(months=1)


def find_contract_column(F: pd.DataFrame, code: str) -> str | None:
    """Find a contract's column in a price table.

    Input:
        F:    price table, one column per contract (from load_ho_contracts_data()).
        code: contract code with a 2-digit year, e.g. "HOV25". A 1-digit code also works if it is a column.
    Returns:
        The matching column name, or None if the contract isn't in F.
    Example:
        find_contract_column(F, "HOV25") -> "HOV5"
        find_contract_column(F, "HOZ19") -> None
    """
    short = code[:3] + code[-1]
    if code in F.columns:
        return code
    if short in F.columns and code[3] == "2":
        return short
    return None


def load_eia_spot_data(filename: str) -> pd.Series:
    """Load one EIA series file (the .xls from EIA's data pages: daily spot prices, weekly stocks etc.) from data/raw/.

    Input:
        filename: file name in data/raw/, e.g. "eia_gulf_coast_ulsd_spot_daily.xls".
    Returns:
        pd.Series: the values in the file's units ($/gal for product spot prices, $/bbl for crude, thousand
        barrels for stocks...), indexed by date, oldest first, named after the file.
    Example:
        load_eia_spot_data("eia_gulf_coast_ulsd_spot_daily.xls").tail(2)
            2026-12-07    3.210
            2026-12-08    3.217
    """
    df = pd.read_excel(RAW / filename, sheet_name="Data 1", skiprows=2).dropna()
    s = df.set_index(pd.to_datetime(df.iloc[:, 0]))[df.columns[1]].astype(float)
    return s.sort_index().rename(Path(filename).stem)


def load_jet_fuel_spot_data() -> pd.Series:
    """Load the EIA U.S. Gulf Coast jet fuel spot price from data/raw/.

    Input:
        none (reads data/raw/eia_gulf_coast_jet_fuel_spot_daily.xls).
    Returns:
        pd.Series named "S": daily price in $/gal, indexed by date, oldest first.
    Example:
        load_jet_fuel_spot_data().tail(2)
            2026-11-30    3.236
            2026-12-01    3.338
    """
    return load_eia_spot_data("eia_gulf_coast_jet_fuel_spot_daily.xls").rename("S")


def load_ho_contracts_data(path: Path | None) -> pd.DataFrame:
    """Load HO futures daily closes, one column per contract.

    Input:
        path: a CSV in the same layout (date index, one column per contract) to use instead,
              or None to read data/raw/ibkr_ho_contracts.csv. With None, any contract that also has an
              ibkr_<contract>_full.csv (e.g. ibkr_HOF5_full.csv) gets that longer history.
    Returns:
        pd.DataFrame: index = date, columns = contract codes (HOF5, HOG5, ...), values = $/gal.
        A contract is NaN on days it has no price. Prices dated after a contract's last trading day
        are removed: IBKR sometimes returns one extra bar, dated the day after expiry, that repeats
        the expiry-day close.
    Example:
        load_ho_contracts_data(None)
                        HOF5    HOG5    HOH5   ...
            2024-06-03  2.40    2.39    2.37   ...
            2024-06-04  2.38    2.37    2.35   ...
    """
    if path:
        ctr = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        ctr = pd.read_csv(RAW / "ibkr_ho_contracts.csv", index_col=0, parse_dates=True)
        for full in RAW.glob("ibkr_*_full.csv"):                 # longer history for a contract
            s = pd.read_csv(full, index_col=0, parse_dates=True).iloc[:, 0]
            code = full.stem.split("_")[1]
            ctr = ctr.drop(columns=code, errors="ignore").join(s.rename(code), how="outer")
    ctr.index = pd.to_datetime(ctr.index).normalize()
    ctr = ctr.sort_index()
    for code in ctr.columns:                                     # no prices after the last trading day
        ctr.loc[ctr.index > last_trading_day_of_contract(code), code] = np.nan
    return ctr.dropna(how="all")


# ------------------------------------------------------------------ trades
def build_trades(S: pd.Series, F: pd.DataFrame, months: int, buffer_bd: int):
    """Build one hedge trade per calendar month: buy one HO contract, hold it, then sell it.

    Each trade buys on the month's first date with both spot and futures prices (t0) and sells
    `months` later (t1). The contract is the nearest one still trading `buffer_bd` business days
    after t1, from next_contract_after_date(). Months whose contract has no prices get no trade.
    Each trade is measured twice: over the whole holding period (buy to sell), and week by week
    (Friday to Friday) while it is open, to see how the hedge behaves as the contract nears expiry.

    Input:
        S:         jet fuel spot, from load_jet_fuel_spot_data().
        F:         HO contract prices, from load_ho_contracts_data().
        months:    holding period in months, e.g. 6.
        buffer_bd: business days the contract must keep trading after the sell date, e.g. 5.
    Returns:
        (trades, weekly), two DataFrames:
          trades: one row per trade: t0 (buy date), t1 (sell date), contract, ltd (contract's last
                  trading day), S0, S1 (jet fuel spot at t0 and t1), F0, F1 (futures price at t0
                  and t1), dS = S1 - S0, dF = F1 - F0 ($/gal).
          weekly: one row per week of each trade: t0 (identifies the trade), date (week end),
                  contract, dS, dF (changes over that week), DTE (calendar days to the contract's
                  last trading day), delivery_month (month letter).
    Trades with the current data (25 trades, 668 weekly rows):
        #   buy           contract          sell
        1   3 Jun 2024    HOF5 (Jan 2025)   3 Dec 2024
        2   1 Jul 2024    HOG5 (Feb 2025)   31 Dec 2024
        ...
        25  1 Jun 2026    HOF7 (Jan 2027)   1 Dec 2026
    """
    common = S.index.intersection(F.index)                       # dates with spot and some futures
    starts = pd.Series(common, index=common).groupby(common.to_period("M")).first()

    trades, weekly, missing = [], [], []
    for t0 in starts:
        t1_target = t0 + pd.DateOffset(months=months)
        if t1_target > common[-1]:
            break
        code, ltd_c = next_contract_after_date(t1_target + buffer_bd * BDAY)
        c = find_contract_column(F, code)
        if c is None:
            missing.append((t0.date(), code))
            continue
        ltd = {c: ltd_c}
        both = pd.concat([S, F[c].rename("F")], axis=1).dropna().loc[t0:t1_target]
        if both.empty or both.index[0] != t0:
            print(f"  skip {t0.date()}: no {c} price on t0")
            continue
        t1 = both.index[-1]                                      # last common date on/before t0+H
        if (t1_target - t1).days > 7:
            print(f"  skip {t0.date()}: {c} data ends {t1.date()}, before t0+H")
            continue
        trades.append(dict(t0=t0, t1=t1, contract=c, ltd=ltd[c],
                             S0=both.S.iloc[0], S1=both.S.iloc[-1], F0=both.F.iloc[0], F1=both.F.iloc[-1]))

        # weekly sub-sample: last common date of each Fri-ending week, plus t0 as the anchor
        wk = both.groupby(both.index.to_period("W-FRI")).tail(1)
        wk = pd.concat([both.iloc[[0]], wk]).loc[lambda d: ~d.index.duplicated()]
        for (ta, ra), (tb, rb) in zip(wk.iloc[:-1].iterrows(), wk.iloc[1:].iterrows()):
            weekly.append(dict(t0=t0, date=tb, contract=c, dS=rb.S - ra.S, dF=rb.F - ra.F,
                               DTE=(ltd[c] - tb).days, delivery_month=c[2]))

    if missing:
        print(f"  skipped {len(missing)} start months with no prices for the required contract "
              f"({missing[0][0]} {missing[0][1]} ... {missing[-1][0]} {missing[-1][1]})")
    trades = pd.DataFrame(trades)
    trades["dS"], trades["dF"] = trades.S1 - trades.S0, trades.F1 - trades.F0
    return trades, pd.DataFrame(weekly)


# ------------------------------------------------------------------ regressions
def regression_hold_contract_over_life(trades: pd.DataFrame, lags: int):
    """What is the optimal hedge ratio for a 6-month hedge assuming no rebalancing?

    To hedge Q gallons of jet fuel, buy h x Q / 42,000 HO contracts on the buy date and hold them
    unchanged until the sell date. h is chosen so the total gain or loss at the end (jet fuel and futures combined) is
    as small and steady as possible; the swings while the hedge is open don't count.
    Use it when what matters is the final cost of the fuel you buy at the end of the hedge.

    Fits dS = a + h*dF over the trades (one row per trade, buy to sell), with Newey-West (HAC)
    standard errors. h is gallons of HO futures per gallon of jet fuel exposure.

    Input:
        trades: trades from build_trades().
        lags:   HAC lags. Trades overlap by up to months-1 months, so their errors are correlated;
                use about the overlap, e.g. 6.
    Returns:
        (fit, table):
          fit:   statsmodels regression result (fit.params["dF"] is h).
          table: one-row DataFrame with h, HAC_SE, CI95_low, CI95_high, alpha, R2, N_trades, HAC_lags.
    """
    fit = sm.OLS(trades.dS, sm.add_constant(trades.dF)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return fit, pd.DataFrame([{"h": fit.params["dF"], "HAC_SE": fit.bse["dF"],
                               "CI95_low": fit.conf_int().loc["dF", 0], "CI95_high": fit.conf_int().loc["dF", 1],
                               "alpha": fit.params["const"], "R2": fit.rsquared, "N_trades": int(fit.nobs),
                               "HAC_lags": lags}])


def regression_DTE_impact_on_hedgeratio(wk: pd.DataFrame, bucket_days: int):
    """How does DTE (days to expiry) impact hedge ratio?

    Fits dS = a + h*dF separately in each DTE bucket, so each bucket gets its own h and R2 with no
    assumed shape across buckets. Buckets with fewer than 15 weeks are dropped. Standard errors are
    clustered by date, because overlapping trades share the same weeks.

    Input:
        wk:          the weekly table from build_trades().
        bucket_days: bucket width in days, e.g. 30 gives buckets 0-30, 30-60, ...
    Returns:
        buckets: DataFrame, one row per bucket: DTE_from, DTE_to, h, SE, R2, n_weeks, n_dates.
    Example:
        buckets = regression_DTE_impact_on_hedgeratio(weekly, bucket_days=30)
        buckets:  DTE_from 0,  DTE_to 30, h 1.125, SE 0.197, R2 0.792, n_weeks 19
                  DTE_from 30, DTE_to 60, h 1.070, SE 0.078, R2 0.814, n_weeks 107
                  ...
    """
    wk = wk.copy()
    edges = np.arange(0, wk.DTE.max() + bucket_days, bucket_days)
    wk["bucket"] = pd.cut(wk.DTE, edges, right=False)
    rows = []
    for b, g in wk.groupby("bucket", observed=True):
        if len(g) < 15:
            continue
        f = smf.ols("dS ~ dF", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.date)[0]})
        rows.append(dict(DTE_from=int(b.left), DTE_to=int(b.right), h=f.params["dF"], SE=f.bse["dF"],
                         R2=f.rsquared, n_weeks=len(g), n_dates=g.date.nunique()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ plots
def _style(ax):
    """Apply the shared chart style to a matplotlib axis (used by the plot functions).

    Input:
        ax: a matplotlib Axes.
    Returns:
        nothing; changes ax in place: no top/right border, light grid, grey axes and ticks.
    Example:
        fig, ax = plt.subplots(); ax.plot(x, y); _style(ax)
    """
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT2, length=0)


def plot_scatter(trades, fit):
    """Show the 6-month hedge chart in the notebook: spot change vs futures change per trade.

    Draws one dot per trade and the fitted line, and labels the 3 trades the fit misses most. Saves nothing to disk.

    Input:
        trades: trades from build_trades().
        fit:    the fit returned by regression_hold_contract_over_life().
    Returns:
        nothing; displays the chart.
    Example:
        fit_6m, table_6m = regression_hold_contract_over_life(trades, lags=6)
        plot_scatter(trades, fit_6m)
    """
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(trades.dF, trades.dS, s=42, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
    x = np.linspace(trades.dF.min(), trades.dF.max(), 50)
    ax.plot(x, fit.params["const"] + fit.params["dF"] * x, color=TEXT, lw=1.5, zorder=2)
    for v, set_lim in ((trades.dF, ax.set_xlim), (trades.dS, ax.set_ylim)):     # fit each axis to the data
        lo, hi = min(v.min(), 0), max(v.max(), 0)
        pad = 0.08 * (hi - lo)
        set_lim(lo - pad, hi + pad)
    ax.axhline(0, color=TEXT2, lw=0.6); ax.axvline(0, color=TEXT2, lw=0.6)
    ax.text(0.03, 0.97, f"fit: h = {fit.params['dF']:.3f}  (HAC SE {fit.bse['dF']:.3f})\n"
            f"R² = {fit.rsquared:.3f},  N = {int(fit.nobs)} trades",
            transform=ax.transAxes, va="top", fontsize=9, color=TEXT)
    resid = (trades.dS - fit.fittedvalues).abs()
    for _, r in trades.loc[resid.nlargest(3).index].iterrows():          # label the 3 biggest misses
        if True:
            ax.annotate(r.t0.strftime("%b %y"), (r.dF, r.dS), xytext=(5, 3), textcoords="offset points",
                        fontsize=8, color=TEXT2)
    ax.set_xlabel("Δ HO futures, same contract, t0 -> t0+6m  ($/gal)", color=TEXT2)
    ax.set_ylabel("Δ jet fuel spot, t0 -> t0+6m  ($/gal)", color=TEXT2)
    ax.set_title("6-month buy-and-hold hedge: change per trade", loc="left", color=TEXT, fontsize=12)
    _style(ax)
    plt.show()


def plot_h_vs_dte(buckets):
    """Show the days-to-expiry chart in the notebook: hedge ratio for each DTE bucket.

    Draws each bucket's h with its 95% CI and a dashed h = 1 line.
    Days to expiry run right to left, so time moves toward expiry. Saves nothing to disk.

    Input:
        buckets: the bucket table returned by regression_DTE_impact_on_hedgeratio().
    Returns:
        nothing; displays the chart.
    Example:
        buckets = regression_DTE_impact_on_hedgeratio(weekly, bucket_days=30)
        plot_h_vs_dte(buckets)
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    mid = (buckets.DTE_from + buckets.DTE_to) / 2
    ax.errorbar(mid, buckets.h, yerr=1.96 * buckets.SE, fmt="o", ms=7, color=BLUE, ecolor=BLUE,
                elinewidth=1.5, capsize=0, mec="white", mew=1.2, zorder=3, label="h by DTE bucket (±95% CI)")
    ax.axhline(1, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel("days to the contract's last trading day", color=TEXT2)
    ax.set_ylabel("hedge ratio (weekly $ changes)", color=TEXT2)
    ax.set_title("Hedge ratio by days to expiry (weekly changes)", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=TEXT)
    ax.invert_xaxis()                                            # time runs left -> right toward expiry
    _style(ax)
    plt.show()


# ------------------------------------------------------------------ data download (IBKR)
def fetch_ibkr_contracts(host: str = "127.0.0.1", port: int = 4002, client_id: int = 21,
                         first: str = "2025-01", months_ahead: int = 3) -> None:
    """Download daily closes for every HO contract IBKR still has. HO only.

    Needs TWS or IB Gateway running with API access and NYMEX market data permissions.
    IBKR only keeps contracts that expired within about the last 2 years, so the earliest
    contracts available move forward over time.

    Input:
        host, port, client_id: IBKR API connection (port 4002 = IB Gateway paper, 7497 = TWS paper).
        first:        earliest contract month to request, "YYYY-MM".
        months_ahead: how many months past today to request.
    Returns:
        nothing; writes two files to data/raw/:
          ibkr_ho_contracts.csv:     one column per contract, 1 year of daily closes each.
          ibkr_<oldest>_full.csv:    up to 5 years of closes for the oldest contract found.
    Example:
        fetch_ibkr_contracts(port=4002)
            -> data/raw/ibkr_ho_contracts.csv and data/raw/ibkr_HOF5_full.csv
    """
    from ib_async import IB, Future, util

    ib = IB()
    ib.connect(host, port, clientId=client_id, timeout=15)
    try:
        def bars(contract, duration):
            ltd = pd.Timestamp(contract.lastTradeDateOrContractMonth)
            end = "" if ltd > pd.Timestamp.now() else contract.lastTradeDateOrContractMonth + " 23:59:59 US/Eastern"
            b = ib.reqHistoricalData(contract, endDateTime=end, durationStr=duration, barSizeSetting="1 day",
                                     whatToShow="TRADES", useRTH=False, formatDate=1)
            s = util.df(b).set_index("date")["close"] if b else pd.Series(dtype=float)
            s.index = pd.to_datetime(s.index)
            return s

        out, oldest = {}, None
        last = pd.Timestamp.now().to_period("M") + months_ahead
        for p in pd.period_range(first, last, freq="M"):
            q = [c for c in ib.qualifyContracts(Future("HO", p.strftime("%Y%m"), "NYMEX", includeExpired=True)) if c]
            if not q:
                continue
            s = bars(q[0], "1 Y")
            if not s.empty:
                out[q[0].localSymbol] = s
                oldest = oldest or q[0]
            print(q[0].localSymbol, len(s))
        RAW.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out).sort_index().to_csv(RAW / "ibkr_ho_contracts.csv")
        if oldest is not None:                                   # oldest contract's full history
            bars(oldest, "5 Y").rename(oldest.localSymbol).to_csv(RAW / f"ibkr_{oldest.localSymbol}_full.csv")
    finally:
        ib.disconnect()


def fetch_ibkr_futures(symbol: str, exchange: str = "CBOT", host: str = "127.0.0.1", port: int = 4002,
                       client_id: int = 22, duration: str = "2 Y", tz: str | None = None) -> None:
    """Download daily closes for every contract of any futures symbol that IBKR still lists.

    Expired contracts are included. Needs TWS or IB Gateway running with API access and market
    data permissions for the exchange.

    Input:
        symbol:   IBKR futures symbol, e.g. "MZW" (micro wheat) or "MRB" (micro RBOB).
        exchange: "CBOT" for grains, "NYMEX" for energy.
        host, port, client_id: IBKR API connection.
        duration: how much history to request per contract, IBKR format, e.g. "2 Y".
        tz:       time zone of the end date sent for expired contracts. Default: US/Central for CBOT,
                  US/Eastern otherwise. Some Gateway versions reject US/Central (error 10314):
                  pass tz="US/Eastern".
    Returns:
        nothing; writes two files to data/raw/:
          ibkr_<symbol>_contracts.csv: one column per contract, prices as IBKR quotes them.
          ibkr_<symbol>_ltd.csv:       one row per contract: contract, ltd (last trading day),
                                       multiplier, bars (number of days downloaded).
    Example:
        fetch_ibkr_futures("MRB", exchange="NYMEX")
            -> data/raw/ibkr_MRB_contracts.csv and data/raw/ibkr_MRB_ltd.csv
    """
    tz = tz or ("US/Central" if exchange == "CBOT" else "US/Eastern")
    from ib_async import IB, Future, util

    ib = IB()
    ib.connect(host, port, clientId=client_id, timeout=15)
    try:
        details = ib.reqContractDetails(Future(symbol, exchange=exchange, includeExpired=True))
        details = sorted(details, key=lambda d: d.contract.lastTradeDateOrContractMonth)
        prices, meta = {}, []
        for d in details:
            c = d.contract
            ltd = pd.Timestamp(c.lastTradeDateOrContractMonth)
            end = "" if ltd > pd.Timestamp.now() else c.lastTradeDateOrContractMonth + f" 23:59:59 {tz}"
            bars = ib.reqHistoricalData(c, endDateTime=end, durationStr=duration, barSizeSetting="1 day",
                                        whatToShow="TRADES", useRTH=False, formatDate=1)
            if bars:
                s = util.df(bars).set_index("date")["close"]
                s.index = pd.to_datetime(s.index)
                prices[c.localSymbol] = s
            meta.append({"contract": c.localSymbol, "ltd": ltd.date(), "multiplier": c.multiplier,
                         "bars": len(bars or [])})
            print(c.localSymbol, ltd.date(), len(bars or []))
        RAW.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(prices).sort_index().to_csv(RAW / f"ibkr_{symbol}_contracts.csv")
        pd.DataFrame(meta).to_csv(RAW / f"ibkr_{symbol}_ltd.csv", index=False)
    finally:
        ib.disconnect()
