"""Jet fuel cross-hedge ratio with NYMEX HO futures: 6-month buy-and-hold hedge episodes.

Each episode starts on the first trading day of a month (t0), buys the nearest HO contract whose
last trading day (LTD) is after t1 = t0 + H plus a buffer, and holds that one contract to t1.
No rolling, so no roll jumps.

  Regression A (primary):  dS_i = a + h dF_i + e_i         episode-level $ changes, HAC SEs
  Regression B (secondary): dS_it = a + h dF_it + g dF_it*DTE_it + e_it
                            weekly changes inside episodes, SEs clustered by calendar week;
                            plus h estimated separately in DTE buckets.

Shared helper functions for the notebooks in this repo. cross_hedge.ipynb uses all of them;
spread_backtest.ipynb uses the loaders and last_trading_day(); the spread backtests in
archive/energy_spreads/ and archive/ag_spreads/ use RAW and fetch_ibkr_futures().

Functions
  Contract calendar
    last_trading_day(code)            last trading day of an HO contract, e.g. HOF5
    required_contract(after)          nearest HO contract that is still trading after a date
    find_column(F, code)              find a contract's column whatever the year format (HOF25 / HOF5)
  Data loading
    load_jet()                        EIA Gulf Coast jet fuel spot, daily $/gal
    load_contracts(path)              HO prices, one column per contract
  Hedge episodes
    build_episodes(S, F, months, buffer_bd)   one buy-and-hold episode per month + weekly panel
  Regressions
    regression_a(ep, lags)            hedge ratio from episode changes, HAC standard errors
    regression_b(wk, bucket_days)     hedge ratio vs days to expiry, from weekly changes
  Plots (shown in the notebook)
    plot_scatter(ep, fit)             regression A scatter
    plot_h_vs_dte(fit_b, buckets)     regression B: hedge ratio by days to expiry
  IBKR download (needs TWS / IB Gateway)
    fetch_ibkr_contracts(...)         all HO contracts -> data/raw/ibkr_ho_contracts.csv
    fetch_ibkr_futures(symbol, ...)   all contracts of any futures symbol -> data/raw/ibkr_<symbol>_*.csv

Inputs (data/raw/)
  eia_gulf_coast_jet_fuel_spot_daily.xls   EIA Gulf Coast jet fuel spot, $/gal (EIA series EER_EPJK_PF4_RGC_DPG)
  ibkr_ho_contracts.csv       IBKR individual HO contracts, one column per contract (HOF5 ...)
                              (download with fetch_ibkr_contracts(); not in the repo)
  ibkr_<contract>_full.csv    optional longer history for a contract (e.g. ibkr_HOF5_full.csv)
  or any CSV passed to load_contracts(), columns named like HOF5 / HOZ26
Results are shown in the notebook only; nothing is written to disk.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay, CustomBusinessMonthEnd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
GAL_PER_CONTRACT = 42_000
MONTH_CODES = "FGHJKMNQUVXZ"
CAL = USFederalHolidayCalendar()
BDAY = CustomBusinessDay(calendar=CAL)

# reference palette (light mode)
BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------ data
def last_trading_day(code: str) -> pd.Timestamp:
    """Last trading day (LTD) of a NYMEX heating oil (HO) contract. HO only.

    HO stops trading on the last business day of the month before the delivery month.
    U.S. federal holidays stand in for the exchange holiday calendar.

    Input:
        code: contract code "HO" + month letter (F=Jan, G=Feb, H=Mar, J=Apr, K=May, M=Jun,
              N=Jul, Q=Aug, U=Sep, V=Oct, X=Nov, Z=Dec) + year, 1 or 2 digits (1 digit = 2020s).
    Returns:
        pd.Timestamp of the last trading day.
    Example:
        last_trading_day("HOF5")    -> 2024-12-31   (January 2025 contract stops at the end of December)
        last_trading_day("HOK25")   -> 2025-04-30   (May 2025 contract)
    """
    month = MONTH_CODES.index(code[2]) + 1
    yy = code[3:]
    year = 2020 + int(yy) if len(yy) == 1 else 2000 + int(yy)
    prev_month_end = pd.Timestamp(year, month, 1) - pd.Timedelta(days=1)
    return CustomBusinessMonthEnd(calendar=CAL).rollback(prev_month_end)


def required_contract(after: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    """The nearest HO contract that is still trading after a given date. HO only.

    Chosen from the exchange calendar, not from the data, so a contract with missing prices is
    reported as missing rather than swapped for another one.

    Input:
        after: pd.Timestamp; the contract's last trading day must be strictly later than this.
    Returns:
        (code, ltd): contract code with a 2-digit year, and its last trading day.
    Example:
        required_contract(pd.Timestamp("2025-09-10")) -> ("HOV25", 2025-09-30)
        required_contract(pd.Timestamp("2025-06-30")) -> ("HOQ25", 2025-07-31)
            July (HON25) is skipped: its last trading day is 30 June itself, not after it.
    """
    m = pd.Timestamp(after.year, after.month, 1)
    while True:
        delivery = m + pd.DateOffset(months=1)
        code = f"HO{MONTH_CODES[delivery.month - 1]}{delivery.year % 100:02d}"
        ltd = last_trading_day(code)
        if ltd > after:
            return code, ltd
        m += pd.DateOffset(months=1)


def find_column(F: pd.DataFrame, code: str) -> str | None:
    """Find a contract's column in a price table, whichever way its year is written. HO only.

    required_contract() writes 2-digit years (HOV25); IBKR names columns with 1 digit (HOV5).

    Input:
        F:    price table, one column per contract (from load_contracts()).
        code: contract code with a 2-digit year, e.g. "HOV25". A 1-digit code also works if it is a column.
    Returns:
        The matching column name, or None if the contract isn't in F.
    Example:
        find_column(F, "HOV25") -> "HOV5"    (F has IBKR-style columns)
        find_column(F, "HOZ19") -> None      (2019 contract not in the data)
    """
    short = code[:3] + code[-1]
    if code in F.columns:
        return code
    if short in F.columns and code[3] == "2":
        return short
    return None


def load_jet() -> pd.Series:
    """Load the EIA U.S. Gulf Coast jet fuel spot price from data/raw/.

    Input:
        none (reads data/raw/eia_gulf_coast_jet_fuel_spot_daily.xls).
    Returns:
        pd.Series named "S": daily price in $/gal, indexed by date, oldest first.
    Example:
        load_jet().tail(2)
            2026-11-30    3.236
            2026-12-01    3.338
    """
    df = pd.read_excel(RAW / "eia_gulf_coast_jet_fuel_spot_daily.xls", sheet_name="Data 1", skiprows=2).dropna()
    s = df.set_index(pd.to_datetime(df.iloc[:, 0]))[df.columns[1]].astype(float)
    return s.sort_index().rename("S")


def load_contracts(path: Path | None) -> pd.DataFrame:
    """Load HO futures daily closes, one column per contract.

    Input:
        path: a CSV in the same layout (date index, one column per contract) to use instead,
              or None to read data/raw/ibkr_ho_contracts.csv. With None, any contract that also has an
              ibkr_<contract>_full.csv (e.g. ibkr_HOF5_full.csv) gets that longer history.
    Returns:
        pd.DataFrame: index = date, columns = contract codes (HOF5, HOG5, ...), values = $/gal.
        A contract is NaN on days it has no price.
    Example (prices made up):
        load_contracts(None)
                        HOF5    HOG5    HOH5   ...
            2024-06-03  2.40    2.39    2.37   ...
            2024-06-04  2.38    2.37    2.35   ...
    """
    if path:
        return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    ctr = pd.read_csv(RAW / "ibkr_ho_contracts.csv", index_col=0, parse_dates=True)
    for full in RAW.glob("ibkr_*_full.csv"):                     # longer history for a contract
        s = pd.read_csv(full, index_col=0, parse_dates=True).iloc[:, 0]
        code = full.stem.split("_")[1]
        ctr = ctr.drop(columns=code, errors="ignore").join(s.rename(code), how="outer")
    ctr.index = pd.to_datetime(ctr.index).normalize()
    return ctr.sort_index()


# ------------------------------------------------------------------ episodes
def build_episodes(S: pd.Series, F: pd.DataFrame, months: int, buffer_bd: int):
    """Build one buy-and-hold hedge episode per calendar month.

    Each episode starts on the month's first date with both spot and futures prices (t0), holds the
    HO contract given by required_contract() until t0 + `months` (t1), and never rolls.
    Episodes whose contract has no prices are skipped, with a printed note.

    Input:
        S:         jet fuel spot, from load_jet().
        F:         HO contract prices, from load_contracts().
        months:    hedge horizon in months, e.g. 6.
        buffer_bd: business days the contract must keep trading after t1, e.g. 5.
    Returns:
        (ep, weekly), two DataFrames:
          ep:     one row per episode: t0, t1, contract, ltd, S0, S1, F0, F1 (prices at t0 and t1),
                  dS = S1 - S0, dF = F1 - F0 ($/gal).
          weekly: one row per Friday-to-Friday week inside each episode: t0, date, contract, dS, dF,
                  DTE (calendar days to the contract's LTD), delivery_month (month letter).
    Example (futures prices made up):
        ep, weekly = build_episodes(S, F, months=6, buffer_bd=5)
        ep.iloc[0]:     t0 2024-06-03, t1 2024-12-03, contract HOF5, ltd 2024-12-31,
                        S0 2.210, S1 2.075, F0 2.40, F1 2.25, dS -0.135, dF -0.15
        weekly.iloc[0]: t0 2024-06-03, date 2024-06-07, contract HOF5, dS 0.083, dF 0.03,
                        DTE 207, delivery_month "F"
        With the current data: 25 episodes and 668 weekly rows.
    """
    common = S.index.intersection(F.index)                       # dates with spot and some futures
    starts = pd.Series(common, index=common).groupby(common.to_period("M")).first()

    episodes, weekly, missing = [], [], []
    for t0 in starts:
        t1_target = t0 + pd.DateOffset(months=months)
        if t1_target > common[-1]:
            break
        code, ltd_c = required_contract(t1_target + buffer_bd * BDAY)
        c = find_column(F, code)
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
        episodes.append(dict(t0=t0, t1=t1, contract=c, ltd=ltd[c],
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
    ep = pd.DataFrame(episodes)
    ep["dS"], ep["dF"] = ep.S1 - ep.S0, ep.F1 - ep.F0
    return ep, pd.DataFrame(weekly)


# ------------------------------------------------------------------ regressions
def regression_a(ep: pd.DataFrame, lags: int):
    """Regression A: dS = a + h*dF over the episodes, with Newey-West (HAC) standard errors.

    h is the hedge ratio: gallons of HO futures per gallon of jet fuel exposure.

    Input:
        ep:   episodes from build_episodes().
        lags: HAC lags. Episodes overlap by up to months-1 months, so their errors are correlated;
              use about the overlap, e.g. 6.
    Returns:
        (fit, table):
          fit:   statsmodels regression result (fit.params["dF"] is h).
          table: one-row DataFrame with h, HAC_SE, CI95_low, CI95_high, alpha, R2, N_episodes, HAC_lags.
    Example:
        fit, table = regression_a(ep, lags=6)
        table:  h 0.783, HAC_SE 0.115, CI95 0.557 to 1.009, alpha -0.081, R2 0.815, N_episodes 25
    """
    fit = sm.OLS(ep.dS, sm.add_constant(ep.dF)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return fit, pd.DataFrame([{"h": fit.params["dF"], "HAC_SE": fit.bse["dF"],
                               "CI95_low": fit.conf_int().loc["dF", 0], "CI95_high": fit.conf_int().loc["dF", 1],
                               "alpha": fit.params["const"], "R2": fit.rsquared, "N_episodes": int(fit.nobs),
                               "HAC_lags": lags}])


def regression_b(wk: pd.DataFrame, bucket_days: int):
    """Regression B: how the hedge ratio changes with days to expiry, from weekly changes.

    Fits dS = a + h*dF + g*dF*DTE pooled over all weeks, then dS = a + h*dF separately in DTE buckets.
    Buckets with fewer than 15 weeks are dropped. Standard errors are clustered by date, because
    overlapping episodes share the same weeks.

    Input:
        wk:          the weekly table from build_episodes().
        bucket_days: bucket width in days, e.g. 30 gives buckets 0-30, 30-60, ...
    Returns:
        (fit, buckets):
          fit:     pooled statsmodels result; fit.params has Intercept, dF (h at expiry) and
                   dF_DTE (g, change in h per extra day to expiry).
          buckets: one row per bucket: DTE_from, DTE_to, h, SE, R2, n_weeks, n_dates.
    Example:
        fit, buckets = regression_b(weekly, bucket_days=30)
        fit.params:  dF 0.949, dF_DTE 0.0033   (h rises about 0.1 per 30 days further from expiry)
        buckets:     DTE_from 0,  DTE_to 30, h 1.125, SE 0.197, R2 0.792, n_weeks 19
                     DTE_from 30, DTE_to 60, h 1.070, SE 0.078, R2 0.814, n_weeks 107
    """
    wk = wk.assign(dF_DTE=wk.dF * wk.DTE)
    groups = pd.factorize(wk.date)[0]
    fit = smf.ols("dS ~ dF + dF_DTE", wk).fit(cov_type="cluster", cov_kwds={"groups": groups})

    edges = np.arange(0, wk.DTE.max() + bucket_days, bucket_days)
    wk["bucket"] = pd.cut(wk.DTE, edges, right=False)
    rows = []
    for b, g in wk.groupby("bucket", observed=True):
        if len(g) < 15:
            continue
        f = smf.ols("dS ~ dF", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.date)[0]})
        rows.append(dict(DTE_from=int(b.left), DTE_to=int(b.right), h=f.params["dF"], SE=f.bse["dF"],
                         R2=f.rsquared, n_weeks=len(g), n_dates=g.date.nunique()))
    return fit, pd.DataFrame(rows)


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


def plot_scatter(ep, fit):
    """Show the regression A chart in the notebook: spot change vs futures change per episode.

    Draws one dot per episode, the fitted line, a dashed h = 1 line for reference, and labels
    the 3 episodes the fit misses most. Saves nothing to disk.

    Input:
        ep:  episodes from build_episodes().
        fit: the fit returned by regression_a().
    Returns:
        nothing; displays the chart.
    Example:
        fit_a, table_a = regression_a(ep, lags=6)
        plot_scatter(ep, fit_a)
    """
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(ep.dF, ep.dS, s=42, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
    x = np.linspace(ep.dF.min(), ep.dF.max(), 50)
    ax.plot(x, fit.params["const"] + fit.params["dF"] * x, color=TEXT, lw=1.5, zorder=2)
    lim = max(ep.dF.abs().max(), ep.dS.abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=TEXT2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.axhline(0, color=TEXT2, lw=0.6); ax.axvline(0, color=TEXT2, lw=0.6)
    ax.text(0.03, 0.97, f"fit: h = {fit.params['dF']:.3f}  (HAC SE {fit.bse['dF']:.3f})\n"
            f"R² = {fit.rsquared:.3f},  N = {int(fit.nobs)} episodes\ndashed: h = 1",
            transform=ax.transAxes, va="top", fontsize=9, color=TEXT)
    resid = (ep.dS - fit.fittedvalues).abs()
    for _, r in ep.loc[resid.nlargest(3).index].iterrows():          # label the 3 biggest misses
        if True:
            ax.annotate(r.t0.strftime("%b %y"), (r.dF, r.dS), xytext=(5, 3), textcoords="offset points",
                        fontsize=8, color=TEXT2)
    ax.set_xlabel("Δ HO futures, same contract, t0 -> t0+6m  ($/gal)", color=TEXT2)
    ax.set_ylabel("Δ jet fuel spot, t0 -> t0+6m  ($/gal)", color=TEXT2)
    ax.set_title("Regression A: 6-month buy-and-hold hedge episodes", loc="left", color=TEXT, fontsize=12)
    _style(ax)
    plt.show()


def plot_h_vs_dte(fit_b, buckets):
    """Show the regression B chart in the notebook: hedge ratio against days to expiry.

    Draws each bucket's h with its 95% CI, the pooled h + g*DTE line, and a dashed h = 1 line.
    Days to expiry run right to left, so time moves toward expiry. Saves nothing to disk.

    Input:
        fit_b:   the pooled fit returned by regression_b().
        buckets: the bucket table returned by regression_b().
    Returns:
        nothing; displays the chart.
    Example:
        fit_b, buckets = regression_b(weekly, bucket_days=30)
        plot_h_vs_dte(fit_b, buckets)
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    mid = (buckets.DTE_from + buckets.DTE_to) / 2
    ax.errorbar(mid, buckets.h, yerr=1.96 * buckets.SE, fmt="o", ms=7, color=BLUE, ecolor=BLUE,
                elinewidth=1.5, capsize=0, mec="white", mew=1.2, zorder=3, label="h by DTE bucket (±95% CI)")
    x = np.linspace(0, buckets.DTE_to.max(), 100)
    ax.plot(x, fit_b.params["dF"] + fit_b.params["dF_DTE"] * x, color=ORANGE, lw=2, zorder=2,
            label=f"pooled: h + g·DTE  (g = {fit_b.params['dF_DTE']*30:+.3f} per 30 days)")
    ax.axhline(1, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.set_xlabel("days to the contract's last trading day", color=TEXT2)
    ax.set_ylabel("hedge ratio (weekly $ changes)", color=TEXT2)
    ax.set_title("Regression B: hedge ratio vs contract maturity", loc="left", color=TEXT, fontsize=12)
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
