"""Paper-trade the MRB/MHO gasoline-diesel z-score spread strategy on an IBKR PAPER account.

Run once per trading day, after the NYMEX daily close (17:00 ET); 17:15 ET or later is safest:

    python archive/energy_spreads/paper_trade.py              # dry run: shows the decision and orders, sends nothing
    python archive/energy_spreads/paper_trade.py --transmit   # sends the orders to the paper account

Rules (same as gasoline_diesel_spread_backtest.ipynb with its default settings):
  spread = (MRB front - MHO front) x 100, cents/gal;  z = (spread - mean) / std over the previous WINDOW days
  flat:  z > ENTRY_Z -> short the spread (sell MRB, buy MHO);  z < -ENTRY_Z -> long (buy MRB, sell MHO)
         no entries on a roll day; after a stop, no re-entry in that direction until z crosses EXIT_Z
  open:  exit when z crosses EXIT_Z (target), open loss >= STOP_USD x SPREADS (stop), or MAX_DAYS days held (time)
  rolls: the held contracts are rolled to the next month when ROLL_DAYS or fewer trading days are left
Decisions use day t's close; the orders fill in the next session, as in the backtest (trade at t+1).

Bookkeeping: paper_state.json (position, entry date, contract month held, re-entry block) and paper_log.csv
(one row per run). The open P&L for the stop is computed from the front-month spread the same way as the
backtest (roll days measured within the new contract), not from IBKR's account P&L.

Safety: refuses to run unless every account on the connection is a paper account (IDs start with "DU"),
and refuses to trade if IBKR's MRB/MHO positions don't match paper_state.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

# ---- strategy settings: keep in sync with the notebook's settings cell -------------------
WINDOW, ENTRY_Z, EXIT_Z = 60, 2.0, 0.0
STOP_USD, STOP_Z, WAIT_RESET = 1260, None, True
MAX_DAYS, SPREADS, ROLL_DAYS = 60, 1, 3
NO_ENTRY_ON_ROLL = True
GALLONS = 4200
LEGS = {"gasoline": "MRB", "diesel": "MHO"}
EXCHANGE = "NYMEX"

HERE = Path(__file__).resolve().parent
STATE_FILE, LOG_FILE = HERE / "paper_state.json", HERE / "paper_log.csv"
ET = ZoneInfo("US/Eastern")
BDAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())   # approximation of the CME holiday calendar
EMPTY_STATE = {"position": 0, "entry_date": None, "held_month": None, "blocked": 0, "last_date": None}


# ------------------------------------------------------------------ IBKR
def connect(host, port, client_id):
    from ib_async import IB
    ib = IB()
    ib.connect(host, port, clientId=client_id, timeout=15)
    accounts = ib.managedAccounts()
    if not accounts or not all(a.startswith("DU") for a in accounts):
        ib.disconnect()
        sys.exit(f"refusing to run: {accounts} is not a paper account (paper IDs start with 'DU')")
    return ib, accounts[0]


def contract_details(ib, symbol):
    """All contracts of `symbol` from ~9 months ago to ~4 months ahead, keyed by month suffix ('F7')."""
    from ib_async import Future
    today = pd.Timestamp.now(ET).tz_localize(None).normalize()
    out = {}
    for d in ib.reqContractDetails(Future(symbol, exchange=EXCHANGE, includeExpired=True)):
        c = d.contract
        ltd = pd.Timestamp(c.lastTradeDateOrContractMonth)
        if today - pd.Timedelta(days=270) <= ltd <= today + pd.Timedelta(days=130):
            out[c.localSymbol[len(symbol):]] = (c, ltd)
    return dict(sorted(out.items(), key=lambda kv: kv[1][1]))


def daily_closes(ib, contract, ltd):
    from ib_async import util
    end = "" if ltd > pd.Timestamp.now() else contract.lastTradeDateOrContractMonth + " 23:59:59 US/Eastern"
    bars = ib.reqHistoricalData(contract, endDateTime=end, durationStr="1 Y", barSizeSetting="1 day",
                                whatToShow="TRADES", useRTH=False, formatDate=1)
    if not bars:
        return pd.Series(dtype=float)
    s = util.df(bars).set_index("date")["close"]
    s.index = pd.to_datetime(s.index)
    return s


# ------------------------------------------------------------------ spread series (as in the notebook)
def build_spread(prices, ltd):
    """prices: {leg: DataFrame (columns = month suffix)}; ltd: Series month -> LTD. Returns px with spread, z, dspread."""
    days = prices["gasoline"].index.intersection(prices["diesel"].index)
    days = days[(days >= ltd.iloc[0].replace(day=1)) & (days <= ltd.max())]
    front = pd.Series(ltd.index[ltd.searchsorted(days)], days, name="month")

    def price(leg, d, m):
        return prices[leg].at[d, m] if m in prices[leg] and d in prices[leg].index else np.nan

    px = pd.DataFrame({"month": front,
                       "gasoline": [price("gasoline", d, m) for d, m in front.items()],
                       "diesel": [price("diesel", d, m) for d, m in front.items()]}).dropna()
    px["roll_day"] = px.month != px.month.shift(1)
    px.iloc[0, px.columns.get_loc("roll_day")] = False
    prev = px.index.to_series().shift(1)
    same = {leg: np.array([price(leg, p, m) if pd.notna(p) else np.nan for p, m in zip(prev, px.month)])
            for leg in LEGS}
    px["spread"] = (px.gasoline - px.diesel) * 100
    raw = px.spread.diff()
    in_contract = ((px.gasoline - same["gasoline"]) - (px.diesel - same["diesel"])) * 100
    px["dspread"] = raw.where(~px.roll_day, in_contract).fillna(0)
    px["z"] = (px.spread - px.spread.rolling(WINDOW).mean().shift(1)) / px.spread.rolling(WINDOW).std().shift(1)
    return px


def trading_days_left(after: pd.Timestamp, ltd: pd.Timestamp) -> int:
    """Trading days from the session after `after` up to and including the LTD."""
    return len(pd.date_range(after + BDAY, ltd, freq=BDAY))


# ------------------------------------------------------------------ decision (same rules as the backtest)
def decide(px, state, ltd):
    t = px.index[-1]
    row = px.iloc[-1]
    z = row.z
    pos, blocked = state["position"], state["blocked"]
    # the month to trade: the front, unless the front is already inside the roll window
    front = row.month
    months = list(ltd.index)
    trade_month = front
    if trading_days_left(t, ltd[front]) <= ROLL_DAYS and months.index(front) + 1 < len(months):
        trade_month = months[months.index(front) + 1]

    info = {"date": t.date().isoformat(), "front": front, "spread": round(row.spread, 2),
            "z": None if np.isnan(z) else round(z, 3), "position": pos}
    if np.isnan(z):
        return "none", info | {"reason": f"not enough history for a {WINDOW}-day z-score"}, state, trade_month

    if pos == 0:
        if (blocked > 0 and z >= EXIT_Z) or (blocked < 0 and z <= EXIT_Z):
            blocked = 0
        new = dict(state, blocked=blocked)
        if NO_ENTRY_ON_ROLL and row.roll_day:
            return "none", info | {"reason": "roll day: no entries"}, new, trade_month
        if z > ENTRY_Z and blocked >= 0:
            return "enter_short", info | {"reason": f"z {z:.2f} > {ENTRY_Z}"}, new, trade_month
        if z < -ENTRY_Z and blocked <= 0:
            return "enter_long", info | {"reason": f"z {z:.2f} < -{ENTRY_Z}"}, new, trade_month
        return "none", info | {"reason": "no signal" + (f" (blocked {'long' if blocked > 0 else 'short'} after stop)" if blocked else "")}, new, trade_month

    entry = pd.Timestamp(state["entry_date"])
    held = px.index[px.index >= entry]
    if len(held) == 0:                                            # entry session not closed yet
        return "none", info | {"reason": "entry not filled/closed yet"}, state, trade_month
    open_pnl = pos * px.dspread.loc[held[0]:].iloc[1:].sum() * GALLONS / 100
    days_held = len(held)
    info |= {"open_pnl_usd": round(open_pnl, 2), "days_held": days_held}
    reason = ("stop" if (STOP_USD is not None and open_pnl <= -STOP_USD * SPREADS)
              or (STOP_Z is not None and abs(z) > STOP_Z) else
              "target" if (pos < 0 and z <= EXIT_Z) or (pos > 0 and z >= EXIT_Z) else
              "time" if days_held >= MAX_DAYS else None)
    if reason:
        return "exit", info | {"reason": reason}, state, trade_month
    if state["held_month"] != trade_month:
        return "roll", info | {"reason": f"{state['held_month']} -> {trade_month}"}, state, trade_month
    return "hold", info | {"reason": "no exit condition"}, state, trade_month


def orders_for(action, state, trade_month):
    """List of (symbol+month, BUY/SELL, qty)."""
    mrb, mho = LEGS["gasoline"], LEGS["diesel"]
    pos, held = state["position"], state["held_month"]

    def legs(position, month, closing=False):
        sign = -np.sign(position) if closing else np.sign(position)
        q = abs(int(position))
        return [(mrb + month, "BUY" if sign > 0 else "SELL", q), (mho + month, "SELL" if sign > 0 else "BUY", q)]

    if action == "enter_long":
        return legs(SPREADS, trade_month)
    if action == "enter_short":
        return legs(-SPREADS, trade_month)
    if action == "exit":
        return legs(pos, held, closing=True)
    if action == "roll":
        return legs(pos, held, closing=True) + legs(pos, trade_month)
    return []


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transmit", action="store_true", help="send orders to the paper account (default: dry run)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4002)
    ap.add_argument("--client-id", type=int, default=51)
    ap.add_argument("--allow-intraday", action="store_true", help="use today's bar even before 17:05 ET (testing)")
    args = ap.parse_args()

    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else dict(EMPTY_STATE)
    ib, account = connect(args.host, args.port, args.client_id)
    try:
        details = {leg: contract_details(ib, sym) for leg, sym in LEGS.items()}
        ltd = pd.Series({m: v[1] for m, v in details["gasoline"].items()}).sort_values()
        assert all(details["diesel"][m][1] == ltd[m] for m in ltd.index if m in details["diesel"]), "LTDs differ"
        prices = {leg: pd.DataFrame({m: daily_closes(ib, c, l) for m, (c, l) in details[leg].items()}).sort_index()
                  for leg in LEGS}

        now = datetime.now(ET)
        today = pd.Timestamp(now.date())
        for leg in LEGS:                                     # drop today's bar if the session hasn't closed
            if not args.allow_intraday and (now.hour, now.minute) < (17, 5):
                prices[leg] = prices[leg][prices[leg].index < today]
        px = build_spread(prices, ltd)

        # reconcile with IBKR positions
        held = {p.contract.localSymbol: p.position for p in ib.positions(account)
                if p.contract.symbol in LEGS.values()}
        expected = {}
        if state["position"]:
            for sym, sign in ((LEGS["gasoline"], 1), (LEGS["diesel"], -1)):
                expected[sym + state["held_month"]] = sign * state["position"]
        if {k: v for k, v in held.items() if v} != expected:
            print(f"POSITION MISMATCH: IBKR {held} vs state {expected}. Fix paper_state.json or the account; no orders sent.")
            sys.exit(2)

        if args.transmit and state.get("last_date") == px.index[-1].date().isoformat():
            print(f"already traded on the {state['last_date']} close; nothing to do")
            return
        action, info, new_state, trade_month = decide(px, state, ltd)
        orders = orders_for(action, new_state, trade_month)
        print(f"account {account} | {info['date']} front {info['front']} spread {info['spread']}c z {info['z']}")
        print(f"position {state['position']:+d} held {state['held_month']} -> action: {action} ({info['reason']})"
              + (f" | open P&L ${info['open_pnl_usd']:,.0f}, day {info['days_held']}" if "open_pnl_usd" in info else ""))
        for o in orders:
            print("   order:", *o)

        if action in ("enter_long", "enter_short"):
            new_state = dict(new_state, position=SPREADS if action == "enter_long" else -SPREADS,
                             entry_date=(px.index[-1] + BDAY).date().isoformat(), held_month=trade_month)
        elif action == "exit":
            blocked = int(np.sign(state["position"])) if (info["reason"] == "stop" and WAIT_RESET) else 0
            new_state = dict(EMPTY_STATE, blocked=blocked)
        elif action == "roll":
            new_state = dict(new_state, held_month=trade_month)

        if args.transmit and orders:
            from ib_async import Future, MarketOrder
            for local, side, qty in orders:
                sym = local[:3]
                c = ib.qualifyContracts(Future(sym, exchange=EXCHANGE, localSymbol=local))[0]
                trade = ib.placeOrder(c, MarketOrder(side, qty, account=account, tif="DAY"))
                ib.sleep(1)
                print(f"   sent {side} {qty} {local}: {trade.orderStatus.status}")
        if args.transmit:
            new_state["last_date"] = px.index[-1].date().isoformat()
            STATE_FILE.write_text(json.dumps(new_state, indent=2))
        else:
            print("dry run: nothing sent, state not saved (use --transmit)")

        log = pd.DataFrame([info | {"action": action, "orders": "; ".join(" ".join(map(str, o)) for o in orders),
                                    "transmitted": bool(args.transmit), "run_at": now.isoformat(timespec="seconds")}])
        log.to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    finally:
        ib.disconnect()


if __name__ == "__main__":
    main()
