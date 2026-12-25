"""TradeAI: a BTC/USD PAPER trading simulator. It cannot place real orders."""
import json
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import streamlit as st

API = "https://api.exchange.coinbase.com/products/BTC-USD"  # public, no key
STATE_FILE = "tradeai_state.json"
START_BALANCE = 1000.0
RISK, STOP, TAKE, FEE = 0.01, 0.015, 0.03, 0.001
CANDLE = 300  # 5-minute candles


# ---------- Saved simulation ----------
def new_state():
    return {"cash": START_BALANCE, "position": None, "trades": [],
            "running": False, "last_entry_candle": 0}


def load_state():
    if not os.path.exists(STATE_FILE):
        return new_state()
    with open(STATE_FILE) as f:
        return json.load(f)


def save_state(s):
    with open(STATE_FILE + ".tmp", "w") as f:
        json.dump(s, f)
    os.replace(STATE_FILE + ".tmp", STATE_FILE)


def set_running(value):
    s = load_state()
    s["running"] = value
    save_state(s)


# ---------- Market data ----------
def get_json(path, params=None):
    r = requests.get(API + path, params=params, timeout=10,
                     headers={"User-Agent": "TradeAI-paper"})
    r.raise_for_status()
    return r.json()


def fetch_market():
    """Return (candles, live_price). Raises if data is bad or stale."""
    rows = get_json("/candles", {"granularity": CANDLE})
    tick = get_json("/ticker")
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df = df.sort_values("time").reset_index(drop=True)
    price = float(tick["price"])
    tick_time = pd.Timestamp(tick["time"]).timestamp()
    now = time.time()
    if len(df) < 100 or price <= 0:
        raise ValueError("Not enough valid market data was returned.")
    if now - tick_time > 180 or now - df["time"].iloc[-1] > 3 * CANDLE:
        raise ValueError("Market data is stale. Also check your device clock.")
    return df, price


# ---------- Indicators and signals ----------
def add_indicators(df):
    df = df.copy()
    c = df["close"]
    df["EMA20"] = c.ewm(span=20, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    df["RSI"] = (100 * gain / (gain + loss)).fillna(50)
    df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["MACD signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    buy = ((df["EMA20"] > df["EMA50"]) & (df["MACD"] > df["MACD signal"])
           & df["RSI"].between(45, 70))
    sell = (((df["EMA20"] < df["EMA50"]) & (df["MACD"] < df["MACD signal"]))
            | (df["RSI"] > 75))
    df["signal"] = "HOLD"
    df.loc[buy, "signal"] = "BUY"
    df.loc[sell, "signal"] = "SELL"
    return df


# ---------- Simulated trading ----------
def close_position(s, price, reason):
    p = s["position"]
    proceeds = p["qty"] * price
    exit_fee = proceeds * FEE
    s["cash"] += proceeds - exit_fee
    s["trades"].append({
        "Opened (UTC)": stamp(p["time"]), "Closed (UTC)": stamp(time.time()),
        "BTC": round(p["qty"], 8), "Entry": round(p["entry"], 2),
        "Exit": round(price, 2), "Fees": round(p["fee"] + exit_fee, 4),
        "P&L (sim)": round(p["qty"] * (price - p["entry"]) - p["fee"] - exit_fee, 4),
        "Reason": reason})
    s["position"] = None


def check_exits(s, df, price):
    """Stop/take protection. Stays active even when automation is stopped."""
    p = s["position"]
    if not p:
        return
    # Candles that began after entry catch moves between refreshes.
    for k in df[df["time"] >= p["time"]].itertuples():
        if k.low <= p["stop"]:
            return close_position(s, min(p["stop"], k.open), "Stop loss (candle)")
        if k.high >= p["take"]:
            return close_position(s, p["take"], "Take profit (candle)")
    if price <= p["stop"]:
        close_position(s, price, "Stop loss")
    elif price >= p["take"]:
        close_position(s, p["take"], "Take profit")


def open_position(s, price, candle_time):
    stop = price * (1 - STOP)
    # Loss per BTC if stopped out, including both fees
    unit_risk = (price - stop) + FEE * (price + stop)
    qty = min(s["cash"] * RISK / unit_risk, s["cash"] / (price * (1 + FEE)))
    fee = qty * price * FEE
    s["cash"] -= qty * price + fee
    s["position"] = {"qty": qty, "entry": price, "fee": fee, "stop": stop,
                     "take": price * (1 + TAKE), "time": time.time()}
    s["last_entry_candle"] = candle_time


def run_strategy(s, df, price):
    check_exits(s, df, price)
    if not s["running"]:
        return
    closed = df[df["time"] + CANDLE <= time.time()]
    last, prev = closed.iloc[-1], closed.iloc[-2]
    if s["position"]:
        if last["signal"] == "SELL":
            close_position(s, price, "Sell signal")
    # Enter only on a NEW buy signal, at most once per candle
    elif (last["signal"] == "BUY" and prev["signal"] != "BUY"
          and int(last["time"]) != s["last_entry_candle"]):
        open_position(s, price, int(last["time"]))


# ---------- Dashboard ----------
def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def money(x):
    return f"-${abs(x):,.2f}" if x < 0 else f"${x:,.2f}"


@st.fragment(run_every="60s")
def dashboard():
    try:
        s = load_state()
    except (OSError, ValueError) as e:
        st.error(f"Saved simulation can't be read: {e}. "
                 f"Fix or delete {STATE_FILE}, or use Reset below.")
        return

    a, b = st.columns(2)
    a.button("▶ Start", on_click=set_running, args=(True,),
             disabled=s["running"], width="stretch")
    b.button("■ Stop", on_click=set_running, args=(False,),
             disabled=not s["running"], width="stretch")
    st.caption("🟢 Auto paper trading is ON" if s["running"] else
               "⚪ Stopped: no new trades. Stop loss and take profit still apply.")

    df = price = None
    try:
        df, price = fetch_market()
        df = add_indicators(df)
    except requests.RequestException as e:
        st.error(f"Market data unavailable: {e}\n\nNo trades were made. "
                 "Check your internet connection. Retrying in 60 seconds.")
    except (ValueError, KeyError, TypeError) as e:
        price = None
        st.error(f"Market data unusable: {e} No trades were made.")

    if price is not None:
        try:
            run_strategy(s, df, price)
            save_state(s)
        except OSError as e:
            st.error(f"Could not save the simulation: {e}")
            return

        last = df[df["time"] + CANDLE <= time.time()].iloc[-1]
        st.metric("BTC/USD (live, Coinbase)", money(price))
        {"BUY": st.success, "SELL": st.error, "HOLD": st.info}[last["signal"]](
            f"Signal: **{last['signal']}** (last closed 5-minute candle)")
        c = st.columns(4)
        c[0].metric("RSI 14", f"{last['RSI']:.1f}")
        c[1].metric("MACD", f"{last['MACD']:.1f}",
                    f"{last['MACD'] - last['MACD signal']:+.1f} vs signal",
                    delta_color="off")
        c[2].metric("EMA 20", f"{last['EMA20']:,.0f}")
        c[3].metric("EMA 50", f"{last['EMA50']:,.0f}")

    st.subheader("Simulated account")
    p = s["position"]
    equity = s["cash"]
    if p:
        equity = None
        if price is not None:
            equity = s["cash"] + p["qty"] * price * (1 - FEE)
    realized = sum(t["P&L (sim)"] for t in s["trades"])
    c = st.columns(4)
    c[0].metric("Cash (sim)", money(s["cash"]))
    c[1].metric("Equity (sim)", "n/a" if equity is None else money(equity))
    c[2].metric("Realized P&L (sim)", money(realized))
    c[3].metric("Total P&L (sim)",
                "n/a" if equity is None else money(equity - START_BALANCE))

    st.subheader("Open position (simulated)")
    if p:
        row = {"BTC": f"{p['qty']:.8f}", "Entry": money(p["entry"]),
               "Stop": money(p["stop"]), "Take": money(p["take"])}
        if price is not None:
            row["Open P&L"] = money(
                p["qty"] * (price * (1 - FEE) - p["entry"]) - p["fee"])
        st.dataframe(pd.DataFrame([row]), hide_index=True)
    else:
        st.write("None. A trade opens when a new BUY signal appears while running.")

    st.subheader("Trade history (simulated)")
    if s["trades"]:
        history = pd.DataFrame(s["trades"][::-1])
        st.dataframe(history, hide_index=True)
        st.download_button("Download CSV", history.to_csv(index=False),
                           "tradeai_simulated_trades.csv")
    else:
        st.write("No closed trades yet.")

    if price is not None:
        chart = df.tail(100).copy()
        chart.index = pd.to_datetime(chart["time"], unit="s")
        st.subheader("Price and EMAs")
        st.line_chart(chart[["close", "EMA20", "EMA50"]])
        st.subheader("RSI")
        st.line_chart(chart["RSI"], height=180)
        st.subheader("MACD")
        st.line_chart(chart[["MACD", "MACD signal"]], height=200)
    st.caption(f"Updated {stamp(time.time())} UTC")


st.set_page_config(page_title="TradeAI (simulated)", page_icon="📈")
st.markdown("""<style>
@media (max-width: 640px) {
  .block-container {padding-left: 1rem; padding-right: 1rem;}
  [data-testid="stHorizontalBlock"] {flex-direction: row; flex-wrap: wrap;}
  [data-testid="stColumn"] {min-width: calc(50% - 1rem); flex: 1;}
}
.stButton button {min-height: 3rem;}
</style>""", unsafe_allow_html=True)
st.title("TradeAI")
st.warning("SIMULATION ONLY. All balances, trades and results are simulated. "
           "No real orders are placed. Not financial advice.")

dashboard()

with st.expander("Instructions and rules"):
    st.markdown("""
- Press **Start**. Keep this page open and the screen on; it refreshes every 60 s.
- **BUY:** EMA20 above EMA50, MACD above its signal line, RSI 45 to 70.
- **SELL:** EMA20 below EMA50 with MACD below its signal line, or RSI above 75.
- **HOLD:** anything else. Long only, one position at a time.
- Risk 1% of the account per trade including fees. Stop 1.5%, take profit 3%,
  fee 0.1% per side. Price gaps can make a loss bigger than planned.
- Never enter an API key or password. This app does not ask for one.
""")

with st.expander("Reset simulation"):
    if st.checkbox("Yes, erase my simulated history") and st.button("Reset to $1,000"):
        save_state(new_state())
        st.rerun()
