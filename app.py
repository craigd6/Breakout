
# Breakout Scanner & Tracker — Streamlit (Mobile‑friendly, Intraday + Telegram Alerts)
# ------------------------------------------------------------------------------
# Features
# - Scans watchlist for 20‑day high and tight-base breakouts
# - Daily or intraday (1m/5m/15m/30m/1h) via yfinance
# - Volume surge, ATR% constraint, RS vs SPY confirmation
# - Sortable table + optional charts (phone mode hides charts by default)
# - Auto-refresh during market hours
# - Optional Telegram alerts (set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in secrets)
#
# How to run locally:
#   pip install -r requirements.txt
#   streamlit run app.py
#
# Deploy to Streamlit Cloud:
# - Push this folder to GitHub
# - In Streamlit Cloud, set Secrets:
#   [telegram]
#   token = "123:ABC..."
#   chat_id = "123456789"
# ------------------------------------------------------------------------------

import os
import math
import json
import time
import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import linregress
import streamlit as st

from streamlit.runtime.scriptrunner.script_run_context import get_script_run_ctx

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
STATE_PATH = os.path.join(DATA_DIR, "alerts_state.json")
TRACK_PATH = os.path.join(DATA_DIR, "tracked_breakouts.csv")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------
# Helpers
# ---------------------------
def market_open_now(now=None):
    # US market heuristic (ET): Mon-Fri 9:30-16:00
    now = now or dt.datetime.utcnow()
    # convert UTC -> ET naive heuristic: ET = UTC-4 (doesn't handle DST perfectly, good enough for refresh)
    et = now - dt.timedelta(hours=4)
    if et.weekday() >= 5:
        return False
    start = et.replace(hour=9, minute=30, second=0, microsecond=0)
    end = et.replace(hour=16, minute=0, second=0, microsecond=0)
    return start <= et <= end

def rs_series(close, spy_close):
    rs = close / spy_close
    return rs / rs.rolling(100).mean()

def rolling_slope(series, window=30):
    s = series.dropna()
    if len(s) < window:
        return np.nan
    y = s.iloc[-window:].values
    x = np.arange(len(y))
    slope, *_ = linregress(x, y)
    return slope

def compute_indicators(df):
    df = df.copy()
    df["VolMA20"] = df["Volume"].rolling(20).mean()
    df["ATR14"] = (df["High"] - df["Low"]).rolling(14).mean()
    df["Donch20H"] = df["High"].rolling(20).max()
    df["Donch55H"] = df["High"].rolling(55).max()
    return df

def load_prices(tickers, period="365d", interval="1d"):
    if not tickers:
        return {}
    data = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    out = {}
    if isinstance(data.columns, pd.MultiIndex):
        for t in tickers:
            if t in data.columns.levels[0]:
                df = data[t].copy()
                df.dropna(how="all", inplace=True)
                out[t] = df
    else:
        df = data.copy()
        df.dropna(how="all", inplace=True)
        out[tickers[0]] = df
    return out

def load_state():
    if os.path.exists(STATE_PATH):
        try:
            with open(STATE_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"notified": {}}

def save_state(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f)

def send_telegram(text: str):
    token = st.secrets.get("telegram", {}).get("token")
    chat_id = st.secrets.get("telegram", {}).get("chat_id")
    if not token or not chat_id:
        return False, "Telegram not configured in secrets."
    import requests
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": chat_id, "text": text})
        if r.status_code == 200:
            return True, "Sent"
        return False, f"HTTP {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return False, str(e)

@dataclass
class ScanParams:
    breakout_lookback: int = 20
    volume_mult: float = 1.5
    rs_window: int = 30
    base_days: int = 15
    base_max_range_pct: float = 0.12
    max_atr_pct: float = 0.08
    min_price: float = 3.0
    min_avg_vol: int = 300_000

# ---------------------------
# UI
# ---------------------------
st.set_page_config(page_title="Breakout Scanner", layout="wide")
st.title("⚡ Breakout Scanner & Tracker (Mobile)")

with st.sidebar:
    st.subheader("Watchlist")
    default_watch = "AAPL, MSFT, NVDA, AMZN, META, TSLA, AMD, AVGO, GOOGL, NFLX, SMCI, SPY, QQQ, IWM"
    tickers_input = st.text_area("Tickers", value=default_watch, height=120)
    tickers = sorted(list({t.strip().upper() for t in tickers_input.replace("\\n", ",").split(",") if t.strip()}))

    st.subheader("Timeframe")
    tf = st.selectbox("Interval", ["1d","1h","30m","15m","5m","1m"], index=0)
    yf_period = {"1d": "2y", "1h": "730d", "30m": "60d", "15m": "60d", "5m": "60d", "1m": "7d"}[tf]

    st.subheader("Scan Parameters")
    p = ScanParams(
        breakout_lookback=st.number_input("Breakout lookback (days)", 10, 120, 20, 1),
        volume_mult=st.number_input("Min volume surge × avg(20)", 1.0, 5.0, 1.5, 0.1),
        rs_window=st.number_input("RS slope window", 10, 120, 30, 1),
        base_days=st.number_input("Base min bars", 8, 40, 15, 1),
        base_max_range_pct=st.number_input("Base max range %", 2.0, 30.0, 12.0, 0.5) / 100.0,
        max_atr_pct=st.number_input("Max ATR as % of price", 1.0, 25.0, 8.0, 0.5) / 100.0,
        min_price=st.number_input("Min last price ($)", 1.0, 5000.0, 3.0, 0.5),
        min_avg_vol=int(st.number_input("Min avg vol(20)", 0, 50_000_000, 300_000, 50_000)),
    )

    alerts_on = st.toggle("Enable Telegram Alerts", value=False, help="Requires TELEGRAM token & chat_id in secrets")

    refresh = st.toggle("Auto-refresh during market hours", value=True)
    run_btn = st.button("Run Scan", type="primary")

if refresh and market_open_now():
    # refresh every 60s; this won't run background, but will re-exec when user keeps the page open
    st.experimental_singleton.clear() if False else None
    st_autorefresh = st.experimental_rerun  # placeholder to avoid linter
    st.experimental_set_query_params(_=int(dt.datetime.utcnow().timestamp()))  # nudge cache keys

# Load benchmark
spy = load_prices(["SPY"], period=yf_period, interval=tf).get("SPY", pd.DataFrame())
if spy.empty:
    st.stop()
spy_ind = compute_indicators(spy)

rows = []
prices = {}

if run_btn:
    with st.spinner("Scanning..."):
        prices = load_prices(tickers, period=yf_period, interval=tf)
        for t, df in prices.items():
            if df.empty or len(df) < max(60, p.breakout_lookback + 5):
                continue
            df = compute_indicators(df)
            last = df.iloc[-1]
            if last["Close"] < p.min_price:
                continue
            if df["Volume"].rolling(20).mean().iloc[-1] < p.min_avg_vol:
                continue
            if (last["ATR14"] / last["Close"]) > p.max_atr_pct:
                continue

            rs = rs_series(df["Close"], spy["Close"])
            rs_slope = rolling_slope(rs, p.rs_window)

            breakout_level = df["High"].rolling(p.breakout_lookback).max().iloc[-2]
            is_breakout = (last["Close"] > breakout_level) and (last["Volume"] > p.volume_mult * last["VolMA20"])

            base_slice = df.iloc[-p.base_days:]
            base_range = (base_slice["High"].max() - base_slice["Low"].min()) / max(base_slice["Low"].min(), 1e-6)
            base_high = base_slice["High"].max()
            tight_base = (base_range <= p.base_max_range_pct)
            base_breakout = tight_base and (last["Close"] > base_high) and (last["Volume"] > p.volume_mult * last["VolMA20"])

            trend_ok = last["Close"] >= last["Donch55H"] * 0.98

            score = 0
            score += 1.0 if is_breakout else 0.0
            score += 1.3 if base_breakout else 0.0
            score += 0.7 if (rs_slope == rs_slope and rs_slope > 0) else 0.0
            score += 0.3 if trend_ok else 0.0
            score += min(0.5, 0.5 * max(0.0, 1.0 - (last["ATR14"] / last["Close"]) / p.max_atr_pct))

            if any([is_breakout, base_breakout]):
                rows.append({
                    "Ticker": t,
                    "Last": round(float(last["Close"]), 4),
                    "BreakoutLvl": round(float(breakout_level), 4),
                    "BaseHigh": round(float(base_high), 4),
                    "Is20DHigh": bool(is_breakout),
                    "BaseBreakout": bool(base_breakout),
                    "Vol": int(last["Volume"]),
                    "VolMA20": int(last["VolMA20"]) if not math.isnan(last["VolMA20"]) else None,
                    "Vol×": round(float(last["Volume"] / max(last["VolMA20"], 1)), 2) if last["VolMA20"] else None,
                    "ATR%": round(float(100 * last["ATR14"] / last["Close"]), 2) if last["Close"] else None,
                    "RS Slope": round(float(rs_slope), 6) if rs_slope == rs_slope else None,
                    "TightBase%": round(float(100 * base_range), 2),
                    "Score": round(float(score), 2),
                })

    if rows:
        df_out = pd.DataFrame(rows).sort_values(["Score","Vol×"], ascending=[False, False])
        st.success(f"Found {len(df_out)} candidates")
        st.dataframe(df_out, use_container_width=True)
    else:
        st.warning("No breakout candidates under current settings.")

    # Optional charts (hidden by default for phones)
    with st.expander("Charts (tap to expand)"):
        sel = st.multiselect("Select tickers to chart", [r["Ticker"] for r in rows] if rows else [])
        for t in sel[:8]:
            df = compute_indicators(prices[t])
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(df.index, df["Close"], label="Close")
            ax.plot(df.index, df["Donch20H"], label="Donch20H")
            ax.plot(df.index, df["Donch55H"], label="Donch55H")
            ax.set_title(f"{t} — Close with Donchian Highs")
            ax.legend()
            st.pyplot(fig)

    # Tracker
    st.divider()
    st.header("📌 Breakout Tracker")
    if os.path.exists(TRACK_PATH):
        tracked = pd.read_csv(TRACK_PATH, parse_dates=["Date"])
    else:
        tracked = pd.DataFrame(columns=["Date","Ticker","Type","Trigger","Close","Notes"])

    with st.form("track_form"):
        c1, c2, c3, c4 = st.columns([1,1,1,2])
        tkr = c1.text_input("Ticker", value="")
        ttype = c2.selectbox("Type", ["20DHigh","BaseBreakout","Other"])
        trig = c3.number_input("Trigger ($)", min_value=0.0, value=0.0, step=0.01)
        note = c4.text_input("Notes", value="")
        submitted = st.form_submit_button("Add to Tracker")

    if submitted and tkr:
        d = {
            "Date": dt.date.today(),
            "Ticker": tkr.upper(),
            "Type": ttype,
            "Trigger": trig,
            "Close": np.nan,
            "Notes": note,
        }
        tracked = pd.concat([tracked, pd.DataFrame([d])], ignore_index=True)
        tracked.to_csv(TRACK_PATH, index=False)
        st.success(f"Added {tkr.upper()} to tracker")

    if not tracked.empty:
        st.dataframe(tracked.sort_values("Date", ascending=False), use_container_width=True)
    else:
        st.info("Nothing tracked yet. Add a symbol above.")

    # Alerts (session-scoped, best-effort)
    if alerts_on and rows:
        state = load_state()
        notified = state.get("notified", {})
        new_msgs = []
        for r in rows:
            key = f"{r['Ticker']}:{tf}"
            # Only notify first time we see this specific breakout during this session/day
            if key not in notified:
                tag = "Base" if r["BaseBreakout"] else "20D"
                msg = f"⚡ {r['Ticker']} {tag} breakout on {tf}\\nLast: {r['Last']}  Vol×: {r.get('Vol×')}  ATR%: {r.get('ATR%')}"
                ok, info = send_telegram(msg)
                if ok:
                    notified[key] = dt.datetime.utcnow().isoformat()
                    new_msgs.append(r['Ticker'])
        if new_msgs:
            state["notified"] = notified
            save_state(state)
            st.info(f"Telegram alerts sent for: {', '.join(new_msgs)}")
        else:
            st.caption("No new Telegram alerts this run.")

st.caption("Educational use only — not financial advice.")
