"""
ICT Trade Signals — Streamlit Dashboard
Run: streamlit run streamlit_app.py
"""

import time
import warnings
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ICT Trade Signals",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { background-color: #0d1117; }
  .stApp { background-color: #0d1117; color: #c9d1d9; }
  div[data-testid="metric-container"] {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 12px;
  }
  .verdict-go     { background:#0d2818; color:#3fb950; border:1px solid #3fb950;
                    padding:12px 16px; border-radius:8px; font-weight:700; text-align:center; }
  .verdict-caution{ background:#1a150a; color:#d29922; border:1px solid #d29922;
                    padding:12px 16px; border-radius:8px; font-weight:700; text-align:center; }
  .verdict-wait   { background:#2d0e0e; color:#f85149; border:1px solid #f85149;
                    padding:12px 16px; border-radius:8px; font-weight:700; text-align:center; }
  .level-box      { background:#161b22; border:1px solid #30363d; border-radius:8px;
                    padding:10px; text-align:center; }
  .ob-zone-box    { background:#161b22; border:1px solid #58a6ff; border-radius:8px;
                    padding:10px; text-align:center; }
  h1, h2, h3     { color: #58a6ff !important; }
  .session-active { background:#0d2818; color:#3fb950; border:1px solid #3fb950;
                    padding:10px 16px; border-radius:8px; font-weight:700;
                    text-align:center; font-size:1.1rem; }
  .session-soon   { background:#1a150a; color:#d29922; border:1px solid #d29922;
                    padding:10px 16px; border-radius:8px; font-weight:700; text-align:center; }
  .session-closed { background:#161b22; color:#8b949e; border:1px solid #30363d;
                    padding:10px 16px; border-radius:8px; text-align:center; }
  .rule-ok   { color:#3fb950; }
  .rule-fail { color:#f85149; }
</style>
""", unsafe_allow_html=True)

ET_OFFSET = -4  # EDT (Mar–Nov)

# ── Indicators ────────────────────────────────────────────────────────────────

def compute_ema(close, period):
    return pd.Series(close).ewm(span=period, adjust=False).mean()

def compute_atr(high, low, close, period=14):
    h, l, c = pd.Series(high), pd.Series(low), pd.Series(close)
    tr = pd.concat([h-l, (h-c.shift(1)).abs(), (l-c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()

def compute_rsi(close, period=14):
    c = pd.Series(close); d = c.diff()
    g = d.clip(lower=0).ewm(span=period, adjust=False).mean()
    ls = (-d.clip(upper=0)).ewm(span=period, adjust=False).mean()
    return 100 - 100 / (1 + g / (ls + 1e-10))

# ── OB Scanner ────────────────────────────────────────────────────────────────

def scan_order_blocks(df, ob_validity=60, impulse_bars=5,
                      min_impulse_atr=1.5, min_ob_body_atr=0.2):
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    atr_arr = compute_atr(h, l, c, 14).values
    n = len(c)
    last_bull = last_bear = None

    for i in range(impulse_bars + 1, n):
        ob_i = i - impulse_bars
        curr_atr = atr_arr[ob_i]
        if curr_atr <= 0:
            continue
        # Bullish OB
        if c[ob_i] < o[ob_i]:
            imp = h[ob_i+1:i+1].max() - c[ob_i]
            body = o[ob_i] - c[ob_i]
            if imp >= min_impulse_atr * curr_atr and body >= min_ob_body_atr * curr_atr:
                last_bull = dict(type="BULL", ob_high=float(o[ob_i]), ob_low=float(c[ob_i]),
                                 ce=float((o[ob_i]+c[ob_i])/2), age=0,
                                 atr=float(curr_atr), impulse_x=float(imp/curr_atr),
                                 date=df.index[ob_i])
        # Bearish OB
        if c[ob_i] > o[ob_i]:
            imp = c[ob_i] - l[ob_i+1:i+1].min()
            body = c[ob_i] - o[ob_i]
            if imp >= min_impulse_atr * curr_atr and body >= min_ob_body_atr * curr_atr:
                last_bear = dict(type="BEAR", ob_high=float(c[ob_i]), ob_low=float(o[ob_i]),
                                 ce=float((c[ob_i]+o[ob_i])/2), age=0,
                                 atr=float(curr_atr), impulse_x=float(imp/curr_atr),
                                 date=df.index[ob_i])
        if last_bull: last_bull["age"] += 1
        if last_bear: last_bear["age"] += 1
        if last_bull and c[i] < last_bull["ob_low"]: last_bull = None
        if last_bear and c[i] > last_bear["ob_high"]: last_bear = None

    result = {}
    if last_bull and last_bull["age"] < ob_validity: result["bull"] = last_bull
    if last_bear and last_bear["age"] < ob_validity: result["bear"] = last_bear
    return result

# ── Data fetcher ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)  # cache 5 minutes
def fetch_data(ticker, ema_period, ob_validity, is_btc):
    period = "30d" if is_btc else "60d"
    df = yf.download(ticker, period=period, interval="1h", auto_adjust=True, progress=False)
    if df.empty:
        return None
    df.columns = df.columns.get_level_values(0)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.index = df.index + pd.Timedelta(hours=ET_OFFSET)

    df["EMA"]  = compute_ema(df["Close"], ema_period)
    df["ATR"]  = compute_atr(df["High"], df["Low"], df["Close"], 14)
    df["RSI"]  = compute_rsi(df["Close"], 14)
    t = df.index.hour + df.index.minute / 60
    df["in_session"] = (t >= 9.5) & (t < 11.5)

    obs = scan_order_blocks(df, ob_validity=ob_validity)
    return df, obs

# ── Session status ────────────────────────────────────────────────────────────

def get_session_status():
    now_utc = datetime.now(timezone.utc)
    et = now_utc + timedelta(hours=ET_OFFSET)
    h, m = et.hour, et.minute
    total_min = h * 60 + m
    is_weekend = et.weekday() >= 5
    if is_weekend:
        return "closed", "📴 Weekend — Market Closed", ""
    if 9*60+30 <= total_min < 11*60+30:
        rem = (11*60+30 - total_min)
        return "active", f"🟢 NY OPEN KILLZONE — ACTIVE", f"{rem // 60}h {rem % 60}m remaining"
    if total_min < 9*60+30:
        mins = 9*60+30 - total_min
        return "soon", "⏳ Session opens soon", f"Opens in {mins // 60}h {mins % 60}m"
    return "closed", "⏸ NY Open Closed Today", "Next session: tomorrow 9:30 AM ET"

# ── Trade setup builder ───────────────────────────────────────────────────────

def build_setup(ob, trend, price, atr, rsi, is_btc):
    sl_mult = 0.3 if is_btc else 0.5
    rr      = 3.0 if is_btc else 2.5
    aligned = (ob["type"] == "BULL" and trend == "BULLISH") or \
              (ob["type"] == "BEAR" and trend == "BEARISH")

    if ob["type"] == "BULL":
        entry = ob["ce"]; sl = ob["ob_low"] - atr * sl_mult
        tp = entry + (entry - sl) * rr; direction = "LONG"
    else:
        entry = ob["ce"]; sl = ob["ob_high"] + atr * sl_mult
        tp = entry - (sl - entry) * rr; direction = "SHORT"

    checklist = {
        "Trend aligned with OB":        aligned,
        "RSI between 30–70":            30 <= rsi <= 70,
        "OB not expired":               ob["age"] < (30 if is_btc else 60),
        "Strong impulse (≥ 1.5× ATR)":  ob["impulse_x"] >= 1.5,
        "Fresh OB (< 15 bars old)":     ob["age"] < 15,
        "Price within 3× ATR of zone":  abs(price - ob["ce"]) < atr * 3,
    }
    score = sum(checklist.values())
    return dict(direction=direction, entry=round(entry,2), sl=round(sl,2), tp=round(tp,2),
                risk=round(abs(entry-sl),2), reward=round(abs(tp-entry),2), rr=rr,
                ob=ob, checklist=checklist, score=score, max_score=len(checklist),
                price_in_zone=ob["ob_low"] <= price <= ob["ob_high"])

# ── Render instrument panel ───────────────────────────────────────────────────

def render_instrument(col, ticker, ema_period, ob_validity, is_btc, label, emoji):
    with col:
        st.markdown(f"### {emoji} {label}")
        result = fetch_data(ticker, ema_period, ob_validity, is_btc)
        if result is None:
            st.error("Failed to fetch data")
            return

        df, obs = result
        last = df.iloc[-1]
        price  = float(last["Close"])
        ema    = float(last["EMA"])
        atr    = float(last["ATR"])
        rsi    = float(last["RSI"])
        trend  = "BULLISH" if price > ema else "BEARISH"
        trend_emoji = "🟢" if trend == "BULLISH" else "🔴"

        # Price + indicators
        c1, c2, c3, c4 = st.columns(4)
        fmt = lambda v: f"${v:,.0f}" if is_btc else f"${v:.2f}"
        c1.metric("Price", fmt(price))
        c2.metric(f"EMA {ema_period}", fmt(ema),
                  delta="Bullish" if trend=="BULLISH" else "Bearish",
                  delta_color="normal" if trend=="BULLISH" else "inverse")
        c3.metric("ATR (14h)", fmt(atr))
        rsi_note = "Oversold" if rsi < 30 else "Overbought" if rsi > 70 else "Normal"
        c4.metric("RSI (14)", f"{rsi:.1f}", delta=rsi_note,
                  delta_color="off" if 30<=rsi<=70 else "inverse")

        st.markdown(f"**Trend:** {trend_emoji} {trend} &nbsp;|&nbsp; Last bar: `{df.index[-1].strftime('%b %d %H:%M ET')}`")
        st.divider()

        # Determine active setup
        setup = None
        aligned_ob = obs.get("bull") if trend == "BULLISH" else obs.get("bear")
        if aligned_ob:
            setup = build_setup(aligned_ob, trend, price, atr, rsi, is_btc)

        if setup:
            dir_emoji = "▲" if setup["direction"] == "LONG" else "▼"
            dir_color = "green" if setup["direction"] == "LONG" else "red"
            st.markdown(f"**Active Setup: :{dir_color}[{dir_emoji} {setup['direction']}]**")

            # OB info
            ob = setup["ob"]
            st.caption(
                f"OB formed: {ob['date'].strftime('%b %d %H:%M ET')} · "
                f"Age: {ob['age']} bars · Impulse: {ob['impulse_x']:.1f}× ATR · "
                f"Zone: {fmt(ob['ob_low'])} — {fmt(ob['ob_high'])}"
            )

            # Levels
            l1, l2, l3 = st.columns(3)
            l1.markdown(f"""<div class="ob-zone-box"><div style="font-size:0.7rem;color:#8b949e;">CE ENTRY</div>
              <div style="font-size:1.2rem;font-weight:700;color:#58a6ff;">{fmt(setup['entry'])}</div></div>""",
              unsafe_allow_html=True)
            l2.markdown(f"""<div class="level-box"><div style="font-size:0.7rem;color:#8b949e;">STOP LOSS</div>
              <div style="font-size:1.2rem;font-weight:700;color:#f85149;">{fmt(setup['sl'])}</div></div>""",
              unsafe_allow_html=True)
            l3.markdown(f"""<div class="level-box"><div style="font-size:0.7rem;color:#8b949e;">TAKE PROFIT</div>
              <div style="font-size:1.2rem;font-weight:700;color:#3fb950;">{fmt(setup['tp'])}</div></div>""",
              unsafe_allow_html=True)

            st.markdown("")
            ri, re, rr_ = st.columns(3)
            ri.markdown(f"**Risk:** :red[{fmt(setup['risk'])}]")
            re.markdown(f"**Reward:** :green[{fmt(setup['reward'])}]")
            rr_.markdown(f"**RR:** :blue[{setup['rr']}:1]")

            if setup["price_in_zone"]:
                st.success("🎯 Price is IN the OB zone now — ready to enter at killzone open")
            else:
                st.info(f"⏳ Wait for price to retrace to {fmt(setup['entry'])} during NY Open")

            # Checklist
            st.markdown("**Signal Checklist:**")
            for rule, passed in setup["checklist"].items():
                icon = "✅" if passed else "❌"
                st.markdown(f"{icon} {rule}")

            # Score + verdict
            score, max_s = setup["score"], setup["max_score"]
            st.progress(score / max_s, text=f"Signal strength: {score}/{max_s}")

            if score / max_s >= 0.85:
                st.markdown('<div class="verdict-go">✅ HIGH PROBABILITY — Execute during NY Open killzone</div>',
                            unsafe_allow_html=True)
            elif score / max_s >= 0.6:
                st.markdown('<div class="verdict-caution">⚠ CONDITIONAL — Wait for remaining conditions to be met</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="verdict-wait">❌ LOW PROBABILITY — Skip this setup</div>',
                            unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict-wait">⏸ No OB aligned with trend · Wait for next session</div>',
                        unsafe_allow_html=True)
            all_obs = list(obs.values())
            if all_obs:
                st.caption("OBs found (not trend-aligned):")
                for ob in all_obs:
                    st.caption(f"  {ob['type']} @ {fmt(ob['ce'])} | formed {ob['date'].strftime('%b %d %H:%M')} | age {ob['age']} bars")

        # Recent NY Open candles
        st.markdown("**Recent NY Open bars (1H):**")
        ny = df[df["in_session"]].tail(8).copy()
        ny["Dir"] = ny.apply(lambda r: "🟢" if r["Close"] >= r["Open"] else "🔴", axis=1)
        ny["RSI"] = ny["RSI"].round(1)
        display = ny[["Dir","Open","High","Low","Close","RSI"]].copy()
        if is_btc:
            for col_name in ["Open","High","Low","Close"]:
                display[col_name] = display[col_name].apply(lambda x: f"${x:,.0f}")
        else:
            for col_name in ["Open","High","Low","Close"]:
                display[col_name] = display[col_name].apply(lambda x: f"${x:.2f}")
        display.index = display.index.strftime("%b %d %H:%M")
        st.dataframe(display, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

st.title("⚡ ICT Trade Signals — Execution Dashboard")
st.caption("QQQ (NAS100) + BTC/USD · Order Block Strategy · Backtested Sharpe: QQQ 1.22 / BTC 1.12 (Apr 2024–Dec 2025, 1H)")

# ── Session bar ───────────────────────────────────────────────────────────────
status, label, detail = get_session_status()
css_class = {"active": "session-active", "soon": "session-soon", "closed": "session-closed"}[status]
st.markdown(
    f'<div class="{css_class}">{label}<br>'
    f'<span style="font-size:0.85rem; font-weight:400;">{detail} &nbsp;·&nbsp; 9:30–11:30 AM ET · Enter ONLY during this window</span></div>',
    unsafe_allow_html=True,
)
st.markdown("")

# ── Backtest summary ──────────────────────────────────────────────────────────
with st.expander("📊 Backtested Strategy Performance (Apr 2024 – Dec 2025, 21 months)", expanded=False):
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**QQQ / NAS100**")
        st.metric("Sharpe Ratio", "1.22", delta="Target > 1.5")
        st.metric("Max Drawdown", "3.4%", delta="Excellent")
        st.metric("Win Rate", "43%", delta="with 2.5:1 RR")
        st.metric("Trades (21 mo)", "21", delta="Very selective")
    with b2:
        st.markdown("**BTC/USD**")
        st.metric("Sharpe Ratio", "1.12", delta="Target > 1.5")
        st.metric("Max Drawdown", "5.6%", delta="Excellent")
        st.metric("Win Rate", "45%", delta="with 3:1 RR")
        st.metric("Trades (21 mo)", "31", delta="Very selective")
    st.caption("Strategy: OB Consequent Encroachment entry + Swing confluence filter + RSI filter + EMA trend")

st.markdown("---")

# ── Main instrument panels ────────────────────────────────────────────────────
col_qqq, col_btc = st.columns(2)
render_instrument(col_qqq, "QQQ",     200, 60, False, "QQQ / NAS100",  "📈")
render_instrument(col_btc, "BTC-USD",  50, 30, True,  "BTC / USD",     "₿")

st.markdown("---")

# ── Rules ─────────────────────────────────────────────────────────────────────
with st.expander("📋 Algorithm Rules — All must be ✅ before executing", expanded=False):
    rules = st.columns(2)
    with rules[0]:
        st.markdown("""
**Entry conditions (all required):**
- ⏰ **Killzone only** — NY Open 9:30–11:30 AM ET
- 📈 **Trend** — Price above EMA200 (QQQ) / EMA50 (BTC)
- 📊 **RSI 30–70** — Not oversold or overbought at entry
- 🧱 **Order Block** — Last bearish candle (for longs) before impulse ≥ 1.5× ATR
- 🎯 **CE Entry** — Enter at 50% midpoint of OB body (Consequent Encroachment)
        """)
    with rules[1]:
        st.markdown("""
**Risk management:**
- 📐 **Stop Loss** — QQQ: 0.5× ATR below OB low · BTC: 0.3× ATR below OB low
- 💰 **Take Profit** — QQQ: 2.5:1 RR · BTC: 3.0:1 RR
- ⏱ **OB Expiry** — QQQ: 60 bars max · BTC: 30 bars max
- 🚫 **OB Invalidated** — if price closes through OB zone before entry
- 1️⃣ **One trade at a time** — no pyramiding
        """)

# ── Auto-refresh ──────────────────────────────────────────────────────────────
st.caption(f"Data refreshes every 5 minutes · Last page load: {datetime.now().strftime('%H:%M:%S')}")
refresh_placeholder = st.empty()
with refresh_placeholder.container():
    if st.button("🔄 Refresh Now"):
        st.cache_data.clear()
        st.rerun()

# Auto-rerun every 5 minutes
time.sleep(300)
st.rerun()
