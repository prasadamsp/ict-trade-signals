"""
dashboard/scanner.py — Live market scanner.

Fetches QQQ and BTC/USD hourly data, runs the proven OB algorithm,
writes live_data.json every 5 minutes.

Run: python dashboard/scanner.py          (one-shot)
     python dashboard/scanner.py --watch  (loop every 5 min)
"""

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

ET_OFFSET = -4   # EDT (March–November); change to -5 for EST (Nov–March)
OUT_PATH  = Path(__file__).parent / "live_data.json"


# ── Indicators ────────────────────────────────────────────────────────────────

def compute_ema(close, period):
    return pd.Series(close).ewm(span=period, adjust=False).mean()


def compute_atr(high, low, close, period=14):
    h, l, c = pd.Series(high), pd.Series(low), pd.Series(close)
    tr = pd.concat(
        [h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_rsi(close, period=14):
    c = pd.Series(close)
    d = c.diff()
    gain = d.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(span=period, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-10))


# ── OB Scanner ────────────────────────────────────────────────────────────────

def scan_order_blocks(df, ob_validity=60, impulse_bars=5,
                      min_impulse_atr=1.5, min_ob_body_atr=0.2,
                      swing_proximity_atr=3.0):
    """
    Scan for active ICT Order Blocks.
    Returns dict with 'bull' and/or 'bear' entries.
    """
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    atr_arr = compute_atr(h, l, c, 14).values
    n = len(c)

    # Swing highs / lows
    sh = pd.Series(h)
    sl = pd.Series(l)
    swing_hi = (sh == sh.rolling(21, center=True, min_periods=10).max())
    swing_lo = (sl == sl.rolling(21, center=True, min_periods=10).min())

    last_bull = None
    last_bear = None

    for i in range(impulse_bars + 1, n):
        ob_i = i - impulse_bars
        curr_atr = atr_arr[ob_i]
        if curr_atr <= 0:
            continue

        # ── Bullish OB (bearish candle → strong up impulse) ──────────
        if c[ob_i] < o[ob_i]:
            future_high = h[ob_i + 1 : i + 1].max()
            impulse = future_high - c[ob_i]
            body = o[ob_i] - c[ob_i]
            if impulse >= min_impulse_atr * curr_atr and body >= min_ob_body_atr * curr_atr:
                last_bull = {
                    "type": "BULL_OB",
                    "ob_idx": int(ob_i),
                    "ob_high": float(o[ob_i]),
                    "ob_low": float(c[ob_i]),
                    "ce": float((o[ob_i] + c[ob_i]) / 2),
                    "age": 0,
                    "atr": float(curr_atr),
                    "impulse_x_atr": float(impulse / curr_atr),
                    "date": df.index[ob_i].strftime("%b %d %H:%M ET"),
                }

        # ── Bearish OB (bullish candle → strong down impulse) ────────
        if c[ob_i] > o[ob_i]:
            future_low = l[ob_i + 1 : i + 1].min()
            impulse = c[ob_i] - future_low
            body = c[ob_i] - o[ob_i]
            if impulse >= min_impulse_atr * curr_atr and body >= min_ob_body_atr * curr_atr:
                last_bear = {
                    "type": "BEAR_OB",
                    "ob_idx": int(ob_i),
                    "ob_high": float(c[ob_i]),
                    "ob_low": float(o[ob_i]),
                    "ce": float((c[ob_i] + o[ob_i]) / 2),
                    "age": 0,
                    "atr": float(curr_atr),
                    "impulse_x_atr": float(impulse / curr_atr),
                    "date": df.index[ob_i].strftime("%b %d %H:%M ET"),
                }

        if last_bull:
            last_bull["age"] += 1
        if last_bear:
            last_bear["age"] += 1

        # Invalidation
        if last_bull and c[i] < last_bull["ob_low"]:
            last_bull = None
        if last_bear and c[i] > last_bear["ob_high"]:
            last_bear = None

    result = {}
    if last_bull and last_bull["age"] < ob_validity:
        result["bull"] = last_bull
    if last_bear and last_bear["age"] < ob_validity:
        result["bear"] = last_bear
    return result


# ── Trade setup builder ───────────────────────────────────────────────────────

def build_trade_setup(ob, trend, price, atr, rsi, is_btc=False):
    """Return trade setup dict with entry / SL / TP / checklist."""
    sl_mult = 0.3 if is_btc else 0.5
    rr = 3.0 if is_btc else 2.5
    rsi_filter_ok = 30 <= rsi <= 70
    trend_needed = "BULLISH" if ob["type"] == "BULL_OB" else "BEARISH"
    trend_ok = trend == trend_needed

    if ob["type"] == "BULL_OB":
        entry = ob["ce"]
        sl = ob["ob_low"] - atr * sl_mult
        tp = entry + (entry - sl) * rr
        direction = "LONG"
        price_in_zone = ob["ob_low"] <= price <= ob["ob_high"]
    else:
        entry = ob["ce"]
        sl = ob["ob_high"] + atr * sl_mult
        tp = entry - (sl - entry) * rr
        direction = "SHORT"
        price_in_zone = ob["ob_low"] <= price <= ob["ob_high"]

    risk = abs(entry - sl)
    reward = abs(tp - entry)
    in_session_now = False  # computed in JS from current time

    checklist = {
        "Trend aligned": trend_ok,
        "RSI 30–70": rsi_filter_ok,
        "OB valid (not expired)": ob["age"] < (30 if is_btc else 60),
        "Impulse ≥ 1.5× ATR": ob["impulse_x_atr"] >= 1.5,
        "Fresh OB (< 15 bars)": ob["age"] < 15,
        "Price near OB zone": abs(price - ob["ce"]) < atr * 3,
    }
    score = sum(checklist.values())

    return {
        "direction": direction,
        "entry": round(entry, 2),
        "sl": round(sl, 2),
        "tp": round(tp, 2),
        "risk": round(risk, 2),
        "reward": round(reward, 2),
        "rr": rr,
        "ob_high": round(ob["ob_high"], 2),
        "ob_low": round(ob["ob_low"], 2),
        "ob_ce": round(ob["ce"], 2),
        "ob_date": ob["date"],
        "ob_age": ob["age"],
        "impulse_x_atr": round(ob["impulse_x_atr"], 1),
        "price_in_zone": price_in_zone,
        "checklist": checklist,
        "score": int(score),
        "max_score": len(checklist),
    }


# ── Fetch & process ───────────────────────────────────────────────────────────

def fetch_instrument(ticker, ema_period, ob_validity, is_btc=False):
    period = "30d" if is_btc else "60d"
    df = yf.download(ticker, period=period, interval="1h",
                     auto_adjust=True, progress=False)
    if df.empty:
        return None

    df.columns = df.columns.get_level_values(0)
    # Convert to ET
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    else:
        df.index = df.index.tz_localize(None)
    df.index = df.index + pd.Timedelta(hours=ET_OFFSET)

    df["EMA"] = compute_ema(df["Close"], ema_period)
    df["ATR"] = compute_atr(df["High"], df["Low"], df["Close"], 14)
    df["RSI"] = compute_rsi(df["Close"], 14)

    # NY Open session bars
    t = df.index.hour + df.index.minute / 60
    df["in_session"] = (t >= 9.5) & (t < 11.5)

    last = df.iloc[-1]
    price = float(last["Close"])
    ema = float(last["EMA"])
    atr = float(last["ATR"])
    rsi = float(last["RSI"])
    trend = "BULLISH" if price > ema else "BEARISH"

    obs = scan_order_blocks(df, ob_validity=ob_validity)

    # Build trade setup for the OB aligned with trend
    setup = None
    aligned_ob = None
    if trend == "BULLISH" and "bull" in obs:
        aligned_ob = obs["bull"]
    elif trend == "BEARISH" and "bear" in obs:
        aligned_ob = obs["bear"]

    if aligned_ob:
        setup = build_trade_setup(aligned_ob, trend, price, atr, rsi, is_btc)

    # Last 5 NY Open bars for context
    ny_bars = df[df["in_session"]].tail(6)
    ny_bars_data = []
    for idx, row in ny_bars.iterrows():
        body = row["Close"] - row["Open"]
        ny_bars_data.append({
            "time": idx.strftime("%b %d %H:%M"),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "rsi": round(float(row["RSI"]), 1),
            "atr": round(float(row["ATR"]), 2),
            "bullish": float(body) >= 0,
        })

    # Recent 48h price range
    recent_48 = df.tail(48)
    hi_48 = float(recent_48["High"].max())
    lo_48 = float(recent_48["Low"].min())

    return {
        "ticker": ticker,
        "price": price,
        "ema": round(ema, 2),
        "ema_period": ema_period,
        "atr": round(atr, 2),
        "rsi": round(rsi, 1),
        "trend": trend,
        "last_bar_time": df.index[-1].strftime("%b %d %H:%M ET"),
        "obs": {k: v for k, v in obs.items()},
        "setup": setup,
        "ny_bars": ny_bars_data,
        "hi_48": round(hi_48, 2),
        "lo_48": round(lo_48, 2),
    }


def load_backtest_best(tsv_path="results.tsv"):
    """Load best Sharpe per instrument from results.tsv."""
    try:
        df = pd.read_csv(tsv_path, sep="\t")
        out = {}
        for inst in ["QQQ", "BTC"]:
            kept = df[(df["instrument"] == inst) & (df["status"].isin(["keep", "ok"]))]
            if kept.empty:
                continue
            best = kept.loc[kept["sharpe"].idxmax()]
            out[inst] = {
                "sharpe": round(float(best["sharpe"]), 4),
                "max_dd": round(float(best["max_dd_pct"]), 2),
                "win_rate": round(float(best["win_rate"]), 1),
                "num_trades": int(best["num_trades"]),
                "profit_factor": round(float(best["profit_factor"]), 2),
                "return_pct": round(float(best["return_pct"]), 1),
                "commit": str(best["commit"])[:7],
            }
        return out
    except Exception as e:
        return {"error": str(e)}


def run_scan():
    print(f"[scanner] Scanning at {datetime.now().strftime('%H:%M:%S')} ET...")

    qqq = fetch_instrument("QQQ",    ema_period=200, ob_validity=60, is_btc=False)
    btc = fetch_instrument("BTC-USD", ema_period=50,  ob_validity=30, is_btc=True)
    backtest = load_backtest_best()

    data = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S ET"),
        "et_offset": ET_OFFSET,
        "qqq": qqq,
        "btc": btc,
        "backtest": backtest,
        "strategy": {
            "name": "ICT Order Block — Structural CE Entry",
            "qqq_params": "EMA200 trend | NY Open 9:30–11:30 ET | RR 2.5:1 | SL 0.5×ATR | ob_validity 60 bars",
            "btc_params": "EMA50 trend  | NY Open 9:30–11:30 ET | RR 3.0:1 | SL 0.3×ATR | ob_validity 30 bars",
            "backtest_sharpe_qqq": 1.2175,
            "backtest_sharpe_btc": 1.1246,
            "backtest_period": "2024-04-01 → 2025-12-31",
        },
    }

    OUT_PATH.write_text(json.dumps(data, indent=2))
    print(f"[scanner] Written → {OUT_PATH}")
    if qqq and qqq.get("setup"):
        s = qqq["setup"]
        print(f"  QQQ {s['direction']}: entry={s['entry']} SL={s['sl']} TP={s['tp']} score={s['score']}/{s['max_score']}")
    if btc and btc.get("setup"):
        s = btc["setup"]
        print(f"  BTC {s['direction']}: entry={s['entry']:,.0f} SL={s['sl']:,.0f} TP={s['tp']:,.0f} score={s['score']}/{s['max_score']}")


if __name__ == "__main__":
    if "--watch" in sys.argv:
        while True:
            try:
                run_scan()
            except Exception as e:
                print(f"[scanner] ERROR: {e}")
            print("[scanner] Sleeping 5 min...")
            time.sleep(300)
    else:
        run_scan()
