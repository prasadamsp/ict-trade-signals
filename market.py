"""
market.py — FIXED EVALUATION LAYER. DO NOT MODIFY.

This file is the ground truth for all experiment evaluation.
It downloads and caches market data, runs backtests, and returns metrics.
The agent must never edit this file — only strategy.py is fair game.

Instruments:
  QQQ  — NASDAQ-100 ETF (proxy for IC Markets NAS100 CFD)
  BTC  — Bitcoin/USD (IC Markets BTCUSD CFD)

Data source: yfinance (hourly, 2022–2024 in-sample)
Backtest:    backtesting.py (event-driven, no look-ahead)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import yfinance as yf
from backtesting import Backtest

warnings.filterwarnings("ignore")

# ============================================================
# CONSTANTS — DO NOT MODIFY
# ============================================================

CACHE_DIR = Path.home() / ".cache" / "ict-research"

# In-sample window (agent sees only this data)
# Note: yfinance 1h bars available for last 730 days only
# Today: 2026-03-15 → 730 days back ≈ 2024-03-15
IS_START = "2024-04-01"
IS_END   = "2025-12-31"

# Out-of-sample window (used by meta_agent only, hidden from research agents)
OOS_START = "2026-01-01"
OOS_END   = "2026-03-15"

TIMEFRAME = "1h"  # hourly bars — captures all ICT killzones

# Instruments: yfinance ticker → friendly name
INSTRUMENTS = {
    "QQQ": "QQQ",       # NASDAQ-100 ETF
    "BTC": "BTC-USD",   # Bitcoin/USD
}

# Evaluation guards
MIN_TRADES    = 20    # fewer trades = insufficient sample, discard
MAX_SHARPE    = 8.0   # cap suspiciously high Sharpe (curve-fitting flag)

# IC Markets realistic commission model
# NAS100 CFD raw: ~0.3pt spread + small commission ≈ 0.08% round-trip
# BTCUSD CFD:    ~$5-10 spread on ~$80k = ~0.01% but with wider swings
COMMISSION = {
    "QQQ": 0.0008,   # 0.08% round-trip (realistic for NAS100 CFD)
    "BTC": 0.0010,   # 0.10% round-trip (realistic for BTCUSD CFD)
}

EASTERN = pytz.timezone("US/Eastern")

# ============================================================
# DATA — download and cache
# ============================================================

def download_data(instrument: str) -> pd.DataFrame:
    """
    Download OHLCV data for instrument ('QQQ' or 'BTC') and cache to parquet.
    Returns a DataFrame with DatetimeIndex in US/Eastern timezone.
    Columns: Open, High, Low, Close, Volume
    """
    assert instrument in INSTRUMENTS, f"Unknown instrument: {instrument}. Use 'QQQ' or 'BTC'."

    cache_path = CACHE_DIR / f"{instrument}_1h_IS.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        print(f"[market] Loaded {instrument} from cache: {len(df)} bars ({IS_START} → {IS_END})")
        return df

    print(f"[market] Downloading {instrument} ({IS_START} → {IS_END}, {TIMEFRAME}) ...")
    yf_ticker = INSTRUMENTS[instrument]

    raw = yf.download(
        yf_ticker,
        start=IS_START,
        end=IS_END,
        interval=TIMEFRAME,
        progress=False,
        auto_adjust=True,
    )

    if raw.empty:
        raise ValueError(f"No data returned from yfinance for {yf_ticker}. Check your internet connection.")

    # Flatten MultiIndex columns if present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df.dropna(how="any")

    # Normalize timezone to US/Eastern
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(EASTERN)

    # For QQQ: restrict to regular market hours (9:30 AM – 4:00 PM ET)
    if instrument == "QQQ":
        df = df.between_time("09:30", "16:00")

    if len(df) == 0:
        raise ValueError(f"DataFrame empty after filtering for {instrument}.")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    print(f"[market] Cached {instrument}: {len(df)} bars → {cache_path}")
    return df


def download_oos_data(instrument: str) -> pd.DataFrame:
    """
    Download out-of-sample data. Only used by meta_agent, never by research agents.
    """
    yf_ticker = INSTRUMENTS[instrument]
    raw = yf.download(
        yf_ticker,
        start=OOS_START,
        end=OOS_END,
        interval=TIMEFRAME,
        progress=False,
        auto_adjust=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]
    df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(EASTERN)
    if instrument == "QQQ":
        df = df.between_time("09:30", "16:00")
    return df


# ============================================================
# ICT UTILITIES — vectorized, no look-ahead
# ============================================================

def killzone_mask(df: pd.DataFrame) -> pd.Series:
    """
    Returns boolean Series: True when bar falls within an ICT killzone.

    ICT Killzones (US Eastern Time):
      Asian Open:   8:00 PM – 12:00 AM  (BTC-relevant)
      London Open:  2:00 AM –  5:00 AM  (BTC + pre-market)
      NY Open:      9:30 AM – 11:30 AM  ← primary for QQQ
      NY Lunch:    12:00 PM –  1:00 PM
      NY Close:     3:00 PM –  4:00 PM

    Data flow: df.index (ET) → hour/minute → boolean mask
    No future data accessed. Safe for backtesting.
    """
    h = df.index.hour + df.index.minute / 60.0

    asian    = (h >= 20.0) | (h < 0.5)        # 8 PM – midnight
    london   = (h >= 2.0)  & (h < 5.0)        # 2 AM – 5 AM
    ny_open  = (h >= 9.5)  & (h < 11.5)       # 9:30 AM – 11:30 AM
    ny_lunch = (h >= 12.0) & (h < 13.0)       # 12 PM – 1 PM
    ny_close = (h >= 15.0) & (h < 16.0)       # 3 PM – 4 PM

    mask = asian | london | ny_open | ny_lunch | ny_close
    return pd.Series(mask, index=df.index, name="killzone", dtype=bool)


def market_structure(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.Series:
    """
    Returns trend series: 1 = bullish, -1 = bearish.
    Uses EMA crossover on Close. Agent may replace with swing-based structure.

    No look-ahead: EMA uses only past data by definition (pandas ewm).
    """
    close = df["Close"]
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()

    trend = pd.Series(np.where(fast_ema > slow_ema, 1, -1), index=df.index, name="trend")
    return trend


def swing_highs(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    """
    Returns Series of swing high prices (NaN elsewhere).
    A swing high is a bar whose High is the highest in the surrounding lookback window.
    Only uses past + current data (rolling max of past lookback bars).
    """
    high = df["High"]
    rolling_max = high.rolling(window=lookback * 2 + 1, center=True, min_periods=lookback).max()
    sh = high.where(high == rolling_max)
    return sh


def swing_lows(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    """
    Returns Series of swing low prices (NaN elsewhere).
    """
    low = df["Low"]
    rolling_min = low.rolling(window=lookback * 2 + 1, center=True, min_periods=lookback).min()
    sl = low.where(low == rolling_min)
    return sl


def ote_levels(swing_high: float, swing_low: float, direction: str) -> tuple[float, float]:
    """
    Returns (ote_low, ote_high) — the Optimal Trade Entry zone.
    ICT OTE: 61.8% – 79% Fibonacci retracement.

    direction: 'long'  → looking for pullback into discount (below 50%)
               'short' → looking for pullback into premium (above 50%)
    """
    rng = swing_high - swing_low
    if direction == "long":
        ote_low  = swing_high - 0.786 * rng   # 78.6% retrace
        ote_high = swing_high - 0.618 * rng   # 61.8% retrace
    else:
        ote_low  = swing_low  + 0.618 * rng
        ote_high = swing_low  + 0.786 * rng
    return ote_low, ote_high


# ============================================================
# EVALUATION — the single source of truth for all experiments
# ============================================================

def evaluate(strategy_cls, instrument: str = "QQQ") -> dict:
    """
    Run a full in-sample backtest and return standardized metrics.

    Returns dict with keys:
      sharpe, max_dd_pct, win_rate, num_trades, profit_factor,
      return_pct, status

    Status values:
      ok                   — valid experiment
      crash                — strategy raised an exception
      insufficient_trades  — fewer than MIN_TRADES (invalid sample)
    """
    df = download_data(instrument)
    commission = COMMISSION.get(instrument, 0.001)

    try:
        bt = Backtest(
            df,
            strategy_cls,
            cash=100_000,
            commission=commission,
            exclusive_orders=True,
            trade_on_close=False,
        )
        stats = bt.run()
    except Exception as exc:
        return {
            "sharpe": 0.0, "max_dd_pct": 0.0, "win_rate": 0.0,
            "num_trades": 0, "profit_factor": 0.0, "return_pct": 0.0,
            "status": "crash", "error": str(exc),
        }

    num_trades = int(stats.get("# Trades", 0))

    if num_trades < MIN_TRADES:
        return {
            "sharpe": 0.0, "max_dd_pct": 0.0, "win_rate": 0.0,
            "num_trades": num_trades, "profit_factor": 0.0, "return_pct": 0.0,
            "status": "insufficient_trades",
        }

    sharpe = float(stats.get("Sharpe Ratio", 0.0) or 0.0)
    if np.isnan(sharpe) or np.isinf(sharpe):
        sharpe = 0.0
    sharpe = min(sharpe, MAX_SHARPE)

    profit_factor = float(stats.get("Profit Factor", 0.0) or 0.0)
    if np.isnan(profit_factor) or np.isinf(profit_factor):
        profit_factor = 0.0

    return {
        "sharpe":        round(sharpe, 6),
        "max_dd_pct":    round(abs(float(stats.get("Max. Drawdown [%]", 0.0))), 4),
        "win_rate":      round(float(stats.get("Win Rate [%]", 0.0)), 4),
        "num_trades":    num_trades,
        "profit_factor": round(profit_factor, 4),
        "return_pct":    round(float(stats.get("Return [%]", 0.0)), 4),
        "status":        "ok",
    }


def print_metrics(metrics: dict, instrument: str) -> None:
    """Print metrics in a parseable format (for orchestrator to grep)."""
    print(f"---")
    print(f"instrument:      {instrument}")
    print(f"sharpe:          {metrics['sharpe']:.6f}")
    print(f"max_dd_pct:      {metrics['max_dd_pct']:.4f}")
    print(f"win_rate:        {metrics['win_rate']:.4f}")
    print(f"num_trades:      {metrics['num_trades']}")
    print(f"profit_factor:   {metrics['profit_factor']:.4f}")
    print(f"return_pct:      {metrics['return_pct']:.4f}")
    print(f"status:          {metrics['status']}")
    if "error" in metrics:
        print(f"error:           {metrics['error']}")


# ============================================================
# DATA PREPARATION — run once before first experiment
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("ICT Autoresearch — Data Preparation")
    print("=" * 60)
    for inst in ["QQQ", "BTC"]:
        try:
            df = download_data(inst)
            kz = killzone_mask(df)
            ms = market_structure(df)
            pct_in_kz = kz.sum() / len(kz) * 100
            print(f"\n{inst}: {len(df)} bars | killzone coverage: {pct_in_kz:.1f}% | trend range: {ms.min()} to {ms.max()}")
            print(f"  Date range: {df.index[0]} → {df.index[-1]}")
            print(f"  Price range: ${df['Close'].min():.2f} – ${df['Close'].max():.2f}")
        except Exception as e:
            print(f"ERROR downloading {inst}: {e}")
            sys.exit(1)
    print("\n[market] Data preparation complete. Ready for experiments.")
