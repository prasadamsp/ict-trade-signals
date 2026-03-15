"""
strategy.py — AGENT EDITS THIS FILE.

This is the only file the research agent modifies.
Everything is fair game: signal logic, parameters, entry/exit rules,
indicator combinations, killzone selection, position sizing.

What you CANNOT do:
  - Modify market.py (evaluation harness is fixed)
  - Add new package dependencies not in pyproject.toml
  - Use future data (.shift(-N) with negative N is look-ahead bias)

The goal: maximize Sharpe ratio across QQQ and BTC.
Run:  python strategy.py
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

from market import evaluate, killzone_mask, market_structure, print_metrics

# ============================================================
# ICT SIGNAL FUNCTIONS
# All functions take numpy arrays and return numpy boolean arrays.
# Must use only past/current data (no negative shifts).
# ============================================================

def detect_bullish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """
    Bullish FVG: current low > 2 bars ago high (gap left unfilled).
    Safe: only uses past data via shift(2). ✓
    """
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l - h.shift(2)) / h.shift(2)
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def detect_bearish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """
    Bearish FVG: 2 bars ago low > current high.
    Safe: only uses past data. ✓
    """
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l.shift(2) - h) / h
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def recent_bullish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002, window: int = 5) -> np.ndarray:
    """
    True if a bullish FVG occurred within the last `window` bars.
    Allows entry on the bars AFTER the FVG forms — more realistic. ✓
    """
    signal = detect_bullish_fvg(high, low, threshold)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def recent_bearish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002, window: int = 5) -> np.ndarray:
    """True if a bearish FVG occurred within the last `window` bars."""
    signal = detect_bearish_fvg(high, low, threshold)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def detect_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity sweep: current low breaks prior N-bar low
    but closes ABOVE it (stop hunt then reversal).
    Long signal. ✓
    """
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity sweep: current high breaks prior N-bar high
    but closes BELOW it (stop hunt then reversal).
    Short signal. ✓
    """
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int) -> np.ndarray:
    """ATR — no look-ahead. ✓"""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def compute_session_mask(close: np.ndarray, session: str = "ny_open") -> np.ndarray:
    """
    Compute session mask from the Close series index (DatetimeIndex in US/Eastern).
    Avoids zero-arg lambda issues in backtesting.py. ✓

    session options: ny_open, london, asian, ny_close, all_sessions
    """
    idx = pd.Series(close).index
    if hasattr(idx, 'hour'):
        h = idx.hour
        m = idx.minute
    else:
        # Fallback: all True
        return np.ones(len(close), dtype=bool)

    t = h + m / 60.0  # decimal hour

    if session == "ny_open":
        mask = (t >= 9.5) & (t < 11.5)        # 9:30 AM – 11:30 AM
    elif session == "london":
        mask = (t >= 2.0) & (t < 5.0)         # 2:00 AM – 5:00 AM
    elif session == "asian":
        mask = (t >= 20.0) | (t < 1.0)        # 8:00 PM – 1:00 AM
    elif session == "ny_close":
        mask = (t >= 15.0) & (t < 16.0)       # 3:00 PM – 4:00 PM
    elif session == "all_sessions":
        mask = (
            ((t >= 9.5) & (t < 11.5)) |       # NY Open
            ((t >= 2.0) & (t < 5.0))  |       # London
            ((t >= 20.0) | (t < 1.0)) |       # Asian
            ((t >= 15.0) & (t < 16.0))        # NY Close
        )
    else:
        mask = np.ones(len(close), dtype=bool)

    return np.array(mask, dtype=bool)


# ============================================================
# ICT STRATEGY — agent modifies this class
# ============================================================

class ICTStrategy(Strategy):
    """
    Baseline ICT strategy v2: FVG at killzone with EMA trend filter.

    Logic:
      Long:  recent bullish FVG (last 5 bars) + NY Open killzone + uptrend
      Short: recent bearish FVG (last 5 bars) + NY Open killzone + downtrend

    The "recent FVG" window allows entry a few bars after the FVG forms,
    which is more realistic than requiring FVG and killzone at the exact same bar.

    Stop loss:  1.5 × ATR
    Take profit: 2.0:1 RR
    """

    # ── Tunable parameters ────────────────────────────────────────────
    fvg_threshold = 0.001   # min FVG size as fraction of price
    fvg_window    = 5       # bars to look back for a recent FVG
    liq_lookback  = 20      # bars for liquidity sweep detection
    atr_period    = 14      # ATR period
    rr_ratio      = 2.0     # reward-to-risk
    atr_sl_mult   = 1.5     # ATR multiplier for SL distance
    trend_fast    = 20      # fast EMA for trend
    trend_slow    = 50      # slow EMA for trend
    # ─────────────────────────────────────────────────────────────────

    def init(self):
        # ── FVG signals (with recency window) ────────────────────────
        self.bull_fvg = self.I(
            recent_bullish_fvg,
            self.data.High, self.data.Low,
            self.fvg_threshold, self.fvg_window,
            name="Bull FVG", overlay=False,
        )
        self.bear_fvg = self.I(
            recent_bearish_fvg,
            self.data.High, self.data.Low,
            self.fvg_threshold, self.fvg_window,
            name="Bear FVG", overlay=False,
        )

        # ── Liquidity sweeps ─────────────────────────────────────────
        self.ssl = self.I(
            detect_ssl_sweep,
            self.data.Low, self.data.Close, self.liq_lookback,
            name="SSL Sweep", overlay=False,
        )
        self.bsl = self.I(
            detect_bsl_sweep,
            self.data.High, self.data.Close, self.liq_lookback,
            name="BSL Sweep", overlay=False,
        )

        # ── Session mask — pass Close so the DatetimeIndex is available ──
        self.in_session = self.I(
            compute_session_mask,
            self.data.Close, "ny_open",
            name="Session", overlay=False,
        )

        # ── Trend: EMA crossover ─────────────────────────────────────
        close_s = pd.Series(self.data.Close)
        fast_ema = close_s.ewm(span=self.trend_fast, adjust=False).mean().values
        slow_ema = close_s.ewm(span=self.trend_slow, adjust=False).mean().values

        self.uptrend   = self.I(lambda f, s: (f > s).astype(float),
                                fast_ema, slow_ema, name="Uptrend", overlay=False)
        self.downtrend = self.I(lambda f, s: (f < s).astype(float),
                                fast_ema, slow_ema, name="Downtrend", overlay=False)

        # ── ATR ──────────────────────────────────────────────────────
        self.atr = self.I(
            compute_atr,
            self.data.High, self.data.Low, self.data.Close, self.atr_period,
            name="ATR", overlay=False,
        )

    def next(self):
        if self.position:
            return

        atr = self.atr[-1]
        if atr <= 0:
            return

        price     = self.data.Close[-1]
        in_sess   = self.in_session[-1]
        sl_dist   = atr * self.atr_sl_mult

        # ── LONG: recent bullish FVG + session + uptrend ─────────────
        if self.bull_fvg[-1] and in_sess and self.uptrend[-1]:
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: recent bearish FVG + session + downtrend ──────────
        elif self.bear_fvg[-1] and in_sess and self.downtrend[-1]:
            sl = price + sl_dist
            tp = price - sl_dist * self.rr_ratio
            if sl > price and tp > 0:
                self.sell(sl=sl, tp=tp)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    instruments = sys.argv[1:] if len(sys.argv) > 1 else ["QQQ", "BTC"]

    for instrument in instruments:
        print(f"\n{'='*50}")
        print(f"Running ICTStrategy on {instrument}")
        print(f"{'='*50}")
        metrics = evaluate(ICTStrategy, instrument)
        print_metrics(metrics, instrument)
