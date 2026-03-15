"""
strategy.py — AGENT EDITS THIS FILE.

ICT v3: Liquidity sweep + FVG confluence at NY Open.
Only enter after a liquidity sweep (stop hunt) confirmed by a recent FVG.
Much higher selectivity → better win rate.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

from market import evaluate, killzone_mask, market_structure, print_metrics

# ============================================================
# ICT SIGNAL FUNCTIONS
# ============================================================

def detect_bullish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """Bullish FVG: current low > 2 bars ago high."""
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l - h.shift(2)) / h.shift(2)
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def detect_bearish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """Bearish FVG: 2 bars ago low > current high."""
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l.shift(2) - h) / h
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def recent_bullish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002, window: int = 5) -> np.ndarray:
    """True if a bullish FVG occurred within the last `window` bars."""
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
    Sell-side liquidity sweep: low breaks prior N-bar low but closes above it.
    Bullish reversal signal (stop hunt complete).
    """
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity sweep: high breaks prior N-bar high but closes below it.
    Bearish reversal signal (stop hunt complete).
    """
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


def recent_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20, window: int = 8) -> np.ndarray:
    """True if an SSL sweep occurred within the last `window` bars."""
    signal = detect_ssl_sweep(low, close, lookback)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def recent_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20, window: int = 8) -> np.ndarray:
    """True if a BSL sweep occurred within the last `window` bars."""
    signal = detect_bsl_sweep(high, close, lookback)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int) -> np.ndarray:
    """ATR — no look-ahead."""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    """EMA of close."""
    return pd.Series(close).ewm(span=period, adjust=False).mean().values


def compute_session_mask(close: np.ndarray, session: str = "ny_open") -> np.ndarray:
    """Compute session mask from the Close series index (DatetimeIndex in US/Eastern)."""
    idx = pd.Series(close).index
    if hasattr(idx, 'hour'):
        h = idx.hour
        m = idx.minute
    else:
        return np.ones(len(close), dtype=bool)

    t = h + m / 60.0  # decimal hour

    if session == "ny_open":
        mask = (t >= 9.5) & (t < 11.5)
    elif session == "london":
        mask = (t >= 2.0) & (t < 5.0)
    elif session == "asian":
        mask = (t >= 20.0) | (t < 1.0)
    elif session == "ny_close":
        mask = (t >= 15.0) & (t < 16.0)
    elif session == "all_sessions":
        mask = (
            ((t >= 9.5) & (t < 11.5)) |
            ((t >= 2.0) & (t < 5.0))  |
            ((t >= 20.0) | (t < 1.0)) |
            ((t >= 15.0) & (t < 16.0))
        )
    else:
        mask = np.ones(len(close), dtype=bool)

    return np.array(mask, dtype=bool)


def compute_discount_premium(close: np.ndarray, high: np.ndarray,
                              low: np.ndarray, lookback: int = 50) -> np.ndarray:
    """
    Returns +1 if price is in discount zone (below 50% of recent range) → buy zone.
    Returns -1 if price is in premium zone (above 50%) → sell zone.
    Returns 0 if at midpoint.
    """
    c = pd.Series(close)
    h = pd.Series(high)
    l = pd.Series(low)
    range_high = h.rolling(lookback).max()
    range_low  = l.rolling(lookback).min()
    midpoint   = (range_high + range_low) / 2.0
    result = np.where(c < midpoint, 1.0, np.where(c > midpoint, -1.0, 0.0))
    return pd.Series(result).fillna(0).values


# ============================================================
# ICT STRATEGY
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT v3: Liquidity Sweep + FVG confluence at NY Open killzone.

    Long setup:
      - Recent SSL sweep (stop hunt below prior lows) within last 8 bars
      - Recent bullish FVG within last 5 bars
      - Price in discount zone (below 50% of recent 50-bar range)
      - NY Open session (9:30–11:30 AM ET)
      - Uptrend: EMA50 > EMA200

    Short setup (mirror image):
      - Recent BSL sweep + recent bearish FVG
      - Price in premium zone
      - NY Open session
      - Downtrend: EMA50 < EMA200

    Stop: 1.5 × ATR below/above entry
    Target: 2.5:1 RR (higher reward since entries are more selective)
    """

    # ── Tunable parameters ────────────────────────────────────────────
    fvg_threshold  = 0.001   # min FVG size as fraction of price
    fvg_window     = 6       # bars to look back for a recent FVG
    liq_lookback   = 20      # bars for liquidity sweep detection
    liq_window     = 8       # bars to remember a recent sweep
    atr_period     = 14      # ATR period
    rr_ratio       = 2.5     # reward-to-risk
    atr_sl_mult    = 1.5     # ATR multiplier for SL
    trend_fast     = 50      # fast EMA for trend
    trend_slow     = 200     # slow EMA for trend
    range_lookback = 50      # lookback for discount/premium zone
    # ─────────────────────────────────────────────────────────────────

    def init(self):
        # ── FVG signals ───────────────────────────────────────────────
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

        # ── Liquidity sweeps (with recency window) ────────────────────
        self.ssl = self.I(
            recent_ssl_sweep,
            self.data.Low, self.data.Close,
            self.liq_lookback, self.liq_window,
            name="SSL Sweep", overlay=False,
        )
        self.bsl = self.I(
            recent_bsl_sweep,
            self.data.High, self.data.Close,
            self.liq_lookback, self.liq_window,
            name="BSL Sweep", overlay=False,
        )

        # ── Session mask ──────────────────────────────────────────────
        self.in_session = self.I(
            compute_session_mask,
            self.data.Close, "ny_open",
            name="Session", overlay=False,
        )

        # ── Trend: EMA crossover ──────────────────────────────────────
        fast_ema = compute_ema(self.data.Close, self.trend_fast)
        slow_ema = compute_ema(self.data.Close, self.trend_slow)

        self.uptrend   = self.I(lambda f, s: (f > s).astype(float),
                                fast_ema, slow_ema, name="Uptrend", overlay=False)
        self.downtrend = self.I(lambda f, s: (f < s).astype(float),
                                fast_ema, slow_ema, name="Downtrend", overlay=False)

        # ── Discount / Premium zone ───────────────────────────────────
        self.zone = self.I(
            compute_discount_premium,
            self.data.Close, self.data.High, self.data.Low,
            self.range_lookback,
            name="Zone", overlay=False,
        )

        # ── ATR ───────────────────────────────────────────────────────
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

        # ── LONG: SSL sweep + bullish FVG + discount zone + session + uptrend
        if (self.ssl[-1] and self.bull_fvg[-1] and
                in_sess and self.uptrend[-1] and self.zone[-1] > 0):
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + bearish FVG + premium zone + session + downtrend
        elif (self.bsl[-1] and self.bear_fvg[-1] and
              in_sess and self.downtrend[-1] and self.zone[-1] < 0):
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
