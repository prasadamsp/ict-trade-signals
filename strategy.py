"""
strategy.py — AGENT EDITS THIS FILE.

ICT v3: Liquidity sweep as primary signal + FVG confirmation + EMA trend filter.
Logic: SSL sweep (long) or BSL sweep (short) during NY Open + trend alignment.
Stop: ATR-based. Target: 2:1 RR.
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
                        threshold: float = 0.001) -> np.ndarray:
    """Bullish FVG: current low > 2 bars ago high."""
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l - h.shift(2)) / h.shift(2)
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def detect_bearish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.001) -> np.ndarray:
    """Bearish FVG: 2 bars ago low > current high."""
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l.shift(2) - h) / h
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def recent_signal(signal: np.ndarray, window: int = 3) -> np.ndarray:
    """True if signal fired within last `window` bars."""
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def detect_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity sweep: wick below prior N-bar low, close above it.
    Strong bullish reversal signal.
    """
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity sweep: wick above prior N-bar high, close below it.
    Strong bearish reversal signal.
    """
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int = 14) -> np.ndarray:
    """ATR — no look-ahead."""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def compute_ema(close: np.ndarray, span: int) -> np.ndarray:
    """EMA — no look-ahead."""
    return pd.Series(close).ewm(span=span, adjust=False).mean().values


def compute_ny_session(close: np.ndarray) -> np.ndarray:
    """NY Open session mask: 9:30 AM – 11:30 AM ET."""
    idx = pd.Series(close).index
    if not hasattr(idx, 'hour'):
        return np.ones(len(close), dtype=bool)
    t = idx.hour + idx.minute / 60.0
    return np.array((t >= 9.5) & (t < 11.5), dtype=bool)


def compute_london_session(close: np.ndarray) -> np.ndarray:
    """London session mask: 2:00 AM – 5:00 AM ET."""
    idx = pd.Series(close).index
    if not hasattr(idx, 'hour'):
        return np.ones(len(close), dtype=bool)
    t = idx.hour + idx.minute / 60.0
    return np.array((t >= 2.0) & (t < 5.0), dtype=bool)


def compute_swing_high(high: np.ndarray, window: int = 10) -> np.ndarray:
    """Rolling max over window bars (left-looking only)."""
    return pd.Series(high).rolling(window, min_periods=1).max().values


def compute_swing_low(low: np.ndarray, window: int = 10) -> np.ndarray:
    """Rolling min over window bars (left-looking only)."""
    return pd.Series(low).rolling(window, min_periods=1).min().values


# ============================================================
# ICT STRATEGY
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT v3: Primary signal = liquidity sweep (SSL/BSL) during NY Open killzone.
    Secondary confirmation = recent FVG OR trend alignment.
    
    Long:  SSL sweep (bearish wick stops below prior lows, closes up)
           + NY Open killzone
           + price above EMA200 (uptrend) OR recent bullish FVG
    
    Short: BSL sweep (bullish wick stops above prior highs, closes down)
           + NY Open killzone
           + price below EMA200 (downtrend) OR recent bearish FVG

    Stop:  1.5 × ATR below/above entry
    TP:    2.0 × RR
    """

    # Tunable parameters
    liq_lookback  = 15      # bars for SSL/BSL sweep detection
    fvg_threshold = 0.001   # min FVG size
    fvg_window    = 4       # bars to look back for recent FVG
    atr_period    = 14      # ATR period
    rr_ratio      = 2.0     # reward-to-risk
    atr_sl_mult   = 1.5     # ATR multiplier for stop loss
    trend_ema     = 50      # EMA for trend direction

    def init(self):
        # Liquidity sweeps (primary signal)
        self.ssl = self.I(
            detect_ssl_sweep,
            self.data.Low, self.data.Close, self.liq_lookback,
            name="SSL", overlay=False,
        )
        self.bsl = self.I(
            detect_bsl_sweep,
            self.data.High, self.data.Close, self.liq_lookback,
            name="BSL", overlay=False,
        )

        # Recent SSL/BSL (allow entry up to 3 bars after sweep)
        self.recent_ssl = self.I(
            lambda l, c: recent_signal(detect_ssl_sweep(l, c, self.liq_lookback), 3),
            self.data.Low, self.data.Close,
            name="Recent SSL", overlay=False,
        )
        self.recent_bsl = self.I(
            lambda h, c: recent_signal(detect_bsl_sweep(h, c, self.liq_lookback), 3),
            self.data.High, self.data.Close,
            name="Recent BSL", overlay=False,
        )

        # FVG signals (secondary confirmation)
        self.bull_fvg = self.I(
            lambda h, l: recent_signal(detect_bullish_fvg(h, l, self.fvg_threshold), self.fvg_window),
            self.data.High, self.data.Low,
            name="Bull FVG", overlay=False,
        )
        self.bear_fvg = self.I(
            lambda h, l: recent_signal(detect_bearish_fvg(h, l, self.fvg_threshold), self.fvg_window),
            self.data.High, self.data.Low,
            name="Bear FVG", overlay=False,
        )

        # Session masks
        self.ny_session = self.I(
            compute_ny_session,
            self.data.Close,
            name="NY Session", overlay=False,
        )

        # Trend EMA
        ema_vals = compute_ema(self.data.Close, self.trend_ema)
        self.ema = self.I(lambda: ema_vals, name="EMA", overlay=True)

        # ATR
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

        price    = self.data.Close[-1]
        in_ny    = self.ny_session[-1]
        sl_dist  = atr * self.atr_sl_mult
        ema_val  = self.ema[-1]

        uptrend   = price > ema_val
        downtrend = price < ema_val

        # ── LONG: SSL sweep + NY session + (uptrend OR bull FVG) ─────
        if self.recent_ssl[-1] and in_ny and (uptrend or self.bull_fvg[-1]):
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + NY session + (downtrend OR bear FVG) ──
        elif self.recent_bsl[-1] and in_ny and (downtrend or self.bear_fvg[-1]):
            sl = price + sl_dist
            tp = price - sl_dist * self.rr_ratio
            if tp > 0:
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
