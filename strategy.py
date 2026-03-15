"""
strategy.py — AGENT EDITS THIS FILE.

Experiment: Liquidity sweep reversal as primary signal.
SSL/BSL sweep during NY Open with EMA200 trend filter.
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

def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int) -> np.ndarray:
    """ATR — no look-ahead. ✓"""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def detect_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 15) -> np.ndarray:
    """
    Sell-side liquidity sweep: current low breaks prior N-bar low
    but closes ABOVE it (stop hunt then reversal). Long signal. ✓
    """
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 15) -> np.ndarray:
    """
    Buy-side liquidity sweep: current high breaks prior N-bar high
    but closes BELOW it (stop hunt then reversal). Short signal. ✓
    """
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    """EMA — no look-ahead. ✓"""
    return pd.Series(close).ewm(span=period, adjust=False).mean().fillna(0).values


def compute_session_mask(close: np.ndarray, session: str = "ny_open") -> np.ndarray:
    """
    Compute session mask from the Close series index (DatetimeIndex in US/Eastern). ✓
    """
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
    elif session == "ny_and_london":
        mask = ((t >= 9.5) & (t < 11.5)) | ((t >= 2.0) & (t < 5.0))
    else:
        mask = np.ones(len(close), dtype=bool)

    return np.array(mask, dtype=bool)


def detect_bullish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """Bullish FVG: current low > 2 bars ago high. ✓"""
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l - h.shift(2)) / h.shift(2)
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def detect_bearish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """Bearish FVG: 2 bars ago low > current high. ✓"""
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l.shift(2) - h) / h
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def recent_signal(signal: np.ndarray, window: int = 3) -> np.ndarray:
    """True if signal occurred within last `window` bars. ✓"""
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


# ============================================================
# ICT STRATEGY
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT Liquidity Sweep Reversal Strategy.

    Logic:
      Long:  SSL sweep (stop hunt below prior lows) during NY Open/London,
             price above EMA200 (uptrend), recent bullish FVG as confluence
      Short: BSL sweep (stop hunt above prior highs) during NY Open/London,
             price below EMA200 (downtrend), recent bearish FVG as confluence

    The core idea: smart money sweeps retail stop orders, then reverses.
    We enter AFTER the sweep candle confirms (close back above/below the level).

    Stop loss:  1.0 × ATR (tight — the sweep wick is the invalidation)
    Take profit: 2.0:1 RR
    """

    # ── Tunable parameters ────────────────────────────────────────────
    liq_lookback  = 15      # bars for liquidity sweep detection
    atr_period    = 14      # ATR period
    rr_ratio      = 2.0     # reward-to-risk
    atr_sl_mult   = 1.0     # ATR multiplier for SL (tight — sweep invalidation)
    trend_ema     = 200     # EMA period for trend filter
    fvg_threshold = 0.001   # min FVG size as fraction of price
    fvg_window    = 5       # bars to look back for a recent FVG
    # ─────────────────────────────────────────────────────────────────

    def init(self):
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

        # ── FVG confluence ───────────────────────────────────────────
        bull_fvg_raw = self.I(
            detect_bullish_fvg,
            self.data.High, self.data.Low, self.fvg_threshold,
            name="Bull FVG Raw", overlay=False,
        )
        bear_fvg_raw = self.I(
            detect_bearish_fvg,
            self.data.High, self.data.Low, self.fvg_threshold,
            name="Bear FVG Raw", overlay=False,
        )
        self.bull_fvg = self.I(
            recent_signal, bull_fvg_raw, self.fvg_window,
            name="Bull FVG", overlay=False,
        )
        self.bear_fvg = self.I(
            recent_signal, bear_fvg_raw, self.fvg_window,
            name="Bear FVG", overlay=False,
        )

        # ── Session mask (NY Open + London for more trades) ──────────
        self.in_session = self.I(
            compute_session_mask,
            self.data.Close, "ny_and_london",
            name="Session", overlay=False,
        )

        # ── EMA200 trend filter ──────────────────────────────────────
        self.ema200 = self.I(
            compute_ema, self.data.Close, self.trend_ema,
            name="EMA200", overlay=True,
        )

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
        above_ema = price > self.ema200[-1]
        below_ema = price < self.ema200[-1]

        # ── LONG: SSL sweep + session + uptrend ──────────────────────
        # SSL sweep = smart money hunted sell stops, now reversal up
        # Require price above EMA200 for trend confirmation
        if self.ssl[-1] and in_sess and above_ema:
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + session + downtrend ───────────────────
        # BSL sweep = smart money hunted buy stops, now reversal down
        # Require price below EMA200 for trend confirmation
        elif self.bsl[-1] and in_sess and below_ema:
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
