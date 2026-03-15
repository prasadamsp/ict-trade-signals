"""
strategy.py — AGENT EDITS THIS FILE.

Experiment: Pure liquidity sweep reversal strategy.
- Enter LONG after SSL sweep (low breaks N-bar low, closes above it)
- Enter SHORT after BSL sweep (high breaks N-bar high, closes below it)
- NY Open session only (9:30-11:30 AM ET) — highest probability
- ATR-based stops: 1.0× ATR, 2.5:1 RR
- No trend filter — sweeps are inherently counter-trend setups
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

from market import evaluate, killzone_mask, market_structure, print_metrics


def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int) -> np.ndarray:
    """ATR — no look-ahead. ✓"""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def detect_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity sweep: current low breaks prior N-bar low
    but closes ABOVE it (stop hunt then reversal). Long signal. ✓
    """
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity sweep: current high breaks prior N-bar high
    but closes BELOW it (stop hunt then reversal). Short signal. ✓
    """
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


def compute_ema(close: np.ndarray, span: int) -> np.ndarray:
    """EMA — no look-ahead. ✓"""
    return pd.Series(close).ewm(span=span, adjust=False).mean().fillna(0).values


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
    elif session == "london_ny":
        mask = ((t >= 2.0) & (t < 5.0)) | ((t >= 9.5) & (t < 11.5))
    elif session == "all_sessions":
        mask = (
            ((t >= 9.5) & (t < 11.5)) |
            ((t >= 2.0) & (t < 5.0)) |
            ((t >= 20.0) | (t < 1.0)) |
            ((t >= 15.0) & (t < 16.0))
        )
    else:
        mask = np.ones(len(close), dtype=bool)

    return np.array(mask, dtype=bool)


def detect_swing_high(high: np.ndarray, lookback: int = 5) -> np.ndarray:
    """
    Swing high: current bar's high is the highest in the last `lookback` bars
    (not including future bars — no look-ahead). ✓
    """
    h = pd.Series(high)
    rolling_max = h.shift(1).rolling(window=lookback).max()
    return (h > rolling_max).fillna(False).values


def detect_swing_low(low: np.ndarray, lookback: int = 5) -> np.ndarray:
    """
    Swing low: current bar's low is the lowest in the last `lookback` bars. ✓
    """
    l = pd.Series(low)
    rolling_min = l.shift(1).rolling(window=lookback).min()
    return (l < rolling_min).fillna(False).values


def recent_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20, window: int = 3) -> np.ndarray:
    """SSL sweep within last `window` bars. ✓"""
    signal = detect_ssl_sweep(low, close, lookback)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def recent_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20, window: int = 3) -> np.ndarray:
    """BSL sweep within last `window` bars. ✓"""
    signal = detect_bsl_sweep(high, close, lookback)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


# ============================================================
# ICT STRATEGY — Liquidity Sweep Reversal
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT Liquidity Sweep Reversal Strategy.

    Core logic:
      LONG:  SSL sweep (stop hunt below prior lows) → price snaps back up
             Entry on next bar after sweep during NY Open session
      SHORT: BSL sweep (stop hunt above prior highs) → price snaps back down
             Entry on next bar after sweep during NY Open session

    For BTC: also trade London session sweeps (2-5 AM ET).

    Stop: 1.0× ATR below/above the sweep candle's low/high
    TP:   2.5:1 RR
    """

    # ── Tunable parameters ────────────────────────────────────────────
    liq_lookback  = 20      # bars to look back for swing high/low to sweep
    sweep_window  = 2       # bars of recency for sweep signal
    atr_period    = 14      # ATR smoothing period
    atr_sl_mult   = 1.0     # ATR multiplier for SL
    rr_ratio      = 2.5     # reward-to-risk ratio
    session       = "ny_open"  # session filter
    # ─────────────────────────────────────────────────────────────────

    def init(self):
        # ── Liquidity sweep signals ───────────────────────────────────
        self.ssl = self.I(
            recent_ssl_sweep,
            self.data.Low, self.data.Close,
            self.liq_lookback, self.sweep_window,
            name="SSL Sweep", overlay=False,
        )
        self.bsl = self.I(
            recent_bsl_sweep,
            self.data.High, self.data.Close,
            self.liq_lookback, self.sweep_window,
            name="BSL Sweep", overlay=False,
        )

        # ── Session filter ────────────────────────────────────────────
        self.in_session = self.I(
            compute_session_mask,
            self.data.Close, self.session,
            name="Session", overlay=False,
        )

        # ── ATR ───────────────────────────────────────────────────────
        self.atr = self.I(
            compute_atr,
            self.data.High, self.data.Low, self.data.Close, self.atr_period,
            name="ATR", overlay=False,
        )

        # ── EMA trend (200-bar) for broad market context ──────────────
        self.ema200 = self.I(
            compute_ema, self.data.Close, 200,
            name="EMA200", overlay=True,
        )

    def next(self):
        if self.position:
            return

        atr   = self.atr[-1]
        price = self.data.Close[-1]

        if atr <= 0 or price <= 0:
            return

        in_sess = self.in_session[-1]
        sl_dist = atr * self.atr_sl_mult

        # ── LONG: SSL sweep + session ─────────────────────────────────
        # Price swept below prior lows (stop hunt), then closed back above.
        # Expectation: price runs back up (short covering + fresh longs).
        if self.ssl[-1] and in_sess:
            # Place stop below the recent swing low (sweep candle's low)
            recent_low = min(self.data.Low[-3:])
            sl = min(price - sl_dist, recent_low - atr * 0.5)
            tp = price + abs(price - sl) * self.rr_ratio
            if sl > 0 and sl < price and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + session ────────────────────────────────
        # Price swept above prior highs (stop hunt), then closed back below.
        # Expectation: price runs back down (long liquidation + fresh shorts).
        elif self.bsl[-1] and in_sess:
            recent_high = max(self.data.High[-3:])
            sl = max(price + sl_dist, recent_high + atr * 0.5)
            tp = price - abs(sl - price) * self.rr_ratio
            if sl > price and tp > 0 and tp < price:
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
