"""
strategy.py — AGENT EDITS THIS FILE.

Experiment: Clean trend-following with EMA crossover + RSI filter.
No complex ICT signals — just directional momentum in NY Open session.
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


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    """EMA — no look-ahead. ✓"""
    return pd.Series(close).ewm(span=period, adjust=False).mean().fillna(0).values


def compute_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """RSI — no look-ahead. ✓"""
    c = pd.Series(close)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50).values


def compute_session_mask(close: np.ndarray, session: str = "ny_open") -> np.ndarray:
    """Session mask from DatetimeIndex. ✓"""
    idx = pd.Series(close).index
    if hasattr(idx, 'hour'):
        h = idx.hour
        m = idx.minute
    else:
        return np.ones(len(close), dtype=bool)

    t = h + m / 60.0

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


def detect_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """SSL sweep: low breaks N-bar low but closes above it. Long signal. ✓"""
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """BSL sweep: high breaks N-bar high but closes below it. Short signal. ✓"""
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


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


def recent_fvg(high: np.ndarray, low: np.ndarray,
               direction: str = "bull",
               threshold: float = 0.001,
               window: int = 8) -> np.ndarray:
    """Recent FVG within window bars. ✓"""
    if direction == "bull":
        signal = detect_bullish_fvg(high, low, threshold)
    else:
        signal = detect_bearish_fvg(high, low, threshold)
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


# ============================================================
# ICT STRATEGY
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT Strategy v3: Liquidity sweep + FVG confluence at NY Open.

    The core insight: enter only when we have BOTH a liquidity sweep
    (confirming smart money has hunted stops) AND a recent FVG
    (confirming imbalance), during NY Open session.

    The trend filter uses a 100-period EMA to ensure we're on the
    right side of the macro trend.

    Stop loss:  1.5 × ATR below/above entry
    Take profit: 3.0:1 RR (selective but higher reward)
    """

    # ── Tunable parameters ─────────────────────────────────────────
    atr_period    = 14      # ATR smoothing
    atr_sl_mult   = 1.5     # SL distance = ATR × this
    rr_ratio      = 3.0     # reward:risk
    trend_ema     = 100     # macro trend EMA period
    fvg_threshold = 0.001   # min FVG size
    fvg_window    = 8       # bars to look back for recent FVG
    liq_lookback  = 20      # bars for liquidity sweep
    rsi_period    = 14      # RSI period
    # ───────────────────────────────────────────────────────────────

    def init(self):
        # ── ATR ────────────────────────────────────────────────────
        self.atr = self.I(
            compute_atr,
            self.data.High, self.data.Low, self.data.Close, self.atr_period,
            name="ATR", overlay=False,
        )

        # ── Macro trend EMA ────────────────────────────────────────
        self.ema_trend = self.I(
            compute_ema,
            self.data.Close, self.trend_ema,
            name="EMA_trend", overlay=True,
        )

        # ── RSI ────────────────────────────────────────────────────
        self.rsi = self.I(
            compute_rsi,
            self.data.Close, self.rsi_period,
            name="RSI", overlay=False,
        )

        # ── Liquidity sweeps ───────────────────────────────────────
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

        # ── Recent FVG ─────────────────────────────────────────────
        self.bull_fvg = self.I(
            recent_fvg,
            self.data.High, self.data.Low, "bull",
            self.fvg_threshold, self.fvg_window,
            name="Bull_FVG", overlay=False,
        )
        self.bear_fvg = self.I(
            recent_fvg,
            self.data.High, self.data.Low, "bear",
            self.fvg_threshold, self.fvg_window,
            name="Bear_FVG", overlay=False,
        )

        # ── Session mask ───────────────────────────────────────────
        self.in_session = self.I(
            compute_session_mask,
            self.data.Close, "ny_open",
            name="Session", overlay=False,
        )

    def next(self):
        if self.position:
            return

        atr = self.atr[-1]
        if atr <= 0:
            return

        price      = self.data.Close[-1]
        in_sess    = self.in_session[-1]
        sl_dist    = atr * self.atr_sl_mult
        above_ema  = price > self.ema_trend[-1]
        below_ema  = price < self.ema_trend[-1]
        rsi        = self.rsi[-1]

        if not in_sess:
            return

        # ── LONG: SSL sweep + bullish FVG + above macro EMA + RSI > 45
        if (self.ssl[-1] and self.bull_fvg[-1]
                and above_ema and rsi > 45):
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + bearish FVG + below macro EMA + RSI < 55
        elif (self.bsl[-1] and self.bear_fvg[-1]
              and below_ema and rsi < 55):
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
