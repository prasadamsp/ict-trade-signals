"""
strategy.py — AGENT EDITS THIS FILE.

This is the only file the research agent modifies.
Everything is fair game: signal logic, parameters, entry/exit rules,
indicator combinations, killzone selection, position sizing.

What you CANNOT do:
  - Modify market.py (evaluation harness is fixed)
  - Add new package dependencies not in pyproject.toml
  - Use future data (.shift(-N) with negative N is look-ahead bias)

CRITICAL: Session masks must be precomputed from self.data.df.index in init().
Passing self.data.Close to a function will give a numpy array with no DatetimeIndex.
Always use the pattern:
    idx = self.data.df.index
    mask = make_session_mask(idx, "ny_open")
    self.in_session = self.I(lambda x: x, mask, name="Session")

The goal: maximize Sharpe ratio across QQQ and BTC.
Run:  python strategy.py
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

from market import evaluate, print_metrics

# ============================================================
# SESSION MASK UTILITY
# Must be called with a DatetimeIndex (self.data.df.index), NOT a Close array.
# ============================================================

def make_session_mask(df_index: pd.DatetimeIndex, session: str = "ny_open") -> np.ndarray:
    """
    Build a boolean session mask from a DatetimeIndex (US/Eastern).

    CORRECT usage in init():
        idx = self.data.df.index
        ny_mask = make_session_mask(idx, "ny_open")
        self.in_session = self.I(lambda x: x, ny_mask, name="Session")

    session options:
      ny_open       — 9:30 AM – 11:30 AM ET  (primary for QQQ)
      london        — 2:00 AM – 5:00 AM ET   (good for BTC)
      asian         — 8:00 PM – 1:00 AM ET   (BTC overnight)
      ny_close      — 3:00 PM – 4:00 PM ET
      all_sessions  — all of the above combined
    """
    t = df_index.hour + df_index.minute / 60.0

    if session == "ny_open":
        mask = (t >= 9.5)  & (t < 11.5)
    elif session == "london":
        mask = (t >= 2.0)  & (t < 5.0)
    elif session == "asian":
        mask = (t >= 20.0) | (t < 1.0)
    elif session == "ny_close":
        mask = (t >= 15.0) & (t < 16.0)
    elif session == "all_sessions":
        mask = (
            ((t >= 9.5)  & (t < 11.5)) |   # NY Open
            ((t >= 2.0)  & (t < 5.0))  |   # London
            ((t >= 20.0) | (t < 1.0))  |   # Asian
            ((t >= 15.0) & (t < 16.0))     # NY Close
        )
    else:
        mask = np.ones(len(df_index), dtype=bool)

    return np.array(mask, dtype=bool)


# ============================================================
# ICT SIGNAL FUNCTIONS
# All take numpy arrays, return numpy boolean arrays.
# Use only past data — no negative shifts. ✓
# ============================================================

def detect_bullish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """
    Bullish FVG: current low > 2 bars ago high.
    Three-candle gap — price left an imbalance zone below.
    Safe: shift(2) looks backward. ✓
    """
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l - h.shift(2)) / h.shift(2)
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def detect_bearish_fvg(high: np.ndarray, low: np.ndarray,
                        threshold: float = 0.002) -> np.ndarray:
    """
    Bearish FVG: 2 bars ago low > current high.
    Imbalance zone left above price.
    Safe: shift(2) looks backward. ✓
    """
    h = pd.Series(high)
    l = pd.Series(low)
    gap_pct = (l.shift(2) - h) / h
    return ((gap_pct > 0) & (gap_pct >= threshold)).fillna(False).values


def recent_signal(signal: np.ndarray, window: int = 5) -> np.ndarray:
    """
    True if signal was True in any of the last `window` bars.
    Allows entry a few bars after the signal fires — more realistic.
    """
    return pd.Series(signal.astype(float)).rolling(window, min_periods=1).max().astype(bool).values


def detect_ssl_sweep(low: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity sweep:
    Low breaks N-bar prior low but closes ABOVE it.
    → Smart money swept sell stops, now likely reversing UP.
    Long signal. ✓
    """
    l = pd.Series(low)
    c = pd.Series(close)
    prior_low = l.shift(1).rolling(window=lookback).min()
    return ((l < prior_low) & (c > prior_low)).fillna(False).values


def detect_bsl_sweep(high: np.ndarray, close: np.ndarray,
                     lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity sweep:
    High breaks N-bar prior high but closes BELOW it.
    → Smart money swept buy stops, now likely reversing DOWN.
    Short signal. ✓
    """
    h = pd.Series(high)
    c = pd.Series(close)
    prior_high = h.shift(1).rolling(window=lookback).max()
    return ((h > prior_high) & (c < prior_high)).fillna(False).values


def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int) -> np.ndarray:
    """Average True Range. No look-ahead. ✓"""
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    """Exponential moving average. No look-ahead. ✓"""
    return pd.Series(close).ewm(span=period, adjust=False).mean().fillna(0).values


def compute_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """RSI oscillator. No look-ahead. ✓"""
    c = pd.Series(close)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    return (100 - 100 / (1 + rs)).fillna(50).values


# ============================================================
# ICT STRATEGY — agent modifies this class
# ============================================================

class ICTStrategy(Strategy):
    """
    Baseline ICT strategy: FVG + liquidity sweep at NY Open killzone.

    Long:  recent bullish FVG (within fvg_window bars) +
           in NY Open killzone + price above EMA trend
    Short: recent bearish FVG + NY Open killzone + price below EMA trend

    Stop loss:  1.5 × ATR
    Take profit: 2.0:1 RR

    The NY Open killzone (9:30–11:30 AM ET) is correctly computed from
    the DataFrame DatetimeIndex in init() — NOT from the Close numpy array.
    """

    # ── Tunable parameters (agent modifies these) ─────────────────────
    fvg_threshold = 0.001   # min FVG gap size as fraction of price
    fvg_window    = 5       # bars after FVG to allow entry
    liq_lookback  = 20      # bars for liquidity sweep detection
    atr_period    = 14      # ATR smoothing period
    rr_ratio      = 2.0     # reward-to-risk ratio
    atr_sl_mult   = 1.5     # stop loss = ATR × this
    trend_period  = 50      # EMA period for trend filter
    session       = "ny_open"  # killzone: ny_open, london, asian, all_sessions
    # ─────────────────────────────────────────────────────────────────

    def init(self):
        # ── Session mask (CORRECT pattern: use df.index, not Close array) ──
        idx = self.data.df.index
        _session_mask = make_session_mask(idx, self.session)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        # ── FVG signals with recency window ───────────────────────────
        _bull_fvg_raw = detect_bullish_fvg(self.data.High, self.data.Low, self.fvg_threshold)
        _bear_fvg_raw = detect_bearish_fvg(self.data.High, self.data.Low, self.fvg_threshold)

        self.bull_fvg = self.I(lambda x: x, recent_signal(_bull_fvg_raw, self.fvg_window),
                               name="Bull FVG", overlay=False)
        self.bear_fvg = self.I(lambda x: x, recent_signal(_bear_fvg_raw, self.fvg_window),
                               name="Bear FVG", overlay=False)

        # ── Liquidity sweeps ─────────────────────────────────────────
        self.ssl = self.I(detect_ssl_sweep,
                          self.data.Low, self.data.Close, self.liq_lookback,
                          name="SSL", overlay=False)
        self.bsl = self.I(detect_bsl_sweep,
                          self.data.High, self.data.Close, self.liq_lookback,
                          name="BSL", overlay=False)

        # ── Trend filter ─────────────────────────────────────────────
        self.trend_ema = self.I(compute_ema, self.data.Close, self.trend_period,
                                name="Trend EMA", overlay=True)

        # ── ATR ──────────────────────────────────────────────────────
        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close, self.atr_period,
                          name="ATR", overlay=False)

    def next(self):
        if self.position:
            return

        atr = self.atr[-1]
        if atr <= 0:
            return

        price    = self.data.Close[-1]
        in_sess  = self.in_session[-1]
        sl_dist  = atr * self.atr_sl_mult
        above_ma = price > self.trend_ema[-1]
        below_ma = price < self.trend_ema[-1]

        # ── LONG: bullish FVG + session + uptrend ────────────────────
        if self.bull_fvg[-1] and in_sess and above_ma:
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: bearish FVG + session + downtrend ─────────────────
        elif self.bear_fvg[-1] and in_sess and below_ma:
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
