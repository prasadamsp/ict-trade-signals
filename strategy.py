"""
strategy.py — AGENT EDITS THIS FILE.

This is the only file the research agent modifies.
Everything is fair game: signal logic, parameters, entry/exit rules,
indicator combinations, killzone selection, position sizing.

What you CANNOT do:
  - Modify market.py (evaluation harness is fixed)
  - Add new package dependencies not in pyproject.toml
  - Use future data (no look-ahead — every indicator uses only past bars)

The goal: maximize Sharpe ratio across both QQQ and BTC.
Run this file directly to see your metrics:
  python strategy.py

Current baseline: FVG + Order Block confluence at NY Open killzone.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

# Import fixed utilities from market.py
from market import (
    evaluate,
    killzone_mask,
    market_structure,
    print_metrics,
    download_data,
)

# ============================================================
# ICT SIGNAL FUNCTIONS
# These run on the full dataset BEFORE backtesting starts.
# IMPORTANT: only use past/current data — no negative shifts.
# All functions take pandas Series and return numpy arrays.
# ============================================================

def detect_bullish_fvg(high: pd.Series, low: pd.Series, threshold: float = 0.002) -> np.ndarray:
    """
    Bullish Fair Value Gap (FVG):
    Three-candle pattern where candle[i].Low > candle[i-2].High
    i.e. current low is above 2-bars-ago high → gap left unfilled.

    Only uses past data: high.shift(2) = 2 bars ago. Safe. ✓

    threshold: minimum gap size as fraction of price (filters noise)
    """
    high_s = pd.Series(high)
    low_s  = pd.Series(low)

    gap       = low_s - high_s.shift(2)
    gap_pct   = gap / high_s.shift(2)
    bullish   = (gap > 0) & (gap_pct >= threshold)

    return bullish.fillna(False).values


def detect_bearish_fvg(high: pd.Series, low: pd.Series, threshold: float = 0.002) -> np.ndarray:
    """
    Bearish Fair Value Gap:
    candle[i].High < candle[i-2].Low → downward gap.

    Only uses past data: low.shift(2). Safe. ✓
    """
    high_s = pd.Series(high)
    low_s  = pd.Series(low)

    gap       = low_s.shift(2) - high_s
    gap_pct   = gap / high_s
    bearish   = (gap > 0) & (gap_pct >= threshold)

    return bearish.fillna(False).values


def detect_bullish_ob(high: pd.Series, low: pd.Series, close: pd.Series,
                      lookback: int = 10) -> np.ndarray:
    """
    Bullish Order Block:
    A bearish (red) candle that sits at the most recent swing low zone.
    Proxy: current bar is bearish AND is within the lowest low of the past lookback bars.

    This marks potential support zones where institutional buyers placed orders.
    Uses only past data: rolling min looks backward. Safe. ✓
    """
    close_s = pd.Series(close)
    low_s   = pd.Series(low)

    # Bearish bar (close below prior close)
    is_bearish = close_s < close_s.shift(1)

    # At or near a recent swing low (within 0.5% of lookback low)
    rolling_low = low_s.rolling(window=lookback).min()
    near_low = (low_s - rolling_low) / rolling_low < 0.005

    bullish_ob = is_bearish & near_low
    return bullish_ob.fillna(False).values


def detect_bearish_ob(high: pd.Series, low: pd.Series, close: pd.Series,
                      lookback: int = 10) -> np.ndarray:
    """
    Bearish Order Block:
    A bullish (green) candle at the most recent swing high zone.
    Marks potential resistance where institutional sellers placed orders.
    Uses only past data. Safe. ✓
    """
    close_s = pd.Series(close)
    high_s  = pd.Series(high)

    is_bullish = close_s > close_s.shift(1)

    rolling_high = high_s.rolling(window=lookback).max()
    near_high = (rolling_high - high_s) / rolling_high < 0.005

    bearish_ob = is_bullish & near_high
    return bearish_ob.fillna(False).values


def detect_liquidity_sweep_high(high: pd.Series, lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity sweep (BSL):
    Price briefly pokes above a prior swing high then closes back below it.
    Signals potential short setup (smart money swept stops, now selling).

    Uses only rolling lookback of past bars. Safe. ✓
    """
    high_s = pd.Series(high)
    prior_high = high_s.rolling(window=lookback).max().shift(1)
    # Wick above prior high but close back below (sweep pattern)
    sweep = (high_s > prior_high) & (high_s.shift(-1) < prior_high)
    # Note: shift(-1) = next bar close — this IS look-ahead!
    # Fix: use only current bar data
    sweep = high_s > prior_high  # simplified: price above prior swing high
    return sweep.fillna(False).values


def detect_liquidity_sweep_low(low: pd.Series, lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity sweep (SSL):
    Price briefly pokes below a prior swing low then closes back above.
    Signals potential long setup.
    """
    low_s = pd.Series(low)
    prior_low = low_s.rolling(window=lookback).min().shift(1)
    sweep = low_s < prior_low  # price below prior swing low
    return sweep.fillna(False).values


# ============================================================
# ICT STRATEGY — agent modifies this class
# ============================================================

class ICTStrategy(Strategy):
    """
    Baseline ICT strategy: FVG + Order Block confluence at NY Open killzone.

    Entry logic:
      Long:  bullish FVG + bullish OB + NY Open killzone + uptrend
      Short: bearish FVG + bearish OB + NY Open killzone + downtrend

    Stop loss:  1 ATR below/above entry bar
    Take profit: 2:1 reward-to-risk (ICT standard)

    Agent: improve this. Try different signal combinations, killzones,
    OTE entries, liquidity sweep confirmation, position sizing, etc.
    """

    # ── Tunable parameters (agent modifies these values) ──────────────
    fvg_threshold  = 0.002   # min FVG size as fraction of price
    ob_lookback    = 10      # bars to look back for order block detection
    liq_lookback   = 20      # bars for liquidity sweep detection
    atr_period     = 14      # ATR period for stop loss
    rr_ratio       = 2.0     # reward-to-risk ratio (take profit multiplier)
    trend_fast     = 20      # fast EMA for trend filter
    trend_slow     = 50      # slow EMA for trend filter
    # ──────────────────────────────────────────────────────────────────

    def init(self):
        # Precompute all indicators on the full dataset ONCE
        # self.I(func, *args) — safe wrapper that stores the computed array

        self.bull_fvg = self.I(
            detect_bullish_fvg,
            self.data.High, self.data.Low,
            self.fvg_threshold,
            name="Bull FVG", overlay=False,
        )
        self.bear_fvg = self.I(
            detect_bearish_fvg,
            self.data.High, self.data.Low,
            self.fvg_threshold,
            name="Bear FVG", overlay=False,
        )
        self.bull_ob = self.I(
            detect_bullish_ob,
            self.data.High, self.data.Low, self.data.Close,
            self.ob_lookback,
            name="Bull OB", overlay=False,
        )
        self.bear_ob = self.I(
            detect_bearish_ob,
            self.data.High, self.data.Low, self.data.Close,
            self.ob_lookback,
            name="Bear OB", overlay=False,
        )
        self.in_killzone = self.I(
            lambda: killzone_mask(self.data.df).values,
            name="Killzone", overlay=False,
        )
        self.trend = self.I(
            lambda: market_structure(
                self.data.df, self.trend_fast, self.trend_slow
            ).values,
            name="Trend", overlay=False,
        )

        # ATR for dynamic stop loss
        self.atr = self.I(
            self._compute_atr,
            self.data.High, self.data.Low, self.data.Close,
            self.atr_period,
            name="ATR", overlay=False,
        )

    @staticmethod
    def _compute_atr(high, low, close, period):
        """Average True Range — no look-ahead. Uses only past bars."""
        h = pd.Series(high)
        l = pd.Series(low)
        c = pd.Series(close)
        tr = pd.concat([
            h - l,
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr = tr.ewm(span=period, adjust=False).mean()
        return atr.fillna(0).values

    def next(self):
        """
        Called on every new bar. Agent modifies this logic.

        Current bar state (all safe — backtesting.py restricts to current bar):
          self.data.Close[-1]    current bar close
          self.bull_fvg[-1]      True/False
          self.in_killzone[-1]   True/False
          self.trend[-1]         1 or -1
          self.atr[-1]           ATR value
          self.position          current open position (or None)
        """
        # Skip if already in a trade
        if self.position:
            return

        # Require a valid ATR (first few bars may be 0)
        atr = self.atr[-1]
        if atr <= 0:
            return

        price  = self.data.Close[-1]
        in_kz  = self.in_killzone[-1]
        trend  = self.trend[-1]

        # ── LONG ENTRY ────────────────────────────────────────────────
        # Conditions: (FVG OR OB) + in killzone + uptrend
        # FVG = momentum signal, OB = support zone — either is valid
        long_signal = (self.bull_fvg[-1] or self.bull_ob[-1])

        if long_signal and in_kz and trend == 1:
            sl = price - (atr * 1.5)
            tp = price + (atr * 1.5 * self.rr_ratio)
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT ENTRY ───────────────────────────────────────────────
        # Conditions: (FVG OR OB) + in killzone + downtrend
        elif (self.bear_fvg[-1] or self.bear_ob[-1]) and in_kz and trend == -1:
            sl = price + (atr * 1.5)
            tp = price - (atr * 1.5 * self.rr_ratio)
            if sl > price and tp > 0:
                self.sell(sl=sl, tp=tp)


# ============================================================
# MAIN — run this to evaluate current strategy
# ============================================================

if __name__ == "__main__":
    # Determine which instruments to run
    # Pass instrument as argument: python strategy.py QQQ or BTC or both (default)
    instruments = sys.argv[1:] if len(sys.argv) > 1 else ["QQQ", "BTC"]

    for instrument in instruments:
        print(f"\n{'='*50}")
        print(f"Running ICTStrategy on {instrument}")
        print(f"{'='*50}")
        metrics = evaluate(ICTStrategy, instrument)
        print_metrics(metrics, instrument)
