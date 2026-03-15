"""
strategy.py — AGENT EDITS THIS FILE.

Experiment: Liquidity sweep + FVG+OB confluence + NY Open only
Hypothesis: Requiring SSL/BSL sweep + FVG AND OB (not OR) + strict killzone
            should dramatically improve win rate and Sharpe.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

from market import (
    evaluate,
    killzone_mask,
    market_structure,
    print_metrics,
    download_data,
)

# ============================================================
# ICT SIGNAL FUNCTIONS
# ============================================================

def detect_bullish_fvg(high: pd.Series, low: pd.Series, threshold: float = 0.002) -> np.ndarray:
    """Bullish FVG: candle[i].Low > candle[i-2].High"""
    high_s = pd.Series(high)
    low_s  = pd.Series(low)
    gap      = low_s - high_s.shift(2)
    gap_pct  = gap / high_s.shift(2)
    bullish  = (gap > 0) & (gap_pct >= threshold)
    return bullish.fillna(False).values


def detect_bearish_fvg(high: pd.Series, low: pd.Series, threshold: float = 0.002) -> np.ndarray:
    """Bearish FVG: candle[i].High < candle[i-2].Low"""
    high_s = pd.Series(high)
    low_s  = pd.Series(low)
    gap      = low_s.shift(2) - high_s
    gap_pct  = gap / high_s
    bearish  = (gap > 0) & (gap_pct >= threshold)
    return bearish.fillna(False).values


def detect_bullish_ob(high: pd.Series, low: pd.Series, close: pd.Series,
                      lookback: int = 10) -> np.ndarray:
    """Bullish OB: bearish candle near recent swing low."""
    close_s = pd.Series(close)
    low_s   = pd.Series(low)
    is_bearish  = close_s < close_s.shift(1)
    rolling_low = low_s.rolling(window=lookback).min()
    near_low    = (low_s - rolling_low) / rolling_low < 0.005
    return (is_bearish & near_low).fillna(False).values


def detect_bearish_ob(high: pd.Series, low: pd.Series, close: pd.Series,
                      lookback: int = 10) -> np.ndarray:
    """Bearish OB: bullish candle near recent swing high."""
    close_s = pd.Series(close)
    high_s  = pd.Series(high)
    is_bullish  = close_s > close_s.shift(1)
    rolling_high = high_s.rolling(window=lookback).max()
    near_high    = (rolling_high - high_s) / rolling_high < 0.005
    return (is_bullish & near_high).fillna(False).values


def detect_ssl_sweep(low: pd.Series, close: pd.Series, lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity (SSL) sweep:
    Current bar's low dips below the prior N-bar swing low,
    but closes ABOVE it (wick sweep, rejection candle).
    → Bullish reversal signal (smart money swept sell stops, now buying).
    Uses only past data via shift(1). Safe. ✓
    """
    low_s   = pd.Series(low)
    close_s = pd.Series(close)
    prior_swing_low = low_s.rolling(window=lookback).min().shift(1)
    sweep = (low_s < prior_swing_low) & (close_s > prior_swing_low)
    return sweep.fillna(False).values


def detect_bsl_sweep(high: pd.Series, close: pd.Series, lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity (BSL) sweep:
    Current bar's high pokes above prior N-bar swing high,
    but closes BELOW it (wick sweep, rejection candle).
    → Bearish reversal signal (smart money swept buy stops, now selling).
    Uses only past data via shift(1). Safe. ✓
    """
    high_s  = pd.Series(high)
    close_s = pd.Series(close)
    prior_swing_high = high_s.rolling(window=lookback).max().shift(1)
    sweep = (high_s > prior_swing_high) & (close_s < prior_swing_high)
    return sweep.fillna(False).values


def ny_open_mask(df: pd.DataFrame) -> np.ndarray:
    """
    NY Open killzone: 9:30 AM – 11:30 AM US Eastern.
    Primary high-probability window for QQQ (NAS100).
    """
    eastern = df.index.tz_convert("America/New_York")
    in_ny = (
        (eastern.hour == 9)  & (eastern.minute >= 30) |
        (eastern.hour == 10) |
        (eastern.hour == 11) & (eastern.minute <= 30)
    )
    return in_ny.values


def london_open_mask(df: pd.DataFrame) -> np.ndarray:
    """
    London Open killzone: 2:00 AM – 5:00 AM US Eastern.
    Relevant for BTC.
    """
    eastern = df.index.tz_convert("America/New_York")
    in_london = (eastern.hour >= 2) & (eastern.hour < 5)
    return in_london.values


def combined_killzone_mask(df: pd.DataFrame) -> np.ndarray:
    """NY Open + London Open combined."""
    return (ny_open_mask(df) | london_open_mask(df)).astype(float)


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def trend_filter(close: pd.Series, fast: int = 20, slow: int = 50) -> np.ndarray:
    """
    Trend direction based on EMA crossover + price vs slow EMA.
    Returns 1 (uptrend), -1 (downtrend), 0 (neutral).
    """
    c      = pd.Series(close)
    ema_f  = ema(c, fast)
    ema_s  = ema(c, slow)
    trend  = np.where(
        (ema_f > ema_s) & (c > ema_s),  1,
        np.where(
        (ema_f < ema_s) & (c < ema_s), -1, 0
        )
    )
    return trend


# ============================================================
# ICT STRATEGY
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT strategy v2: Liquidity sweep confirmation + FVG+OB confluence + NY Open.

    Entry logic:
      Long:  SSL sweep (prior low taken out, close above) + bullish FVG
             + in NY/London killzone + uptrend (EMA alignment)
      Short: BSL sweep (prior high taken out, close below) + bearish FVG
             + in NY/London killzone + downtrend

    Stop loss:  1.5 ATR below/above entry candle low/high
    Take profit: 3:1 reward-to-risk
    """

    # ── Tunable parameters ──────────────────────────────────────────
    fvg_threshold  = 0.001   # min FVG size (lowered to catch more signals)
    ob_lookback    = 10      # bars for OB detection
    liq_lookback   = 20      # bars for liquidity sweep detection
    atr_period     = 14      # ATR period
    atr_sl_mult    = 1.5     # ATR multiplier for stop loss
    rr_ratio       = 3.0     # reward-to-risk ratio
    trend_fast     = 20      # fast EMA
    trend_slow     = 50      # slow EMA
    # ────────────────────────────────────────────────────────────────

    def init(self):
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
        self.ssl_sweep = self.I(
            detect_ssl_sweep,
            self.data.Low, self.data.Close,
            self.liq_lookback,
            name="SSL Sweep", overlay=False,
        )
        self.bsl_sweep = self.I(
            detect_bsl_sweep,
            self.data.High, self.data.Close,
            self.liq_lookback,
            name="BSL Sweep", overlay=False,
        )
        # Use combined NY+London killzone
        self.in_killzone = self.I(
            lambda: combined_killzone_mask(self.data.df),
            name="Killzone", overlay=False,
        )
        self.trend = self.I(
            trend_filter,
            self.data.Close,
            self.trend_fast, self.trend_slow,
            name="Trend", overlay=False,
        )
        self.atr = self.I(
            self._compute_atr,
            self.data.High, self.data.Low, self.data.Close,
            self.atr_period,
            name="ATR", overlay=False,
        )

    @staticmethod
    def _compute_atr(high, low, close, period):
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
        if self.position:
            return

        atr = self.atr[-1]
        if atr <= 0:
            return

        price = self.data.Close[-1]
        in_kz = self.in_killzone[-1]
        trend = self.trend[-1]

        if not in_kz:
            return

        # ── LONG: SSL sweep + bullish FVG + uptrend ──────────────────
        # SSL sweep = smart money took out sell stops (below prior low)
        # then closed above = reversal likely
        # FVG = momentum confirmation of the bullish push
        long_signal = self.ssl_sweep[-1] and self.bull_fvg[-1]

        if long_signal and trend == 1:
            sl = price - (atr * self.atr_sl_mult)
            tp = price + (atr * self.atr_sl_mult * self.rr_ratio)
            if sl > 0 and tp > price:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + bearish FVG + downtrend ────────────────
        elif self.bsl_sweep[-1] and self.bear_fvg[-1] and trend == -1:
            sl = price + (atr * self.atr_sl_mult)
            tp = price - (atr * self.atr_sl_mult * self.rr_ratio)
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
