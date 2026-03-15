"""
strategy.py — AGENT EDITS THIS FILE.

ICT strategy: Liquidity Sweep + FVG confluence at NY Open killzone.
Hypothesis: Enter only after SSL/BSL sweep for higher quality entries.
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
    gap     = low_s - high_s.shift(2)
    gap_pct = gap / high_s.shift(2)
    bullish = (gap > 0) & (gap_pct >= threshold)
    return bullish.fillna(False).values


def detect_bearish_fvg(high: pd.Series, low: pd.Series, threshold: float = 0.002) -> np.ndarray:
    """Bearish FVG: candle[i].High < candle[i-2].Low"""
    high_s = pd.Series(high)
    low_s  = pd.Series(low)
    gap     = low_s.shift(2) - high_s
    gap_pct = gap / high_s
    bearish = (gap > 0) & (gap_pct >= threshold)
    return bearish.fillna(False).values


def detect_liquidity_sweep_low(low: pd.Series, close: pd.Series, lookback: int = 20) -> np.ndarray:
    """
    Sell-side liquidity (SSL) sweep:
    Current bar's low dips below the prior lookback-bar low (stop hunt),
    but closes back above it → bullish reversal signal.
    Uses only past data. Safe. ✓
    """
    low_s   = pd.Series(low)
    close_s = pd.Series(close)
    prior_low = low_s.shift(1).rolling(window=lookback).min()
    # Wick below prior low but close above it
    swept   = (low_s < prior_low) & (close_s > prior_low)
    return swept.fillna(False).values


def detect_liquidity_sweep_high(high: pd.Series, close: pd.Series, lookback: int = 20) -> np.ndarray:
    """
    Buy-side liquidity (BSL) sweep:
    Current bar's high pokes above prior lookback-bar high (stop hunt),
    but closes back below it → bearish reversal signal.
    Uses only past data. Safe. ✓
    """
    high_s  = pd.Series(high)
    close_s = pd.Series(close)
    prior_high = high_s.shift(1).rolling(window=lookback).max()
    swept   = (high_s > prior_high) & (close_s < prior_high)
    return swept.fillna(False).values


def compute_atr(high, low, close, period):
    """Average True Range — no look-ahead."""
    h  = pd.Series(high)
    l  = pd.Series(low)
    c  = pd.Series(close)
    tr = pd.concat([
        h - l,
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()
    return atr.fillna(0).values


def compute_ema(close, period):
    """EMA — no look-ahead."""
    c = pd.Series(close)
    return c.ewm(span=period, adjust=False).mean().fillna(0).values


def compute_killzone(index: pd.DatetimeIndex) -> np.ndarray:
    """
    NY Open killzone: 9:30 AM – 11:30 AM US Eastern.
    Computed directly from index timestamps.
    """
    try:
        eastern = index.tz_convert("America/New_York")
    except Exception:
        eastern = index.tz_localize("UTC").tz_convert("America/New_York")
    hour   = eastern.hour
    minute = eastern.minute
    # 9:30 to 11:30
    in_kz  = ((hour == 9) & (minute >= 30)) | (hour == 10) | ((hour == 11) & (minute < 30))
    return in_kz.values.astype(bool)


def compute_trend(close, fast: int = 20, slow: int = 50) -> np.ndarray:
    """
    Simple trend: +1 if fast EMA > slow EMA, else -1.
    """
    c     = pd.Series(close)
    ema_f = c.ewm(span=fast,  adjust=False).mean()
    ema_s = c.ewm(span=slow,  adjust=False).mean()
    trend = np.where(ema_f > ema_s, 1, -1)
    return trend


# ============================================================
# ICT STRATEGY
# ============================================================

class ICTStrategy(Strategy):
    """
    ICT Liquidity Sweep + FVG at NY Open.

    Entry logic:
      Long:  SSL sweep (stop hunt below swing low) + bullish FVG within 3 bars
             + NY Open killzone + uptrend (fast EMA > slow EMA)
      Short: BSL sweep (stop hunt above swing high) + bearish FVG within 3 bars
             + NY Open killzone + downtrend

    Stop loss:  1.5 ATR from entry
    Take profit: 2.5:1 RR
    """

    fvg_threshold  = 0.001   # min FVG size as fraction of price (relaxed slightly)
    liq_lookback   = 15      # bars for liquidity sweep detection
    atr_period     = 14      # ATR period
    rr_ratio       = 2.5     # reward-to-risk ratio
    trend_fast     = 20      # fast EMA
    trend_slow     = 50      # slow EMA
    atr_sl_mult    = 1.5     # ATR multiplier for stop loss
    fvg_lookback   = 5       # bars to look back for a recent FVG

    def init(self):
        c = self.data.Close
        h = self.data.High
        l = self.data.Low

        # Trend filter via EMA
        self.ema_fast = self.I(compute_ema, c, self.trend_fast, name="EMA_fast")
        self.ema_slow = self.I(compute_ema, c, self.trend_slow, name="EMA_slow")

        # ATR
        self.atr = self.I(compute_atr, h, l, c, self.atr_period, name="ATR")

        # FVG signals
        self.bull_fvg = self.I(
            detect_bullish_fvg, h, l, self.fvg_threshold, name="Bull_FVG"
        )
        self.bear_fvg = self.I(
            detect_bearish_fvg, h, l, self.fvg_threshold, name="Bear_FVG"
        )

        # Liquidity sweeps
        self.ssl_sweep = self.I(
            detect_liquidity_sweep_low, l, c, self.liq_lookback, name="SSL_Sweep"
        )
        self.bsl_sweep = self.I(
            detect_liquidity_sweep_high, h, c, self.liq_lookback, name="BSL_Sweep"
        )

        # Killzone — computed from index directly
        kz = compute_killzone(self.data.df.index)
        self.in_kz = self.I(lambda: kz, name="Killzone")

    def next(self):
        if self.position:
            return

        atr = self.atr[-1]
        if atr <= 0:
            return

        price = self.data.Close[-1]
        in_kz = self.in_kz[-1]

        if not in_kz:
            return

        # Trend direction
        trend_up   = self.ema_fast[-1] > self.ema_slow[-1]
        trend_down = self.ema_fast[-1] < self.ema_slow[-1]

        # Check for recent FVG within lookback window
        lb = self.fvg_lookback
        recent_bull_fvg = any(self.bull_fvg[-lb:])
        recent_bear_fvg = any(self.bear_fvg[-lb:])

        sl_dist = atr * self.atr_sl_mult

        # ── LONG: SSL sweep + recent bullish FVG + uptrend ─────────
        if self.ssl_sweep[-1] and recent_bull_fvg and trend_up:
            sl = price - sl_dist
            tp = price + sl_dist * self.rr_ratio
            if sl > 0:
                self.buy(sl=sl, tp=tp)

        # ── SHORT: BSL sweep + recent bearish FVG + downtrend ──────
        elif self.bsl_sweep[-1] and recent_bear_fvg and trend_down:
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
