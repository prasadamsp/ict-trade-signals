"""
strategy.py — AGENT EDITS THIS FILE.

OB Experiment: True ICT Order Block detection.
- Bullish OB: last bearish candle before a 5-bar bullish impulse move
- Enter at OB 50% level (Consequent Encroachment)
- OB must be fresh (< 50 bars old)
- Move strength filter: impulse > 1.5x ATR
- NY Open killzone for QQQ, London for BTC
- Stop: below OB low, TP: 2.5:1 RR
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
from backtesting import Strategy

from market import evaluate, print_metrics


def make_session_mask(df_index: pd.DatetimeIndex, session: str = "ny_open") -> np.ndarray:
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
            ((t >= 9.5)  & (t < 11.5)) |
            ((t >= 2.0)  & (t < 5.0))  |
            ((t >= 20.0) | (t < 1.0))  |
            ((t >= 15.0) & (t < 16.0))
        )
    else:
        mask = np.ones(len(df_index), dtype=bool)

    return np.array(mask, dtype=bool)


def compute_atr(high: np.ndarray, low: np.ndarray,
                close: np.ndarray, period: int) -> np.ndarray:
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().fillna(0).values


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(close).ewm(span=period, adjust=False).mean().fillna(0).values


def detect_bullish_ob(open_: np.ndarray, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray,
                      atr: np.ndarray,
                      impulse_bars: int = 5,
                      atr_mult: float = 1.5) -> np.ndarray:
    """
    Detect bullish Order Block formation:
    A bearish candle (close < open) followed by an N-bar bullish impulse
    where total move > atr_mult * ATR.
    Returns array where True marks the OB candle index.
    """
    n = len(close)
    ob_signal = np.zeros(n, dtype=bool)

    for i in range(1, n - impulse_bars):
        # OB candle must be bearish
        if close[i] >= open_[i]:
            continue
        # Check impulse: next impulse_bars candles move up significantly
        impulse_start = close[i]
        impulse_end = close[i + impulse_bars]
        if impulse_end <= impulse_start:
            continue
        move = impulse_end - impulse_start
        ref_atr = atr[i] if atr[i] > 0 else 1e-10
        if move >= atr_mult * ref_atr:
            ob_signal[i] = True

    return ob_signal


def detect_bearish_ob(open_: np.ndarray, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray,
                      atr: np.ndarray,
                      impulse_bars: int = 5,
                      atr_mult: float = 1.5) -> np.ndarray:
    """
    Detect bearish Order Block formation:
    A bullish candle (close > open) followed by an N-bar bearish impulse
    where total move > atr_mult * ATR.
    Returns array where True marks the OB candle index.
    """
    n = len(close)
    ob_signal = np.zeros(n, dtype=bool)

    for i in range(1, n - impulse_bars):
        # OB candle must be bullish
        if close[i] <= open_[i]:
            continue
        # Check impulse: next impulse_bars candles move down significantly
        impulse_start = close[i]
        impulse_end = close[i + impulse_bars]
        if impulse_end >= impulse_start:
            continue
        move = impulse_start - impulse_end
        ref_atr = atr[i] if atr[i] > 0 else 1e-10
        if move >= atr_mult * ref_atr:
            ob_signal[i] = True

    return ob_signal


class ICTStrategy(Strategy):
    """
    ICT Order Block Strategy:

    Bullish OB: Last bearish candle before 5-bar bullish impulse (>1.5 ATR)
    Entry: When price retraces to OB 50% level (CE) during NY Open
    Stop: Below OB low
    TP: 2.5:1 RR

    Bearish OB: Last bullish candle before 5-bar bearish impulse (>1.5 ATR)
    Entry: When price retraces to OB 50% level (CE) during NY Open
    Stop: Above OB high
    TP: 2.5:1 RR

    OB staleness: invalidate if > ob_max_age bars old
    OB invalidation: if price closes through OB entirely
    """

    # Parameters
    impulse_bars   = 5      # bars in impulse move to define OB
    atr_mult       = 1.5    # minimum impulse size in ATRs
    atr_period     = 14
    ob_max_age     = 50     # max bars since OB formed (staleness filter)
    rr_ratio       = 2.5    # reward:risk
    trend_period   = 100    # EMA for trend filter
    session        = "ny_open"

    def init(self):
        idx = self.data.df.index
        _session_mask = make_session_mask(idx, self.session)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close,
                          self.atr_period, name="ATR", overlay=False)

        self.trend_ema = self.I(compute_ema, self.data.Close, self.trend_period,
                                name="TrendEMA", overlay=True)

        # Detect OB candles (these mark WHERE the OB formed)
        _bull_ob = detect_bullish_ob(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            self.atr[:], self.impulse_bars, self.atr_mult
        )
        _bear_ob = detect_bearish_ob(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            self.atr[:], self.impulse_bars, self.atr_mult
        )
        self.bull_ob = self.I(lambda x: x, _bull_ob, name="BullOB", overlay=False)
        self.bear_ob = self.I(lambda x: x, _bear_ob, name="BearOB", overlay=False)

        # Track active OB zones: (ob_high, ob_low, ob_50, formed_at)
        self._active_bull_obs = []  # list of dicts
        self._active_bear_obs = []

    def next(self):
        bar = len(self.data.Close) - 1
        price = self.data.Close[-1]
        high  = self.data.High[-1]
        low   = self.data.Low[-1]

        # Register new OBs at current bar
        # Bull OB: bearish candle, so ob_high = open, ob_low = close (body)
        # Use body for OB zone (open/close), not wicks
        if self.bull_ob[-1]:
            ob_open  = self.data.Open[-1]
            ob_close = self.data.Close[-1]
            ob_high  = max(ob_open, ob_close)
            ob_low   = min(ob_open, ob_close)
            ob_50    = (ob_high + ob_low) / 2.0
            self._active_bull_obs.append({
                'high': ob_high,
                'low':  ob_low,
                'ce':   ob_50,
                'formed': bar
            })

        if self.bear_ob[-1]:
            ob_open  = self.data.Open[-1]
            ob_close = self.data.Close[-1]
            ob_high  = max(ob_open, ob_close)
            ob_low   = min(ob_open, ob_close)
            ob_50    = (ob_high + ob_low) / 2.0
            self._active_bear_obs.append({
                'high': ob_high,
                'low':  ob_low,
                'ce':   ob_50,
                'formed': bar
            })

        # Prune stale and invalidated OBs
        # Bull OB invalidated if price closes BELOW ob_low
        self._active_bull_obs = [
            ob for ob in self._active_bull_obs
            if (bar - ob['formed'] <= self.ob_max_age) and (price >= ob['low'] * 0.999)
        ]
        # Bear OB invalidated if price closes ABOVE ob_high
        self._active_bear_obs = [
            ob for ob in self._active_bear_obs
            if (bar - ob['formed'] <= self.ob_max_age) and (price <= ob['high'] * 1.001)
        ]

        if self.position:
            return

        atr = self.atr[-1]
        if atr <= 0:
            return

        in_sess   = self.in_session[-1]
        above_ema = price > self.trend_ema[-1]
        below_ema = price < self.trend_ema[-1]

        if not in_sess:
            return

        # Check for bull OB entry: price retraces to CE level
        for ob in self._active_bull_obs:
            age = bar - ob['formed']
            if age < self.impulse_bars:
                # OB too fresh — impulse not yet complete
                continue
            # Price touches CE from above (retracing into OB)
            if low <= ob['ce'] and price >= ob['low']:
                if above_ema:
                    entry = ob['ce']
                    sl = ob['low'] - atr * 0.3  # just below OB low
                    sl_dist = entry - sl
                    if sl_dist <= 0:
                        continue
                    tp = entry + sl_dist * self.rr_ratio
                    self.buy(sl=sl, tp=tp)
                    break

        if self.position:
            return

        # Check for bear OB entry: price retraces to CE level
        for ob in self._active_bear_obs:
            age = bar - ob['formed']
            if age < self.impulse_bars:
                continue
            # Price touches CE from below (retracing into OB)
            if high >= ob['ce'] and price <= ob['high']:
                if below_ema:
                    entry = ob['ce']
                    sl = ob['high'] + atr * 0.3
                    sl_dist = sl - entry
                    if sl_dist <= 0:
                        continue
                    tp = entry - sl_dist * self.rr_ratio
                    if tp <= 0:
                        continue
                    self.sell(sl=sl, tp=tp)
                    break


if __name__ == "__main__":
    instruments = sys.argv[1:] if len(sys.argv) > 1 else ["QQQ", "BTC"]

    for instrument in instruments:
        print(f"\n{'='*50}")
        print(f"Running ICTStrategy on {instrument}")
        print(f"{'='*50}")
        metrics = evaluate(ICTStrategy, instrument)
        print_metrics(metrics, instrument)
