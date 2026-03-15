"""
strategy.py — AGENT EDITS THIS FILE.

OB Specialist: Pure Order Block detection strategy.
- Bullish OB: last bearish candle before strong N-bar bullish impulse
- Enter when price retraces into OB zone (at or below 50% / CE level)
- NY Open killzone filter
- Trend filter: price above/below 200 EMA
- OB strength: impulse move > 2x ATR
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
            ((t >= 2.0) & (t < 5.0)) |
            ((t >= 20.0) | (t < 1.0)) |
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
                      impulse_atr_mult: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bullish Order Block detection.
    
    A bullish OB is the LAST bearish (down-close) candle before a strong
    bullish impulse of `impulse_bars` bars where the total move > impulse_atr_mult * ATR.
    
    Returns:
        ob_high: OB candle high (or NaN if no OB)
        ob_low:  OB candle low (or NaN if no OB)
        ob_ce:   OB 50% midpoint (Consequent Encroachment)
    
    No look-ahead: we mark the OB at bar i when the impulse completes at bar i+impulse_bars.
    We detect this lookback: at bar i, check if bars [i-impulse_bars..i] formed a strong up move,
    and find the last bearish candle in [i-impulse_bars-2 .. i-impulse_bars].
    """
    n = len(close)
    ob_high = np.full(n, np.nan)
    ob_low  = np.full(n, np.nan)
    ob_ce   = np.full(n, np.nan)

    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    a = pd.Series(atr)

    for i in range(impulse_bars + 3, n):
        # The impulse window: bars [i-impulse_bars .. i]
        start = i - impulse_bars
        impulse_move = c.iloc[i] - c.iloc[start]
        avg_atr = a.iloc[start:i+1].mean()

        if avg_atr <= 0:
            continue

        # Strong bullish impulse?
        if impulse_move < impulse_atr_mult * avg_atr:
            continue

        # Find the last bearish candle in the 3 bars before the impulse start
        # (bars: start-3, start-2, start-1)
        last_bear_idx = None
        for j in range(start - 1, max(start - 4, -1), -1):
            if j >= 0 and c.iloc[j] < o.iloc[j]:  # bearish candle
                last_bear_idx = j
                break

        if last_bear_idx is None:
            continue

        # Mark the OB at the CURRENT bar i (no look-ahead — impulse already completed)
        ob_high[i] = h.iloc[last_bear_idx]
        ob_low[i]  = l.iloc[last_bear_idx]
        ob_ce[i]   = (h.iloc[last_bear_idx] + l.iloc[last_bear_idx]) / 2.0

    return ob_high, ob_low, ob_ce


def detect_bearish_ob(open_: np.ndarray, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray,
                      atr: np.ndarray,
                      impulse_bars: int = 5,
                      impulse_atr_mult: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bearish Order Block detection.
    
    The last bullish (up-close) candle before a strong bearish impulse.
    Returns ob_high, ob_low, ob_ce arrays.
    """
    n = len(close)
    ob_high = np.full(n, np.nan)
    ob_low  = np.full(n, np.nan)
    ob_ce   = np.full(n, np.nan)

    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    a = pd.Series(atr)

    for i in range(impulse_bars + 3, n):
        start = i - impulse_bars
        impulse_move = c.iloc[start] - c.iloc[i]  # bearish: start > end
        avg_atr = a.iloc[start:i+1].mean()

        if avg_atr <= 0:
            continue

        if impulse_move < impulse_atr_mult * avg_atr:
            continue

        # Find last bullish candle in 3 bars before impulse start
        last_bull_idx = None
        for j in range(start - 1, max(start - 4, -1), -1):
            if j >= 0 and c.iloc[j] > o.iloc[j]:
                last_bull_idx = j
                break

        if last_bull_idx is None:
            continue

        ob_high[i] = h.iloc[last_bull_idx]
        ob_low[i]  = l.iloc[last_bull_idx]
        ob_ce[i]   = (h.iloc[last_bull_idx] + l.iloc[last_bull_idx]) / 2.0

    return ob_high, ob_low, ob_ce


class ICTStrategy(Strategy):
    """
    Pure Order Block strategy:
    - Detect bullish/bearish OBs (last opposite candle before strong impulse)
    - Track active OB zones
    - Enter when price retraces into OB zone (below CE for bullish, above CE for bearish)
    - NY Open killzone + 200 EMA trend filter
    - Stop: below OB low (bullish) / above OB high (bearish)
    - Target: 2.5:1 RR
    """

    # Parameters
    impulse_bars      = 5      # bars in impulse to qualify OB
    impulse_atr_mult  = 1.5    # impulse must be > this * ATR
    ob_memory         = 50     # how many bars to keep OB active
    atr_period        = 14
    trend_period      = 200    # EMA trend filter
    rr_ratio          = 2.5    # reward:risk
    session           = "ny_open"
    ob_sl_buffer      = 0.25   # ATR buffer below OB low for stop

    def init(self):
        idx = self.data.df.index
        _session_mask = make_session_mask(idx, self.session)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        self.trend_ema = self.I(compute_ema, self.data.Close, self.trend_period,
                                name="TrendEMA", overlay=True)

        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close, self.atr_period,
                          name="ATR", overlay=False)

        # Precompute OB detection arrays
        _atr_vals = compute_atr(
            np.array(self.data.df['High']),
            np.array(self.data.df['Low']),
            np.array(self.data.df['Close']),
            self.atr_period
        )

        bull_oh, bull_ol, bull_oce = detect_bullish_ob(
            np.array(self.data.df['Open']),
            np.array(self.data.df['High']),
            np.array(self.data.df['Low']),
            np.array(self.data.df['Close']),
            _atr_vals,
            self.impulse_bars,
            self.impulse_atr_mult
        )

        bear_oh, bear_ol, bear_oce = detect_bearish_ob(
            np.array(self.data.df['Open']),
            np.array(self.data.df['High']),
            np.array(self.data.df['Low']),
            np.array(self.data.df['Close']),
            _atr_vals,
            self.impulse_bars,
            self.impulse_atr_mult
        )

        # Register as indicators so backtesting.py tracks them
        self.bull_ob_high = self.I(lambda x: x, bull_oh, name="BullOB_High", overlay=True)
        self.bull_ob_low  = self.I(lambda x: x, bull_ol, name="BullOB_Low",  overlay=True)
        self.bull_ob_ce   = self.I(lambda x: x, bull_oce, name="BullOB_CE",  overlay=True)

        self.bear_ob_high = self.I(lambda x: x, bear_oh, name="BearOB_High", overlay=True)
        self.bear_ob_low  = self.I(lambda x: x, bear_ol, name="BearOB_Low",  overlay=True)
        self.bear_ob_ce   = self.I(lambda x: x, bear_oce, name="BearOB_CE",  overlay=True)

        # Active OB tracking: [ob_high, ob_low, ob_ce, bars_alive, invalidated]
        self._active_bull_obs = []  # list of [high, low, ce, age]
        self._active_bear_obs = []

    def next(self):
        price = self.data.Close[-1]
        atr   = self.atr[-1]
        if atr <= 0:
            return

        # Register new OBs detected at current bar
        if not np.isnan(self.bull_ob_high[-1]):
            self._active_bull_obs.append([
                self.bull_ob_high[-1],
                self.bull_ob_low[-1],
                self.bull_ob_ce[-1],
                0  # age
            ])

        if not np.isnan(self.bear_ob_high[-1]):
            self._active_bear_obs.append([
                self.bear_ob_high[-1],
                self.bear_ob_low[-1],
                self.bear_ob_ce[-1],
                0
            ])

        # Age all OBs and remove stale/invalidated ones
        # Bullish OB invalidated if price closes BELOW ob_low
        self._active_bull_obs = [
            ob for ob in self._active_bull_obs
            if ob[3] < self.ob_memory and price > ob[1]  # not too old, not invalidated
        ]
        # Bearish OB invalidated if price closes ABOVE ob_high
        self._active_bear_obs = [
            ob for ob in self._active_bear_obs
            if ob[3] < self.ob_memory and price < ob[0]
        ]

        # Increment age
        for ob in self._active_bull_obs:
            ob[3] += 1
        for ob in self._active_bear_obs:
            ob[3] += 1

        if self.position:
            return

        in_sess  = self.in_session[-1]
        if not in_sess:
            return

        above_trend = price > self.trend_ema[-1]
        below_trend = price < self.trend_ema[-1]

        # ── LONG: price enters bullish OB zone (at or below CE) ──────
        if above_trend and self._active_bull_obs:
            for ob in self._active_bull_obs:
                ob_high, ob_low, ob_ce, age = ob
                # Price retracing into OB: current price is between ob_low and ob_ce
                if ob_low <= price <= ob_ce:
                    sl = ob_low - atr * self.ob_sl_buffer
                    tp = price + (price - sl) * self.rr_ratio
                    if sl > 0 and tp > price and sl < price:
                        self.buy(sl=sl, tp=tp)
                        break

        # ── SHORT: price enters bearish OB zone (at or above CE) ─────
        elif below_trend and self._active_bear_obs:
            for ob in self._active_bear_obs:
                ob_high, ob_low, ob_ce, age = ob
                # Price retracing into OB: current price is between ob_ce and ob_high
                if ob_ce <= price <= ob_high:
                    sl = ob_high + atr * self.ob_sl_buffer
                    tp = price - (sl - price) * self.rr_ratio
                    if sl > price and tp > 0 and tp < price:
                        self.sell(sl=sl, tp=tp)
                        break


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
