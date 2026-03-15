"""
strategy.py — AGENT EDITS THIS FILE.

Order Block specialist strategy:
- Detect last bearish candle before strong N-bar bullish move (bullish OB)
- Detect last bullish candle before strong N-bar bearish move (bearish OB)
- Enter when price retraces into OB zone during killzone
- Strong momentum filter: impulse >= min_impulse_atr * ATR
- Trend filter: EMA200
- QQQ: NY Open killzone (9:30-11:30 AM ET)
- BTC: London killzone (2-5 AM ET) + NY Open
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
    elif session == "london_ny":
        # London + NY Open combined
        mask = (
            ((t >= 2.0) & (t < 5.0)) |
            ((t >= 9.5) & (t < 11.5))
        )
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


def detect_order_blocks(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    impulse_bars: int = 5,
    min_impulse_atr: float = 2.0,
    ob_validity_bars: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect Order Blocks using vectorized pandas operations.

    Bullish OB: Last bearish candle before a strong bullish impulse.
    Bearish OB: Last bullish candle before a strong bearish impulse.

    Returns arrays:
    - bull_ob_active, bull_ob_high, bull_ob_low
    - bear_ob_active, bear_ob_high, bear_ob_low
    """
    n = len(close)
    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    atr_s = pd.Series(atr)

    bull_ob_high = np.zeros(n)
    bull_ob_low = np.zeros(n)
    bull_ob_active = np.zeros(n, dtype=bool)

    bear_ob_high = np.zeros(n)
    bear_ob_low = np.zeros(n)
    bear_ob_active = np.zeros(n, dtype=bool)

    # Track most recent valid OB
    last_bull_ob_high = np.nan
    last_bull_ob_low = np.nan
    last_bull_ob_age = 9999

    last_bear_ob_high = np.nan
    last_bear_ob_low = np.nan
    last_bear_ob_age = 9999

    for i in range(impulse_bars + 1, n):
        ob_idx = i - impulse_bars

        # Bullish OB: bearish candle at ob_idx, followed by bullish impulse
        if c.iloc[ob_idx] < o.iloc[ob_idx]:  # bearish candle
            future_high = h.iloc[ob_idx + 1:i + 1].max()
            impulse_size = future_high - c.iloc[ob_idx]
            if impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx]:
                # Valid bullish OB — use body (open > close for bearish candle)
                last_bull_ob_high = o.iloc[ob_idx]
                last_bull_ob_low = c.iloc[ob_idx]
                last_bull_ob_age = 0

        # Bearish OB: bullish candle at ob_idx, followed by bearish impulse
        if c.iloc[ob_idx] > o.iloc[ob_idx]:  # bullish candle
            future_low = l.iloc[ob_idx + 1:i + 1].min()
            impulse_size = c.iloc[ob_idx] - future_low
            if impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx]:
                # Valid bearish OB — use body
                last_bear_ob_high = c.iloc[ob_idx]
                last_bear_ob_low = o.iloc[ob_idx]
                last_bear_ob_age = 0

        # Age existing OBs
        if last_bull_ob_age < 9999:
            last_bull_ob_age += 1
        if last_bear_ob_age < 9999:
            last_bear_ob_age += 1

        curr_low = l.iloc[i]
        curr_high = h.iloc[i]
        curr_close = c.iloc[i]

        # Bullish OB: price dips into zone from above
        if (not np.isnan(last_bull_ob_high) and
                last_bull_ob_age < ob_validity_bars and
                curr_low <= last_bull_ob_high and
                curr_close >= last_bull_ob_low):
            bull_ob_active[i] = True
            bull_ob_high[i] = last_bull_ob_high
            bull_ob_low[i] = last_bull_ob_low

        # Bearish OB: price rallies into zone from below
        if (not np.isnan(last_bear_ob_high) and
                last_bear_ob_age < ob_validity_bars and
                curr_high >= last_bear_ob_low and
                curr_close <= last_bear_ob_high):
            bear_ob_active[i] = True
            bear_ob_high[i] = last_bear_ob_high
            bear_ob_low[i] = last_bear_ob_low

        # Invalidate OBs if price closes through them
        if not np.isnan(last_bull_ob_low) and curr_close < last_bull_ob_low:
            last_bull_ob_high = np.nan
            last_bull_ob_low = np.nan
            last_bull_ob_age = 9999

        if not np.isnan(last_bear_ob_high) and curr_close > last_bear_ob_high:
            last_bear_ob_high = np.nan
            last_bear_ob_low = np.nan
            last_bear_ob_age = 9999

    return (bull_ob_active, bull_ob_high, bull_ob_low,
            bear_ob_active, bear_ob_high, bear_ob_low)


class ICTStrategyQQQ(Strategy):
    """
    Order Block strategy tuned for QQQ — NY Open killzone only.
    Higher min_impulse_atr, tighter OB validity, tighter SL.
    """

    impulse_bars     = 5
    min_impulse_atr  = 2.0
    ob_validity_bars = 30
    atr_period       = 14
    trend_period     = 200
    rr_ratio         = 2.5
    atr_sl_mult      = 0.5
    session          = "ny_open"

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

        (bull_active, bull_hi, bull_lo,
         bear_active, bear_hi, bear_lo) = detect_order_blocks(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            compute_atr(self.data.High, self.data.Low, self.data.Close, self.atr_period),
            impulse_bars=self.impulse_bars,
            min_impulse_atr=self.min_impulse_atr,
            ob_validity_bars=self.ob_validity_bars,
        )

        self.bull_ob_active = self.I(lambda x: x, bull_active, name="BullOB", overlay=False)
        self.bull_ob_high   = self.I(lambda x: x, bull_hi, name="BullOB_Hi", overlay=True)
        self.bull_ob_low    = self.I(lambda x: x, bull_lo, name="BullOB_Lo", overlay=True)
        self.bear_ob_active = self.I(lambda x: x, bear_active, name="BearOB", overlay=False)
        self.bear_ob_high   = self.I(lambda x: x, bear_hi, name="BearOB_Hi", overlay=True)
        self.bear_ob_low    = self.I(lambda x: x, bear_lo, name="BearOB_Lo", overlay=True)

    def next(self):
        if self.position:
            return
        if self.atr[-1] <= 0:
            return

        price     = self.data.Close[-1]
        in_sess   = self.in_session[-1]
        atr       = self.atr[-1]
        above_ema = price > self.trend_ema[-1]
        below_ema = price < self.trend_ema[-1]

        # ── LONG: Bullish OB retracement ─────────────────────────────
        if self.bull_ob_active[-1] and in_sess and above_ema:
            ob_low  = self.bull_ob_low[-1]
            ob_high = self.bull_ob_high[-1]
            if ob_low > 0 and ob_high > ob_low:
                sl = ob_low - atr * self.atr_sl_mult
                tp = price + (price - sl) * self.rr_ratio
                if sl > 0 and tp > price:
                    self.buy(sl=sl, tp=tp)

        # ── SHORT: Bearish OB retracement ────────────────────────────
        elif self.bear_ob_active[-1] and in_sess and below_ema:
            ob_low  = self.bear_ob_low[-1]
            ob_high = self.bear_ob_high[-1]
            if ob_high > 0 and ob_high > ob_low:
                sl = ob_high + atr * self.atr_sl_mult
                tp = price - (sl - price) * self.rr_ratio
                if sl > price and tp > 0:
                    self.sell(sl=sl, tp=tp)


class ICTStrategyBTC(Strategy):
    """
    Order Block strategy tuned for BTC — London + NY Open killzones.
    24h market needs broader session coverage.
    """

    impulse_bars     = 5
    min_impulse_atr  = 2.0
    ob_validity_bars = 30
    atr_period       = 14
    trend_period     = 200
    rr_ratio         = 2.5
    atr_sl_mult      = 0.5
    session          = "london_ny"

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

        (bull_active, bull_hi, bull_lo,
         bear_active, bear_hi, bear_lo) = detect_order_blocks(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            compute_atr(self.data.High, self.data.Low, self.data.Close, self.atr_period),
            impulse_bars=self.impulse_bars,
            min_impulse_atr=self.min_impulse_atr,
            ob_validity_bars=self.ob_validity_bars,
        )

        self.bull_ob_active = self.I(lambda x: x, bull_active, name="BullOB", overlay=False)
        self.bull_ob_high   = self.I(lambda x: x, bull_hi, name="BullOB_Hi", overlay=True)
        self.bull_ob_low    = self.I(lambda x: x, bull_lo, name="BullOB_Lo", overlay=True)
        self.bear_ob_active = self.I(lambda x: x, bear_active, name="BearOB", overlay=False)
        self.bear_ob_high   = self.I(lambda x: x, bear_hi, name="BearOB_Hi", overlay=True)
        self.bear_ob_low    = self.I(lambda x: x, bear_lo, name="BearOB_Lo", overlay=True)

    def next(self):
        if self.position:
            return
        if self.atr[-1] <= 0:
            return

        price     = self.data.Close[-1]
        in_sess   = self.in_session[-1]
        atr       = self.atr[-1]
        above_ema = price > self.trend_ema[-1]
        below_ema = price < self.trend_ema[-1]

        # ── LONG: Bullish OB retracement ─────────────────────────────
        if self.bull_ob_active[-1] and in_sess and above_ema:
            ob_low  = self.bull_ob_low[-1]
            ob_high = self.bull_ob_high[-1]
            if ob_low > 0 and ob_high > ob_low:
                sl = ob_low - atr * self.atr_sl_mult
                tp = price + (price - sl) * self.rr_ratio
                if sl > 0 and tp > price:
                    self.buy(sl=sl, tp=tp)

        # ── SHORT: Bearish OB retracement ────────────────────────────
        elif self.bear_ob_active[-1] and in_sess and below_ema:
            ob_low  = self.bear_ob_low[-1]
            ob_high = self.bear_ob_high[-1]
            if ob_high > 0 and ob_high > ob_low:
                sl = ob_high + atr * self.atr_sl_mult
                tp = price - (sl - price) * self.rr_ratio
                if sl > price and tp > 0:
                    self.sell(sl=sl, tp=tp)


# ── Instrument-aware dispatcher ──────────────────────────────────────────────

class ICTStrategy(ICTStrategyQQQ):
    """Default strategy alias — will be overridden per instrument in __main__."""
    pass


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    instruments = sys.argv[1:] if len(sys.argv) > 1 else ["QQQ", "BTC"]

    strategy_map = {
        "QQQ": ICTStrategyQQQ,
        "BTC": ICTStrategyBTC,
    }

    for instrument in instruments:
        print(f"\n{'='*50}")
        print(f"Running ICTStrategy on {instrument}")
        print(f"{'='*50}")
        strat = strategy_map.get(instrument, ICTStrategyQQQ)
        metrics = evaluate(strat, instrument)
        print_metrics(metrics, instrument)
