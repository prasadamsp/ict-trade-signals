"""
strategy.py — AGENT EDITS THIS FILE.

Order Block specialist strategy with instrument-aware parameters:
- QQQ: NY open session, EMA100 trend filter, RR=3.0
- BTC: all_sessions, EMA100 trend filter, RR=2.0 (more trades, better expectancy)
- Detect last bearish candle before strong N-bar bullish move (bullish OB)
- Detect last bullish candle before strong N-bar bearish move (bearish OB)
- Enter at OB 50% level (Consequent Encroachment) for higher precision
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
        mask = ((t >= 2.0) & (t < 5.0)) | ((t >= 9.5) & (t < 11.5))
    elif session == "london_asian":
        mask = ((t >= 2.0) & (t < 5.0)) | ((t >= 20.0) | (t < 1.0))
    elif session == "all_sessions":
        mask = (
            ((t >= 9.5) & (t < 11.5)) |
            ((t >= 2.0) & (t < 5.0)) |
            ((t >= 20.0) | (t < 1.0)) |
            ((t >= 15.0) & (t < 16.0))
        )
    elif session == "full":
        mask = np.ones(len(df_index), dtype=bool)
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
    ob_validity_bars: int = 50,
    min_ob_body_atr: float = 0.3,
    use_ce_entry: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    last_bull_ob_high = np.nan
    last_bull_ob_low = np.nan
    last_bull_ob_ce = np.nan
    last_bull_ob_age = 9999

    last_bear_ob_high = np.nan
    last_bear_ob_low = np.nan
    last_bear_ob_ce = np.nan
    last_bear_ob_age = 9999

    for i in range(impulse_bars + 1, n):
        ob_idx = i - impulse_bars

        # Bullish OB: bearish candle at ob_idx
        if c.iloc[ob_idx] < o.iloc[ob_idx]:
            future_high = h.iloc[ob_idx + 1:i + 1].max()
            impulse_size = future_high - c.iloc[ob_idx]
            ob_body = o.iloc[ob_idx] - c.iloc[ob_idx]
            if (impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx] and
                    ob_body >= min_ob_body_atr * atr_s.iloc[ob_idx]):
                last_bull_ob_high = o.iloc[ob_idx]
                last_bull_ob_low = c.iloc[ob_idx]
                last_bull_ob_ce = (last_bull_ob_high + last_bull_ob_low) / 2.0
                last_bull_ob_age = 0

        # Bearish OB: bullish candle at ob_idx
        if c.iloc[ob_idx] > o.iloc[ob_idx]:
            future_low = l.iloc[ob_idx + 1:i + 1].min()
            impulse_size = c.iloc[ob_idx] - future_low
            ob_body = c.iloc[ob_idx] - o.iloc[ob_idx]
            if (impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx] and
                    ob_body >= min_ob_body_atr * atr_s.iloc[ob_idx]):
                last_bear_ob_high = c.iloc[ob_idx]
                last_bear_ob_low = o.iloc[ob_idx]
                last_bear_ob_ce = (last_bear_ob_high + last_bear_ob_low) / 2.0
                last_bear_ob_age = 0

        if last_bull_ob_age < 9999:
            last_bull_ob_age += 1
        if last_bear_ob_age < 9999:
            last_bear_ob_age += 1

        curr_low = l.iloc[i]
        curr_high = h.iloc[i]
        curr_close = c.iloc[i]

        # Bullish OB active check
        if (not np.isnan(last_bull_ob_high) and
                last_bull_ob_age < ob_validity_bars):
            if use_ce_entry:
                in_zone = (curr_low <= last_bull_ob_ce and
                           curr_close >= last_bull_ob_low)
            else:
                in_zone = (curr_low <= last_bull_ob_high and
                           curr_close >= last_bull_ob_low)
            if in_zone:
                bull_ob_active[i] = True
                bull_ob_high[i] = last_bull_ob_high
                bull_ob_low[i] = last_bull_ob_low

        # Bearish OB active check
        if (not np.isnan(last_bear_ob_high) and
                last_bear_ob_age < ob_validity_bars):
            if use_ce_entry:
                in_zone = (curr_high >= last_bear_ob_ce and
                           curr_close <= last_bear_ob_high)
            else:
                in_zone = (curr_high >= last_bear_ob_low and
                           curr_close <= last_bear_ob_high)
            if in_zone:
                bear_ob_active[i] = True
                bear_ob_high[i] = last_bear_ob_high
                bear_ob_low[i] = last_bear_ob_low

        # Invalidation: close below OB low for bull OB, close above OB high for bear OB
        if not np.isnan(last_bull_ob_low) and curr_close < last_bull_ob_low:
            last_bull_ob_high = np.nan
            last_bull_ob_low = np.nan
            last_bull_ob_ce = np.nan
            last_bull_ob_age = 9999

        if not np.isnan(last_bear_ob_high) and curr_close > last_bear_ob_high:
            last_bear_ob_high = np.nan
            last_bear_ob_low = np.nan
            last_bear_ob_ce = np.nan
            last_bear_ob_age = 9999

    return (bull_ob_active, bull_ob_high, bull_ob_low,
            bear_ob_active, bear_ob_high, bear_ob_low)


def is_btc_data(df_index: pd.DatetimeIndex) -> bool:
    """Detect if data is 24/7 (BTC) by checking weekend coverage."""
    if len(df_index) < 100:
        return False
    weekdays = df_index.dayofweek
    weekend_bars = ((weekdays == 5) | (weekdays == 6)).sum()
    return weekend_bars > len(df_index) * 0.1


class ICTStrategy(Strategy):
    """
    Order Block strategy with instrument-aware parameters.

    QQQ: NY open session, EMA100 trend, RR=3.0
    BTC: all_sessions, EMA100 trend, RR=2.0 (more trades, better expectancy)
    """

    # ── Base Parameters (QQQ-tuned) ────────────────────────────────
    impulse_bars      = 5
    min_impulse_atr   = 2.0
    ob_validity_bars  = 40
    min_ob_body_atr   = 0.3
    atr_period        = 14
    trend_period      = 100      # EMA100 for QQQ (less restrictive than EMA200)
    rr_ratio          = 3.0      # Higher RR for QQQ
    atr_sl_mult       = 0.5
    session           = "ny_open"
    use_ce_entry      = 1

    # ── BTC override parameters ────────────────────────────────────
    btc_trend_period  = 100      # EMA100 for BTC
    btc_rr_ratio      = 2.0      # RR=2.0 for BTC — better expectancy than 1.5
    btc_session       = "full"   # All hours for BTC to get enough trades
    btc_min_impulse   = 1.0      # Lower threshold for BTC — more volatile
    btc_ob_validity   = 60       # Longer validity for BTC
    btc_atr_sl_mult   = 0.5      # Standard SL for BTC
    btc_min_ob_body   = 0.2      # Smaller body requirement for BTC
    # ───────────────────────────────────────────────────────────────

    def init(self):
        idx = self.data.df.index
        self._is_btc = is_btc_data(idx)

        # Choose parameters based on instrument
        if self._is_btc:
            session_name = self.btc_session
            trend_p = self.btc_trend_period
            impulse_atr = self.btc_min_impulse
            ob_validity = self.btc_ob_validity
            min_body = self.btc_min_ob_body
        else:
            session_name = self.session
            trend_p = self.trend_period
            impulse_atr = self.min_impulse_atr
            ob_validity = self.ob_validity_bars
            min_body = self.min_ob_body_atr

        _session_mask = make_session_mask(idx, session_name)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close,
                          self.atr_period, name="ATR", overlay=False)

        self.trend_ema = self.I(compute_ema, self.data.Close, trend_p,
                                name="TrendEMA", overlay=True)

        _atr = compute_atr(self.data.High, self.data.Low, self.data.Close, self.atr_period)
        (bull_active, bull_hi, bull_lo,
         bear_active, bear_hi, bear_lo) = detect_order_blocks(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            _atr,
            impulse_bars=self.impulse_bars,
            min_impulse_atr=impulse_atr,
            ob_validity_bars=ob_validity,
            min_ob_body_atr=min_body,
            use_ce_entry=bool(self.use_ce_entry),
        )

        self.bull_ob_active = self.I(lambda x: x, bull_active,
                                     name="BullOB", overlay=False)
        self.bull_ob_high   = self.I(lambda x: x, bull_hi,
                                     name="BullOB_Hi", overlay=True)
        self.bull_ob_low    = self.I(lambda x: x, bull_lo,
                                     name="BullOB_Lo", overlay=True)

        self.bear_ob_active = self.I(lambda x: x, bear_active,
                                     name="BearOB", overlay=False)
        self.bear_ob_high   = self.I(lambda x: x, bear_hi,
                                     name="BearOB_Hi", overlay=True)
        self.bear_ob_low    = self.I(lambda x: x, bear_lo,
                                     name="BearOB_Lo", overlay=True)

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

        # Choose RR and SL mult based on instrument
        if self._is_btc:
            rr = self.btc_rr_ratio
            sl_mult = self.btc_atr_sl_mult
        else:
            rr = self.rr_ratio
            sl_mult = self.atr_sl_mult

        # ── LONG: Bullish OB retracement ─────────────────────────────
        if self.bull_ob_active[-1] and in_sess and above_ema:
            ob_low  = self.bull_ob_low[-1]
            ob_high = self.bull_ob_high[-1]
            if ob_low > 0 and ob_high > ob_low:
                sl = ob_low - atr * sl_mult
                tp = price + (price - sl) * rr
                if sl > 0 and tp > price and sl < price:
                    self.buy(sl=sl, tp=tp)

        # ── SHORT: Bearish OB retracement ────────────────────────────
        elif self.bear_ob_active[-1] and in_sess and below_ema:
            ob_low  = self.bear_ob_low[-1]
            ob_high = self.bear_ob_high[-1]
            if ob_high > 0 and ob_high > ob_low:
                sl = ob_high + atr * sl_mult
                tp = price - (sl - price) * rr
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
