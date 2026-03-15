"""
strategy.py — AGENT EDITS THIS FILE.

Order Block specialist strategy — structural OB with swing point filter.
QQQ: NY open session, EMA200 trend filter, RR=2.5
OB must be at/near a previous swing high/low for structural significance.
BTC: Asian session only, EMA200 trend, strict OB filter, RR=1.5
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
    elif session == "london_extended":
        # London open extended: 1AM - 6AM ET
        mask = (t >= 1.0) & (t < 6.0)
    elif session == "ny_extended":
        # NY extended: 8AM - 12PM ET
        mask = (t >= 8.0) & (t < 12.0)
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


def compute_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    c = pd.Series(close)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50).values


def compute_swing_highs_lows(
    high: np.ndarray,
    low: np.ndarray,
    lookback: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect swing highs and lows using a rolling window.
    A swing high at bar i: high[i] == max(high[i-lookback:i+lookback+1])
    Returns arrays with swing high/low values (0 if not a swing point).
    """
    n = len(high)
    swing_high = np.zeros(n)
    swing_low = np.zeros(n)

    h = pd.Series(high)
    l = pd.Series(low)

    roll_max = h.rolling(window=2 * lookback + 1, center=True, min_periods=lookback).max()
    roll_min = l.rolling(window=2 * lookback + 1, center=True, min_periods=lookback).min()

    swing_high_mask = (h == roll_max)
    swing_low_mask = (l == roll_min)

    swing_high[swing_high_mask.values] = high[swing_high_mask.values]
    swing_low[swing_low_mask.values] = low[swing_low_mask.values]

    return swing_high, swing_low


def detect_order_blocks(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr: np.ndarray,
    swing_high: np.ndarray,
    swing_low: np.ndarray,
    impulse_bars: int = 5,
    min_impulse_atr: float = 2.0,
    ob_validity_bars: int = 50,
    min_ob_body_atr: float = 0.3,
    use_ce_entry: bool = True,
    swing_proximity_atr: float = 2.0,
    require_swing_confluence: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    atr_s = pd.Series(atr)
    sh = pd.Series(swing_high)
    sl_arr = pd.Series(swing_low)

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
    last_bull_ob_structural = False

    last_bear_ob_high = np.nan
    last_bear_ob_low = np.nan
    last_bear_ob_ce = np.nan
    last_bear_ob_age = 9999
    last_bear_ob_structural = False

    recent_swing_window = 50

    for i in range(impulse_bars + 1, n):
        ob_idx = i - impulse_bars
        curr_atr = atr_s.iloc[ob_idx]
        if curr_atr <= 0:
            continue

        lookback_start = max(0, ob_idx - recent_swing_window)

        # Bullish OB: bearish candle at ob_idx
        if c.iloc[ob_idx] < o.iloc[ob_idx]:
            future_high = h.iloc[ob_idx + 1:i + 1].max()
            impulse_size = future_high - c.iloc[ob_idx]
            ob_body = o.iloc[ob_idx] - c.iloc[ob_idx]
            if (impulse_size >= min_impulse_atr * curr_atr and
                    ob_body >= min_ob_body_atr * curr_atr):

                is_structural = True
                if require_swing_confluence:
                    ob_level = c.iloc[ob_idx]
                    recent_swings = sl_arr.iloc[lookback_start:ob_idx + 1]
                    nonzero_swings = recent_swings[recent_swings > 0]
                    if len(nonzero_swings) > 0:
                        distances = (ob_level - nonzero_swings).abs()
                        is_structural = (distances <= swing_proximity_atr * curr_atr).any()
                    else:
                        is_structural = True

                if is_structural:
                    last_bull_ob_high = o.iloc[ob_idx]
                    last_bull_ob_low = c.iloc[ob_idx]
                    last_bull_ob_ce = (last_bull_ob_high + last_bull_ob_low) / 2.0
                    last_bull_ob_age = 0
                    last_bull_ob_structural = True

        # Bearish OB: bullish candle at ob_idx
        if c.iloc[ob_idx] > o.iloc[ob_idx]:
            future_low = l.iloc[ob_idx + 1:i + 1].min()
            impulse_size = c.iloc[ob_idx] - future_low
            ob_body = c.iloc[ob_idx] - o.iloc[ob_idx]
            if (impulse_size >= min_impulse_atr * curr_atr and
                    ob_body >= min_ob_body_atr * curr_atr):

                is_structural = True
                if require_swing_confluence:
                    ob_level = c.iloc[ob_idx]
                    recent_swings = sh.iloc[lookback_start:ob_idx + 1]
                    nonzero_swings = recent_swings[recent_swings > 0]
                    if len(nonzero_swings) > 0:
                        distances = (ob_level - nonzero_swings).abs()
                        is_structural = (distances <= swing_proximity_atr * curr_atr).any()
                    else:
                        is_structural = True

                if is_structural:
                    last_bear_ob_high = c.iloc[ob_idx]
                    last_bear_ob_low = o.iloc[ob_idx]
                    last_bear_ob_ce = (last_bear_ob_high + last_bear_ob_low) / 2.0
                    last_bear_ob_age = 0
                    last_bear_ob_structural = True

        if last_bull_ob_age < 9999:
            last_bull_ob_age += 1
        if last_bear_ob_age < 9999:
            last_bear_ob_age += 1

        curr_low = l.iloc[i]
        curr_high = h.iloc[i]
        curr_close = c.iloc[i]

        # Bullish OB active check
        if (not np.isnan(last_bull_ob_high) and
                last_bull_ob_age < ob_validity_bars and last_bull_ob_structural):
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
                last_bear_ob_age < ob_validity_bars and last_bear_ob_structural):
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

        # Invalidation: price closes through OB
        if not np.isnan(last_bull_ob_low) and curr_close < last_bull_ob_low:
            last_bull_ob_high = np.nan
            last_bull_ob_low = np.nan
            last_bull_ob_ce = np.nan
            last_bull_ob_age = 9999
            last_bull_ob_structural = False

        if not np.isnan(last_bear_ob_high) and curr_close > last_bear_ob_high:
            last_bear_ob_high = np.nan
            last_bear_ob_low = np.nan
            last_bear_ob_ce = np.nan
            last_bear_ob_age = 9999
            last_bear_ob_structural = False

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
    Order Block strategy with structural swing confluence filter.

    QQQ: NY open session, EMA200 trend, RR=2.5, relaxed swing filter
    BTC: Asian session only, EMA200 trend, strict OB (impulse=3.0 ATR), RR=1.5
         Rationale: Asian session is accumulation phase for BTC; strict filter
         ensures only high-quality OBs; lower RR improves win rate.
    """

    # ── Base Parameters (QQQ-tuned) ────────────────────────────────
    impulse_bars          = 5
    min_impulse_atr       = 1.5    # relaxed from 2.0 to get more QQQ trades
    ob_validity_bars      = 60     # extended from 40
    min_ob_body_atr       = 0.2    # relaxed from 0.3
    atr_period            = 14
    trend_period          = 200
    rr_ratio              = 2.5
    atr_sl_mult           = 0.5
    session               = "ny_open"
    use_ce_entry          = 1

    # ── Swing confluence filter ─────────────────────────────────────
    swing_lookback        = 10
    swing_proximity_atr   = 3.0    # widened from 2.0 to allow more trades
    require_swing         = 1

    # ── RSI filter ─────────────────────────────────────────────────
    rsi_period            = 14
    rsi_long_min          = 30     # relaxed from 35
    rsi_long_max          = 70     # relaxed from 65
    rsi_short_min         = 30
    rsi_short_max         = 70
    use_rsi_filter        = 1

    # ── BTC override parameters ────────────────────────────────────
    # Using Asian session (20:00-01:00 UTC) — accumulation phase
    # Strict OB filter with higher impulse requirement
    # EMA200 trend filter (same as QQQ for consistency)
    # Lower RR=1.5 to improve win rate
    btc_trend_period      = 200    # switched from 50 to 200 for cleaner trend
    btc_rr_ratio          = 1.5    # lower RR to improve win rate
    btc_session           = "asian"  # Asian session only
    btc_min_impulse       = 3.0    # strict: require large impulse move
    btc_ob_validity       = 25     # fresh OBs only (25 bars)
    btc_atr_sl_mult       = 0.5    # standard SL
    btc_swing_proximity   = 2.0    # tighter swing confluence
    btc_impulse_bars      = 10     # look for impulse over 10 bars
    btc_min_ob_body       = 0.4    # larger OB body required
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
            swing_prox = self.btc_swing_proximity
            impulse_b = self.btc_impulse_bars
            min_body = self.btc_min_ob_body
        else:
            session_name = self.session
            trend_p = self.trend_period
            impulse_atr = self.min_impulse_atr
            ob_validity = self.ob_validity_bars
            swing_prox = self.swing_proximity_atr
            impulse_b = self.impulse_bars
            min_body = self.min_ob_body_atr

        _session_mask = make_session_mask(idx, session_name)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close,
                          self.atr_period, name="ATR", overlay=False)

        self.trend_ema = self.I(compute_ema, self.data.Close, trend_p,
                                name="TrendEMA", overlay=True)

        self.rsi = self.I(compute_rsi, self.data.Close, self.rsi_period,
                          name="RSI", overlay=False)

        # Compute swing highs/lows
        _swing_high, _swing_low = compute_swing_highs_lows(
            self.data.High, self.data.Low, lookback=self.swing_lookback
        )
        self.swing_high_arr = _swing_high
        self.swing_low_arr = _swing_low

        _atr = compute_atr(self.data.High, self.data.Low, self.data.Close, self.atr_period)
        (bull_active, bull_hi, bull_lo,
         bear_active, bear_hi, bear_lo) = detect_order_blocks(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            _atr,
            _swing_high,
            _swing_low,
            impulse_bars=impulse_b,
            min_impulse_atr=impulse_atr,
            ob_validity_bars=ob_validity,
            min_ob_body_atr=min_body,
            use_ce_entry=bool(self.use_ce_entry),
            swing_proximity_atr=swing_prox,
            require_swing_confluence=bool(self.require_swing),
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
        rsi_val   = self.rsi[-1]

        # RSI conditions
        if bool(self.use_rsi_filter):
            rsi_ok_long  = (rsi_val >= self.rsi_long_min) and (rsi_val <= self.rsi_long_max)
            rsi_ok_short = (rsi_val >= self.rsi_short_min) and (rsi_val <= self.rsi_short_max)
        else:
            rsi_ok_long  = True
            rsi_ok_short = True

        # Choose RR and SL mult based on instrument
        if self._is_btc:
            rr = self.btc_rr_ratio
            sl_mult = self.btc_atr_sl_mult
        else:
            rr = self.rr_ratio
            sl_mult = self.atr_sl_mult

        # ── LONG: Bullish OB retracement ─────────────────────────────
        if self.bull_ob_active[-1] and in_sess and above_ema and rsi_ok_long:
            ob_low  = self.bull_ob_low[-1]
            ob_high = self.bull_ob_high[-1]
            if ob_low > 0 and ob_high > ob_low:
                sl = ob_low - atr * sl_mult
                tp = price + (price - sl) * rr
                if sl > 0 and tp > price and sl < price:
                    self.buy(sl=sl, tp=tp)

        # ── SHORT: Bearish OB retracement ────────────────────────────
        elif self.bear_ob_active[-1] and in_sess and below_ema and rsi_ok_short:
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
