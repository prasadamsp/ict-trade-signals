"""
strategy.py — AGENT EDITS THIS FILE.

Order Block specialist strategy with instrument-specific session handling:
- QQQ: NY Open killzone (9:30–11:30 AM ET) — proven to work
- BTC: London Open killzone (2:00–5:00 AM ET) — most structured BTC session
- CE entry at 50% of OB
- Strong momentum filter
- EMA200 trend filter
- Instrument-aware parameters via instrument detection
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
    """
    Detect Order Blocks.
    
    Bullish OB: Last bearish candle before a strong bullish impulse.
    Bearish OB: Last bullish candle before a strong bearish impulse.
    
    With CE entry: mark zone as active when price reaches OB 50% level.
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
    last_bull_ob_ce = np.nan   # 50% level
    last_bull_ob_age = 9999

    last_bear_ob_high = np.nan
    last_bear_ob_low = np.nan
    last_bear_ob_ce = np.nan   # 50% level
    last_bear_ob_age = 9999

    for i in range(impulse_bars + 1, n):
        ob_idx = i - impulse_bars

        # ── Bullish OB: bearish candle at ob_idx ──────────────────
        if c.iloc[ob_idx] < o.iloc[ob_idx]:  # bearish candle
            future_high = h.iloc[ob_idx + 1:i + 1].max()
            impulse_size = future_high - c.iloc[ob_idx]
            ob_body = o.iloc[ob_idx] - c.iloc[ob_idx]  # open - close for bearish
            if (impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx] and
                    ob_body >= min_ob_body_atr * atr_s.iloc[ob_idx]):
                last_bull_ob_high = o.iloc[ob_idx]   # open (top of body)
                last_bull_ob_low = c.iloc[ob_idx]    # close (bottom of body)
                last_bull_ob_ce = (last_bull_ob_high + last_bull_ob_low) / 2.0
                last_bull_ob_age = 0

        # ── Bearish OB: bullish candle at ob_idx ──────────────────
        if c.iloc[ob_idx] > o.iloc[ob_idx]:  # bullish candle
            future_low = l.iloc[ob_idx + 1:i + 1].min()
            impulse_size = c.iloc[ob_idx] - future_low
            ob_body = c.iloc[ob_idx] - o.iloc[ob_idx]  # close - open for bullish
            if (impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx] and
                    ob_body >= min_ob_body_atr * atr_s.iloc[ob_idx]):
                last_bear_ob_high = c.iloc[ob_idx]   # close (top of body)
                last_bear_ob_low = o.iloc[ob_idx]    # open (bottom of body)
                last_bear_ob_ce = (last_bear_ob_high + last_bear_ob_low) / 2.0
                last_bear_ob_age = 0

        # Age existing OBs
        if last_bull_ob_age < 9999:
            last_bull_ob_age += 1
        if last_bear_ob_age < 9999:
            last_bear_ob_age += 1

        curr_low = l.iloc[i]
        curr_high = h.iloc[i]
        curr_close = c.iloc[i]

        # ── Bullish OB active check ────────────────────────────────
        if (not np.isnan(last_bull_ob_high) and
                last_bull_ob_age < ob_validity_bars):
            if use_ce_entry:
                # Price touched at or below CE (50% of OB) but didn't close below OB low
                in_zone = (curr_low <= last_bull_ob_ce and
                           curr_close >= last_bull_ob_low)
            else:
                in_zone = (curr_low <= last_bull_ob_high and
                           curr_close >= last_bull_ob_low)
            if in_zone:
                bull_ob_active[i] = True
                bull_ob_high[i] = last_bull_ob_high
                bull_ob_low[i] = last_bull_ob_low

        # ── Bearish OB active check ────────────────────────────────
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

        # ── Invalidation ──────────────────────────────────────────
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


def detect_instrument(data) -> str:
    """Detect instrument type from price level."""
    avg_price = float(np.mean(data.Close))
    if avg_price > 10000:
        return "BTC"
    return "QQQ"


class ICTStrategy(Strategy):
    """
    Order Block specialist strategy with instrument-specific parameters.

    QQQ: NY Open killzone (9:30-11:30 AM ET) — proven setup
    BTC: London Open killzone (2:00-5:00 AM ET) — most structured BTC session

    Bullish OB setup:
    - Last bearish candle before strong bullish impulse (>= min_impulse_atr * ATR)
    - OB body >= min_ob_body_atr * ATR (filters tiny OBs)
    - Price retraces to OB 50% level (CE)
    - In killzone session
    - Above EMA200 (uptrend)
    - Enter long, SL below OB low, TP at rr_ratio:1

    Bearish OB setup (mirror image).
    """

    # ── Parameters ─────────────────────────────────────────────────
    # QQQ parameters (NY Open)
    qqq_session         = "ny_open"
    qqq_impulse_bars    = 5
    qqq_min_impulse_atr = 2.0
    qqq_ob_validity     = 40
    qqq_min_ob_body     = 0.3
    qqq_rr_ratio        = 2.5
    qqq_atr_sl_mult     = 0.5
    qqq_trend_period    = 200

    # BTC parameters (London Open)
    btc_session         = "london"
    btc_impulse_bars    = 6
    btc_min_impulse_atr = 2.5    # stricter momentum filter for BTC
    btc_ob_validity     = 30     # shorter validity — BTC moves fast
    btc_min_ob_body     = 0.4    # larger body requirement for BTC
    btc_rr_ratio        = 2.5
    btc_atr_sl_mult     = 0.5
    btc_trend_period    = 200

    atr_period  = 14
    use_ce_entry = 1
    # ───────────────────────────────────────────────────────────────

    def init(self):
        # Detect instrument
        self._instrument = detect_instrument(self.data)
        is_btc = (self._instrument == "BTC")

        # Select parameters based on instrument
        session        = self.btc_session if is_btc else self.qqq_session
        impulse_bars   = self.btc_impulse_bars if is_btc else self.qqq_impulse_bars
        min_imp_atr    = self.btc_min_impulse_atr if is_btc else self.qqq_min_impulse_atr
        ob_validity    = self.btc_ob_validity if is_btc else self.qqq_ob_validity
        min_ob_body    = self.btc_min_ob_body if is_btc else self.qqq_min_ob_body
        trend_period   = self.btc_trend_period if is_btc else self.qqq_trend_period

        self._rr_ratio     = self.btc_rr_ratio if is_btc else self.qqq_rr_ratio
        self._atr_sl_mult  = self.btc_atr_sl_mult if is_btc else self.qqq_atr_sl_mult

        idx = self.data.df.index
        _session_mask = make_session_mask(idx, session)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close,
                          self.atr_period, name="ATR", overlay=False)

        self.trend_ema = self.I(compute_ema, self.data.Close, trend_period,
                                name="TrendEMA", overlay=True)

        _atr = compute_atr(self.data.High, self.data.Low, self.data.Close, self.atr_period)
        (bull_active, bull_hi, bull_lo,
         bear_active, bear_hi, bear_lo) = detect_order_blocks(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            _atr,
            impulse_bars=impulse_bars,
            min_impulse_atr=min_imp_atr,
            ob_validity_bars=ob_validity,
            min_ob_body_atr=min_ob_body,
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

        # ── LONG: Bullish OB retracement ─────────────────────────────
        if self.bull_ob_active[-1] and in_sess and above_ema:
            ob_low  = self.bull_ob_low[-1]
            ob_high = self.bull_ob_high[-1]
            if ob_low > 0 and ob_high > ob_low:
                sl = ob_low - atr * self._atr_sl_mult
                tp = price + (price - sl) * self._rr_ratio
                if sl > 0 and tp > price and sl < price:
                    self.buy(sl=sl, tp=tp)

        # ── SHORT: Bearish OB retracement ────────────────────────────
        elif self.bear_ob_active[-1] and in_sess and below_ema:
            ob_low  = self.bear_ob_low[-1]
            ob_high = self.bear_ob_high[-1]
            if ob_high > 0 and ob_high > ob_low:
                sl = ob_high + atr * self._atr_sl_mult
                tp = price - (sl - price) * self._rr_ratio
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
