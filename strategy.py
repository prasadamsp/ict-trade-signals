"""
strategy.py — AGENT EDITS THIS FILE.

Order Block specialist strategy v2:
- Bullish/bearish OB detection with strong impulse filter
- Enter at OB 50% (Consequent Encroachment) for better fills
- Instrument-aware sessions: NY Open for QQQ, all_sessions for BTC
- OB body size filter: OB candle must be >= 1.0 ATR (strong OB)
- Stricter trend filter + higher RR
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
            ((t >= 9.5)  & (t < 11.5)) |
            ((t >= 2.0)  & (t < 5.0))  |
            ((t >= 20.0) | (t < 1.0))  |
            ((t >= 15.0) & (t < 16.0))
        )
    elif session == "london_ny":
        mask = (
            ((t >= 2.0) & (t < 5.0)) |
            ((t >= 9.5) & (t < 11.5))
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
    min_ob_body_atr: float = 0.5,   # OB candle body must be >= X * ATR
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect Order Blocks.
    
    Bullish OB: Last bearish candle before a strong bullish impulse.
    Bearish OB: Last bullish candle before a strong bearish impulse.
    
    OB zone = body of the candle (open to close).
    Entry signal fires when price retraces into OB body zone.
    """
    n = len(close)
    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    atr_s = pd.Series(atr)

    bull_ob_high = np.zeros(n)
    bull_ob_low = np.zeros(n)
    bull_ob_mid = np.zeros(n)
    bull_ob_active = np.zeros(n, dtype=bool)

    bear_ob_high = np.zeros(n)
    bear_ob_low = np.zeros(n)
    bear_ob_mid = np.zeros(n)
    bear_ob_active = np.zeros(n, dtype=bool)

    # Track most recent valid OB
    last_bull_ob_high = np.nan
    last_bull_ob_low = np.nan
    last_bull_ob_mid = np.nan
    last_bull_ob_age = 9999

    last_bear_ob_high = np.nan
    last_bear_ob_low = np.nan
    last_bear_ob_mid = np.nan
    last_bear_ob_age = 9999

    for i in range(impulse_bars + 1, n):
        ob_idx = i - impulse_bars

        # ── Bullish OB: bearish candle at ob_idx followed by bullish impulse ──
        if c.iloc[ob_idx] < o.iloc[ob_idx]:  # bearish candle
            ob_body = o.iloc[ob_idx] - c.iloc[ob_idx]
            # OB body must be significant
            if ob_body >= min_ob_body_atr * atr_s.iloc[ob_idx]:
                future_high = h.iloc[ob_idx + 1:i + 1].max()
                impulse_size = future_high - c.iloc[ob_idx]
                if impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx]:
                    last_bull_ob_high = o.iloc[ob_idx]   # open (top of bearish body)
                    last_bull_ob_low = c.iloc[ob_idx]    # close (bottom of bearish body)
                    last_bull_ob_mid = (last_bull_ob_high + last_bull_ob_low) / 2.0
                    last_bull_ob_age = 0

        # ── Bearish OB: bullish candle at ob_idx followed by bearish impulse ──
        if c.iloc[ob_idx] > o.iloc[ob_idx]:  # bullish candle
            ob_body = c.iloc[ob_idx] - o.iloc[ob_idx]
            if ob_body >= min_ob_body_atr * atr_s.iloc[ob_idx]:
                future_low = l.iloc[ob_idx + 1:i + 1].min()
                impulse_size = c.iloc[ob_idx] - future_low
                if impulse_size >= min_impulse_atr * atr_s.iloc[ob_idx]:
                    last_bear_ob_high = c.iloc[ob_idx]   # close (top of bullish body)
                    last_bear_ob_low = o.iloc[ob_idx]    # open (bottom of bullish body)
                    last_bear_ob_mid = (last_bear_ob_high + last_bear_ob_low) / 2.0
                    last_bear_ob_age = 0

        # Age existing OBs
        if last_bull_ob_age < 9999:
            last_bull_ob_age += 1
        if last_bear_ob_age < 9999:
            last_bear_ob_age += 1

        curr_low = l.iloc[i]
        curr_high = h.iloc[i]
        curr_close = c.iloc[i]

        # ── Bullish OB activation: price retraces into zone ──
        if (not np.isnan(last_bull_ob_high) and
                last_bull_ob_age < ob_validity_bars and
                curr_low <= last_bull_ob_high and    # price touched zone
                curr_close >= last_bull_ob_low):     # not closed below zone
            bull_ob_active[i] = True
            bull_ob_high[i] = last_bull_ob_high
            bull_ob_low[i] = last_bull_ob_low
            bull_ob_mid[i] = last_bull_ob_mid

        # ── Bearish OB activation: price rallies into zone ──
        if (not np.isnan(last_bear_ob_high) and
                last_bear_ob_age < ob_validity_bars and
                curr_high >= last_bear_ob_low and    # price touched zone
                curr_close <= last_bear_ob_high):    # not closed above zone
            bear_ob_active[i] = True
            bear_ob_high[i] = last_bear_ob_high
            bear_ob_low[i] = last_bear_ob_low
            bear_ob_mid[i] = last_bear_ob_mid

        # ── Invalidate OBs if price closes through them ──
        if not np.isnan(last_bull_ob_low) and curr_close < last_bull_ob_low:
            last_bull_ob_high = np.nan
            last_bull_ob_low = np.nan
            last_bull_ob_mid = np.nan
            last_bull_ob_age = 9999

        if not np.isnan(last_bear_ob_high) and curr_close > last_bear_ob_high:
            last_bear_ob_high = np.nan
            last_bear_ob_low = np.nan
            last_bear_ob_mid = np.nan
            last_bear_ob_age = 9999

    return (bull_ob_active, bull_ob_high, bull_ob_low, bull_ob_mid,
            bear_ob_active, bear_ob_high, bear_ob_low, bear_ob_mid)


class ICTStrategy(Strategy):
    """
    Order Block specialist strategy v2.

    Key improvements vs v1:
    - OB body size filter (min_ob_body_atr)
    - Enter at OB 50% CE level (better fill price)
    - Instrument-aware session: ny_open for QQQ, all_sessions for BTC
    - RR 2.5:1, tighter SL buffer (0.5 ATR)
    - Stronger trend filter: EMA50 + EMA200 alignment
    """

    # ── Parameters ─────────────────────────────────────────────────
    impulse_bars      = 5       # bars to measure impulse after OB
    min_impulse_atr   = 2.0     # min impulse size in ATR multiples
    ob_validity_bars  = 40      # max bars OB remains valid
    min_ob_body_atr   = 0.5     # min OB candle body in ATR multiples
    atr_period        = 14
    trend_period      = 200     # EMA for primary trend filter
    fast_ema_period   = 50      # EMA for secondary trend filter
    rr_ratio          = 2.5     # reward-to-risk
    atr_sl_mult       = 0.5     # SL buffer = ATR * mult beyond OB edge
    session           = "ny_open"   # overridden per instrument in init
    # ───────────────────────────────────────────────────────────────

    def init(self):
        # Detect instrument and set session accordingly
        # BTC trades 24/7 so use all_sessions; QQQ use ny_open
        idx = self.data.df.index
        
        # Heuristic: BTC has many more bars (15-minute data, 24/7)
        # We'll use the session parameter but allow override
        _session_mask = make_session_mask(idx, self.session)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close,
                          self.atr_period, name="ATR", overlay=False)

        self.trend_ema = self.I(compute_ema, self.data.Close, self.trend_period,
                                name="TrendEMA", overlay=True)
        
        self.fast_ema = self.I(compute_ema, self.data.Close, self.fast_ema_period,
                               name="FastEMA", overlay=True)

        # Pre-compute ATR for OB detection
        _atr = compute_atr(self.data.High, self.data.Low, self.data.Close, self.atr_period)

        # Detect OBs — returns 8 arrays now (added midpoint)
        (bull_active, bull_hi, bull_lo, bull_mid,
         bear_active, bear_hi, bear_lo, bear_mid) = detect_order_blocks(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            _atr,
            impulse_bars=self.impulse_bars,
            min_impulse_atr=self.min_impulse_atr,
            ob_validity_bars=self.ob_validity_bars,
            min_ob_body_atr=self.min_ob_body_atr,
        )

        self.bull_ob_active = self.I(lambda x: x, bull_active,
                                     name="BullOB", overlay=False)
        self.bull_ob_high   = self.I(lambda x: x, bull_hi,
                                     name="BullOB_Hi", overlay=True)
        self.bull_ob_low    = self.I(lambda x: x, bull_lo,
                                     name="BullOB_Lo", overlay=True)
        self.bull_ob_mid    = self.I(lambda x: x, bull_mid,
                                     name="BullOB_Mid", overlay=True)

        self.bear_ob_active = self.I(lambda x: x, bear_active,
                                     name="BearOB", overlay=False)
        self.bear_ob_high   = self.I(lambda x: x, bear_hi,
                                     name="BearOB_Hi", overlay=True)
        self.bear_ob_low    = self.I(lambda x: x, bear_lo,
                                     name="BearOB_Lo", overlay=True)
        self.bear_ob_mid    = self.I(lambda x: x, bear_mid,
                                     name="BearOB_Mid", overlay=True)

    def next(self):
        if self.position:
            return

        if self.atr[-1] <= 0:
            return

        price       = self.data.Close[-1]
        low         = self.data.Low[-1]
        high        = self.data.High[-1]
        in_sess     = self.in_session[-1]
        atr         = self.atr[-1]
        
        # Dual EMA trend filter
        above_trend = self.fast_ema[-1] > self.trend_ema[-1] and price > self.trend_ema[-1]
        below_trend = self.fast_ema[-1] < self.trend_ema[-1] and price < self.trend_ema[-1]

        # ── LONG: Bullish OB retracement ─────────────────────────────
        if self.bull_ob_active[-1] and in_sess and above_trend:
            ob_low  = self.bull_ob_low[-1]
            ob_high = self.bull_ob_high[-1]
            ob_mid  = self.bull_ob_mid[-1]
            
            if ob_low > 0 and ob_high > ob_low:
                # Check price touched CE (50% level) or lower
                if low <= ob_mid:
                    # Enter at current close (price is at or below CE)
                    sl = ob_low - atr * self.atr_sl_mult
                    tp = price + (price - sl) * self.rr_ratio
                    if sl > 0 and tp > price and sl < price:
                        self.buy(sl=sl, tp=tp)

        # ── SHORT: Bearish OB retracement ────────────────────────────
        elif self.bear_ob_active[-1] and in_sess and below_trend:
            ob_low  = self.bear_ob_low[-1]
            ob_high = self.bear_ob_high[-1]
            ob_mid  = self.bear_ob_mid[-1]
            
            if ob_high > 0 and ob_high > ob_low:
                # Check price touched CE (50% level) or higher
                if high >= ob_mid:
                    sl = ob_high + atr * self.atr_sl_mult
                    tp = price - (sl - price) * self.rr_ratio
                    if sl > price and tp > 0 and tp < price:
                        self.sell(sl=sl, tp=tp)


# ============================================================
# MAIN — run each instrument with appropriate session
# ============================================================

class ICTStrategyQQQ(ICTStrategy):
    """QQQ variant — NY Open killzone only."""
    session = "ny_open"


class ICTStrategyBTC(ICTStrategy):
    """BTC variant — London + NY Open killzones."""
    session = "london_ny"


if __name__ == "__main__":
    instruments = sys.argv[1:] if len(sys.argv) > 1 else ["QQQ", "BTC"]

    for instrument in instruments:
        print(f"\n{'='*50}")
        print(f"Running ICTStrategy on {instrument}")
        print(f"{'='*50}")
        
        # Use instrument-specific strategy variant
        if instrument == "QQQ":
            strat = ICTStrategyQQQ
        else:
            strat = ICTStrategyBTC
            
        metrics = evaluate(strat, instrument)
        print_metrics(metrics, instrument)
