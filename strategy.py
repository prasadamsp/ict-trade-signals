"""
strategy.py — AGENT EDITS THIS FILE.

OB Specialist: Order Block detection with CE entry, killzone filter, trend filter.
Bullish OB = last bearish candle before a strong N-bar bullish move.
Entry at OB 50% (Consequent Encroachment).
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
    return (100 - 100 / (1 + rs)).fillna(50).values


def detect_bullish_ob(open_: np.ndarray, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray,
                      move_bars: int = 5,
                      move_threshold: float = 0.005) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bullish Order Block: last bearish candle before a strong N-bar bullish move.
    
    Returns:
        ob_active: bool array, True when a bullish OB is active (not yet invalidated)
        ob_high:   high of the OB candle (for invalidation check)
        ob_low:    low of the OB candle (for SL placement)
    
    Detection logic:
    - At bar i, look back move_bars bars
    - If the cumulative move from bar i-move_bars to bar i is bullish and > threshold
    - Then the last bearish candle within that window is the OB
    - OB is valid until price closes BELOW ob_low (invalidation)
    """
    n = len(close)
    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    
    ob_active = np.zeros(n, dtype=bool)
    ob_high_arr = np.zeros(n, dtype=float)
    ob_low_arr = np.zeros(n, dtype=float)
    ob_mid_arr = np.zeros(n, dtype=float)
    
    # Track current active OB
    current_ob_high = 0.0
    current_ob_low = 0.0
    current_ob_mid = 0.0
    current_ob_valid = False
    
    for i in range(move_bars + 1, n):
        # Check if current price invalidates the OB
        if current_ob_valid and c.iloc[i] < current_ob_low:
            current_ob_valid = False
        
        # Try to detect a new OB
        # Look at the move from i-move_bars to i
        start_price = c.iloc[i - move_bars]
        end_price = c.iloc[i]
        move = (end_price - start_price) / (start_price + 1e-10)
        
        if move >= move_threshold:
            # Strong bullish move — find the last bearish candle in the window
            last_bear_idx = -1
            for j in range(i - move_bars, i):
                if c.iloc[j] < o.iloc[j]:  # bearish candle
                    last_bear_idx = j
            
            if last_bear_idx >= 0:
                new_ob_high = h.iloc[last_bear_idx]
                new_ob_low = l.iloc[last_bear_idx]
                new_ob_mid = (new_ob_high + new_ob_low) / 2.0
                
                # Only update if this is a fresh/better OB
                # (higher low = more recent structure)
                if not current_ob_valid or new_ob_low > current_ob_low:
                    current_ob_high = new_ob_high
                    current_ob_low = new_ob_low
                    current_ob_mid = new_ob_mid
                    current_ob_valid = True
        
        if current_ob_valid:
            ob_active[i] = True
            ob_high_arr[i] = current_ob_high
            ob_low_arr[i] = current_ob_low
            ob_mid_arr[i] = current_ob_mid
    
    return ob_active, ob_high_arr, ob_low_arr, ob_mid_arr


def detect_bearish_ob(open_: np.ndarray, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray,
                      move_bars: int = 5,
                      move_threshold: float = 0.005) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Bearish Order Block: last bullish candle before a strong N-bar bearish move.
    OB is invalidated when price closes ABOVE ob_high.
    """
    n = len(close)
    o = pd.Series(open_)
    h = pd.Series(high)
    l = pd.Series(low)
    c = pd.Series(close)
    
    ob_active = np.zeros(n, dtype=bool)
    ob_high_arr = np.zeros(n, dtype=float)
    ob_low_arr = np.zeros(n, dtype=float)
    ob_mid_arr = np.zeros(n, dtype=float)
    
    current_ob_high = 0.0
    current_ob_low = 0.0
    current_ob_mid = 0.0
    current_ob_valid = False
    
    for i in range(move_bars + 1, n):
        # Invalidation: price closes above OB high
        if current_ob_valid and c.iloc[i] > current_ob_high:
            current_ob_valid = False
        
        start_price = c.iloc[i - move_bars]
        end_price = c.iloc[i]
        move = (start_price - end_price) / (start_price + 1e-10)
        
        if move >= move_threshold:
            # Strong bearish move — find the last bullish candle in the window
            last_bull_idx = -1
            for j in range(i - move_bars, i):
                if c.iloc[j] > o.iloc[j]:  # bullish candle
                    last_bull_idx = j
            
            if last_bull_idx >= 0:
                new_ob_high = h.iloc[last_bull_idx]
                new_ob_low = l.iloc[last_bull_idx]
                new_ob_mid = (new_ob_high + new_ob_low) / 2.0
                
                if not current_ob_valid or new_ob_high < current_ob_high:
                    current_ob_high = new_ob_high
                    current_ob_low = new_ob_low
                    current_ob_mid = new_ob_mid
                    current_ob_valid = True
        
        if current_ob_valid:
            ob_active[i] = True
            ob_high_arr[i] = current_ob_high
            ob_low_arr[i] = current_ob_low
            ob_mid_arr[i] = current_ob_mid
    
    return ob_active, ob_high_arr, ob_low_arr, ob_mid_arr


class ICTStrategy(Strategy):
    """
    Order Block strategy:
    - Detect bullish/bearish OBs (last opposing candle before strong move)
    - Enter when price retraces INTO the OB zone (between OB low and OB high)
    - Use CE (50% level) as reference
    - NY Open killzone filter
    - EMA trend filter
    - ATR-based stops
    """

    # ── Parameters ─────────────────────────────────────────────────
    ob_move_bars      = 5       # bars to measure the move that created OB
    ob_move_threshold = 0.003   # min move size to qualify as OB-creating move
    atr_period        = 14      # ATR period
    atr_sl_mult       = 1.5     # SL = OB low - ATR * mult (for longs)
    rr_ratio          = 2.0     # TP = entry + RR * risk
    trend_period      = 100     # EMA for trend filter
    session           = "ny_open"
    rsi_period        = 14
    rsi_oversold      = 55      # RSI must be below this for longs (relaxed)
    rsi_overbought    = 45      # RSI must be above this for shorts (relaxed)
    # ───────────────────────────────────────────────────────────────

    def init(self):
        idx = self.data.df.index
        _session_mask = make_session_mask(idx, self.session)
        self.in_session = self.I(lambda x: x, _session_mask,
                                 name="Session", overlay=False)

        # Trend EMA
        self.trend_ema = self.I(compute_ema, self.data.Close, self.trend_period,
                                name="Trend EMA", overlay=True)

        # ATR
        self.atr = self.I(compute_atr,
                          self.data.High, self.data.Low, self.data.Close, self.atr_period,
                          name="ATR", overlay=False)

        # RSI
        self.rsi = self.I(compute_rsi, self.data.Close, self.rsi_period,
                          name="RSI", overlay=False)

        # Order Blocks — precompute all arrays
        (bull_ob_active, bull_ob_high, bull_ob_low, bull_ob_mid) = detect_bullish_ob(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            self.ob_move_bars, self.ob_move_threshold
        )
        (bear_ob_active, bear_ob_high, bear_ob_low, bear_ob_mid) = detect_bearish_ob(
            self.data.Open, self.data.High, self.data.Low, self.data.Close,
            self.ob_move_bars, self.ob_move_threshold
        )

        self.bull_ob_active = self.I(lambda x: x, bull_ob_active, name="Bull OB Active", overlay=False)
        self.bull_ob_high   = self.I(lambda x: x, bull_ob_high,   name="Bull OB High",   overlay=True)
        self.bull_ob_low    = self.I(lambda x: x, bull_ob_low,    name="Bull OB Low",    overlay=True)
        self.bull_ob_mid    = self.I(lambda x: x, bull_ob_mid,    name="Bull OB Mid",    overlay=True)

        self.bear_ob_active = self.I(lambda x: x, bear_ob_active, name="Bear OB Active", overlay=False)
        self.bear_ob_high   = self.I(lambda x: x, bear_ob_high,   name="Bear OB High",   overlay=True)
        self.bear_ob_low    = self.I(lambda x: x, bear_ob_low,    name="Bear OB Low",    overlay=True)
        self.bear_ob_mid    = self.I(lambda x: x, bear_ob_mid,    name="Bear OB Mid",    overlay=True)

    def next(self):
        if self.position:
            return

        price    = self.data.Close[-1]
        atr      = self.atr[-1]
        if atr <= 0:
            return

        in_sess  = self.in_session[-1]
        if not in_sess:
            return

        ema      = self.trend_ema[-1]
        rsi      = self.rsi[-1]

        # ── LONG: price retraces into bullish OB zone ─────────────────
        if self.bull_ob_active[-1]:
            ob_h = self.bull_ob_high[-1]
            ob_l = self.bull_ob_low[-1]
            ob_m = self.bull_ob_mid[-1]

            # Price must be inside or just above the OB zone
            # Enter when price is at or below CE (mid) of OB but above OB low
            in_ob_zone = (price >= ob_l) and (price <= ob_h)
            
            # Trend: price above EMA (uptrend) — we want to buy dips
            above_ema = price > ema * 0.99  # slight tolerance
            
            # RSI not overbought
            rsi_ok = rsi < self.rsi_oversold

            if in_ob_zone and above_ema and rsi_ok:
                sl = ob_l - atr * self.atr_sl_mult
                risk = price - sl
                if risk <= 0:
                    return
                tp = price + risk * self.rr_ratio
                
                # Validate order
                if sl > 0 and sl < price and tp > price:
                    self.buy(sl=sl, tp=tp)

        # ── SHORT: price retraces into bearish OB zone ───────────────
        elif self.bear_ob_active[-1]:
            ob_h = self.bear_ob_high[-1]
            ob_l = self.bear_ob_low[-1]
            ob_m = self.bear_ob_mid[-1]

            in_ob_zone = (price >= ob_l) and (price <= ob_h)
            
            below_ema = price < ema * 1.01
            rsi_ok = rsi > self.rsi_overbought

            if in_ob_zone and below_ema and rsi_ok:
                sl = ob_h + atr * self.atr_sl_mult
                risk = sl - price
                if risk <= 0:
                    return
                tp = price - risk * self.rr_ratio
                
                if sl > price and tp > 0 and tp < price:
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
