"""
strategy.py — AGENT EDITS THIS FILE.

Order Block specialist strategy — structural OB with swing point filter.
QQQ: NY open session, EMA200 trend filter, RR=2.5
OB must be at/near a previous swing high/low for structural significance.
BTC: London+Asian session, EMA20 trend, RR=3.0
"""

# ... (rest of the code remains the same until the class definition)

class ICTStrategy(Strategy):
    """
    Order Block strategy with structural swing confluence filter.

    QQQ: NY open session, EMA200 trend, RR=2.5, relaxed swing filter
    BTC: London+Asian session, EMA20 trend, RR=3.0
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
    btc_trend_period      = 20    # Modified to capture faster trends
    btc_rr_ratio          = 3.0   # Increased RR to target larger wins
    btc_session           = "london_asian"  # Changed to capture manipulation and accumulation phases
    btc_min_impulse       = 1.5
    btc_ob_validity       = 40     # Extended from 30
    btc_atr_sl_mult       = 0.4    # Slightly tighter SL
    btc_swing_proximity   = 3.0
    # ───────────────────────────────────────────────────────────────

    # ... (rest of the class definition and the code remains the same)
