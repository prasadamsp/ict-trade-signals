# ICT Autoresearch — Research Program

This is an experiment to have an AI agent autonomously discover the best
ICT (Inner Circle Trader) trading algorithm for QQQ (NAS100) and BTC/USD.

---

## Setup

To begin a new research session:

1. **Agree on a run tag** — propose a tag based on today's date (e.g. `mar14`).
   Branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from master.
3. **Read the in-scope files** — read these for full context:
   - `market.py` — fixed constants, data, evaluation harness. Do NOT modify.
   - `strategy.py` — the file you modify. All ICT signal logic lives here.
4. **Prepare data** (first time only): `python market.py`
   This downloads QQQ and BTC hourly data and caches it to `~/.cache/ict-research/`.
5. **Initialize results.tsv** — create with just the header row (see format below).
6. **Confirm setup** and kick off experimentation.

---

## ICT Concept Reference

You are implementing ICT (Inner Circle Trader) methodology concepts.
These are the core building blocks — use, combine, and refine them.

### Killzones (high-probability time windows in US Eastern Time)
- **Asian Open**:    8:00 PM – 12:00 AM  (BTC most relevant)
- **London Open**:   2:00 AM –  5:00 AM  (strong for BTC, pre-market QQQ)
- **NY Open**:       9:30 AM – 11:30 AM  ← PRIMARY for QQQ
- **NY Lunch**:     12:00 PM –  1:00 PM  (often reversal)
- **NY Close**:      3:00 PM –  4:00 PM

### Fair Value Gaps (FVG / Imbalance)
- **Bullish FVG**: 3-candle pattern where candle[i].Low > candle[i-2].High
  → Gap left behind by a strong bullish move. Price tends to return to fill it.
  → Enter LONG when price retraces INTO the FVG zone (between i-2 high and i low)
- **Bearish FVG**: candle[i].High < candle[i-2].Low
  → Enter SHORT when price retraces into the bearish FVG

### Order Blocks (OB)
- **Bullish OB**: Last BEARISH candle before a significant bullish move
  → The candle's High–Low range becomes the OB zone
  → Price often returns to this zone before continuing higher → buy there
- **Bearish OB**: Last BULLISH candle before a significant bearish move
  → Price often returns to this zone before continuing lower → sell there
- Key: OBs are strongest when combined with FVGs and killzones

### Liquidity (BSL / SSL)
- **Buy-Side Liquidity (BSL)**: Cluster of buy stops above a swing high
  → Smart money sweeps BSL, then reverses DOWN → short setup
- **Sell-Side Liquidity (SSL)**: Cluster of sell stops below a swing low
  → Smart money sweeps SSL, then reverses UP → long setup
- **Liquidity sweep entry**: Enter after the sweep candle closes (confirmation)

### Market Structure
- **Break of Structure (BOS)**: Price breaks above/below a previous swing high/low
  → Confirms existing trend direction
- **Change of Character (CHoCH)**: First opposite BOS — potential trend reversal
  → Use for counter-trend entries with tight stops
- **Higher Highs / Higher Lows**: Bullish structure
- **Lower Highs / Lower Lows**: Bearish structure

### Optimal Trade Entry (OTE)
- After a significant swing, price often retraces to 61.8%–78.6% Fibonacci level
- This is the OTE zone — the "sweet spot" for trend continuation entries
- Use `ote_levels(swing_high, swing_low, direction)` from market.py

### Premium / Discount
- **Discount**: Below the 50% level of a range → buy zone
- **Premium**: Above the 50% level → sell zone
- Only buy in discount, only sell in premium (ICT rule)

### Power of 3 (PO3)
- **Accumulation**: Asian session — range builds (false moves)
- **Manipulation**: London open — liquidity sweep (stop hunt)
- **Distribution**: NY open — real directional move begins
- Best trade: enter at end of manipulation, target distribution move

### New Day Opening Gap (NDOG) / New Week Opening Gap (NWOG)
- Gap between prior close and current open (especially Sunday open for BTC)
- Strong magnet for price — often filled before the real move begins

---

## CRITICAL: Session Mask Pattern

When computing session/killzone masks in `init()`, you MUST use the DataFrame index,
NOT the Close array. `self.data.Close` passed to `self.I()` is a numpy array with no
DatetimeIndex — accessing `.hour` on it will silently return all-True (broken).

**CORRECT pattern (always use this):**
```python
def init(self):
    idx = self.data.df.index                          # DatetimeIndex in US/Eastern
    _mask = make_session_mask(idx, "ny_open")         # compute from index
    self.in_session = self.I(lambda x: x, _mask,     # pass via identity lambda
                             name="Session", overlay=False)
```

**WRONG pattern (DO NOT USE):**
```python
self.in_session = self.I(compute_session_mask, self.data.Close, "ny_open")  # BROKEN
self.in_session = self.I(lambda: session_fn(self.data.df), ...)              # BROKEN
```

The same pattern applies for all precomputed arrays — compute them first in init()
from `self.data.df`, then pass via `self.I(lambda x: x, precomputed_array)`.

---

## Experimentation Rules

**What you CAN modify:** Everything in `strategy.py`.
- ICT signal functions (detect_bullish_fvg, detect_bearish_ob, etc.)
- Strategy class parameters (fvg_threshold, ob_lookback, rr_ratio, etc.)
- The `init()` method — add/remove indicators
- The `next()` method — change entry/exit logic entirely
- Add new signal functions above the class

**What you CANNOT do:**
- Modify `market.py` — it is read-only
- Import new packages not in pyproject.toml
- Use future data (no look-ahead: never use `.shift(-N)` with negative N)
- Modify the evaluation harness

**The goal:** Maximize **Sharpe ratio** on both QQQ and BTC.
Since the time window is fixed, focus on quality over quantity.
A strategy with Sharpe > 1.5 and max drawdown < 20% is excellent.
A strategy with < 20 trades is invalid (status: insufficient_trades).

**Simplicity criterion** (same as autoresearch):
- Small improvement + ugly complexity = not worth it
- Small improvement + simpler code = KEEP
- Same performance + much simpler code = KEEP
- Clean code > clever code

---

## Experiment Loop

LOOP FOREVER:

1. Check git state: `git log --oneline -10`
2. Read results.tsv to understand what's been tried
3. Form a hypothesis: what ICT concept or combination might improve Sharpe?
4. Modify `strategy.py` directly
5. Commit: `git add strategy.py && git commit -m "<description>"`
6. Run: `python strategy.py QQQ > run_QQQ.log 2>&1`
7. Run: `python strategy.py BTC > run_BTC.log 2>&1`
8. Parse results: `grep "^sharpe:\|^num_trades:\|^status:" run_QQQ.log run_BTC.log`
9. Log to results.tsv
10. Decide keep/discard:
    - KEEP if Sharpe improves on either instrument (or simplifies code equally)
    - DISCARD: `git revert HEAD --no-edit` (restore to last keep)
11. Report what you found, then loop

---

## Output Format

After each run, `strategy.py` prints:
```
---
instrument:      QQQ
sharpe:          1.234567
max_dd_pct:      12.3400
win_rate:        58.2300
num_trades:      145
profit_factor:   1.6700
return_pct:      34.5600
status:          ok
```

---

## results.tsv Format

Tab-separated. DO NOT use commas in descriptions (they break parsing).
Columns: `commit  instrument  sharpe  max_dd_pct  win_rate  num_trades  profit_factor  return_pct  status  description`

Example:
```
commit	instrument	sharpe	max_dd_pct	win_rate	num_trades	profit_factor	return_pct	status	description
a1b2c3d	QQQ	0.452300	18.3400	48.2800	67	1.1200	12.3400	ok	baseline: FVG + OB + NY Open
a1b2c3d	BTC	0.234100	24.1200	44.5600	89	1.0500	8.9000	ok	baseline: FVG + OB + NY Open
b2c3d4e	QQQ	0.612100	15.2200	52.3400	82	1.2800	18.7600	keep	add liquidity sweep confirmation
b2c3d4e	BTC	0.389200	21.0100	47.8900	103	1.1900	14.2300	keep	add liquidity sweep confirmation
c3d4e5f	QQQ	0.000000	0.0000	0.0000	0	0.0000	0.0000	insufficient_trades	OTE entry only (too selective)
```

---

## Research Hypotheses to Try

Prioritize these experiments (roughly in order of expected impact):

1. **Liquidity sweep + reversal** — enter only after SSL/BSL sweep, not on FVG alone
2. **NY Open only** — restrict entries to 9:30–10:30 AM ET, ignore other sessions
3. **OTE entry** — wait for price to retrace to 61.8%–78.6% fib before entering
4. **Power of 3** — enter at end of London manipulation into NY distribution
5. **CHoCH + OB** — change of character combined with order block retest
6. **Multi-timeframe confluence** — require 1H and 4H structure alignment
7. **NDOG fill** — trade the gap fill at market open before the real move
8. **Tighter stops** — reduce SL to 1.0 ATR (higher win rate, lower RR)
9. **Asymmetric RR** — 3:1 or 4:1 (fewer trades, higher reward)
10. **BTC-specific** — Asian range sweep into London open (works well on BTC)

---

## Meta Notes

- The best ICT setups are HIGH SELECTIVITY — few but very clean entries
- If you have 200+ trades with Sharpe 0.5, try being more selective (10x criteria)
- If you have 15 trades with Sharpe 2.5, it's statistically invalid — need more trades
- Aim for 30–150 trades per instrument per year for valid statistics
- QQQ and BTC behave differently — a strategy optimized for one may not work for the other
- Cross-instrument strategies (work on both) are more robust and preferred
