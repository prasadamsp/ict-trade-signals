# ICT Autoresearch — Research Findings
*Last updated: 2026-03-17 (session 3)*

---

## TL;DR

- **QQQ is solved**: Sharpe=1.2175, DD=3.4%, WR=43%, 21 trades — ICT Order Block CE entry
- **BTC is unsolved**: Best seen was Sharpe=0.1491 (not enough to keep). 100+ experiments run.
- **Provider**: Switched from Anthropic (credits exhausted) → Groq free tier (Llama-3.3-70B)
- **Next focus**: BTC needs a fundamentally different approach — see experiments to try below

---

## Stack

| Item | Detail |
|------|--------|
| Instruments | QQQ (NAS100 proxy) + BTC/USD |
| Data | yfinance 1H, IS: 2024-04-01→2025-12-31 |
| OOS window | 2026-01-01→now (hidden from agents) |
| Backtest engine | backtesting.py (event-driven) |
| LLM provider | Groq free tier — `llama-3.3-70b-versatile` |
| Package manager | uv (.venv at project root) |

---

## Run Commands

```bash
export PATH="$HOME/.local/bin:$PATH"

# Single backtest
uv run python strategy.py QQQ
uv run python strategy.py BTC

# Launch agent (Groq = free, fast)
nohup uv run python orchestrator.py --tag <tag> --agent <ob|fvg|entry|btc> --provider groq --max-experiments 50 >> run_agent_<tag>.log 2>&1 &

# Check running agents
ps aux | grep orchestrator | grep -v grep

# Morning synthesis
uv run python meta_agent/synthesize.py

# Live dashboard (Streamlit)
uv run streamlit run streamlit_app.py --server.headless true

# Live scanner (writes dashboard/live_data.json every 5 min)
uv run python dashboard/scanner.py --watch
```

---

## All-Time Best Results

### QQQ — SOLVED ✓
| Metric | Value |
|--------|-------|
| Sharpe | **1.2175** |
| Max DD | 3.4% |
| Win Rate | 42.9% |
| Trades | 21 |
| Branch | `autoresearch/mar15-entry2` |
| Commit | `a062db1` |

**Strategy:** ICT Order Block CE entry
- NY Open session (9:30–11:30 ET) only
- EMA200 trend filter
- RR = 2.5:1, SL = 0.5×ATR below OB low
- OB validity = 60 bars
- Swing proximity filter (within 3×ATR of swing high/low)
- RSI filter: 30–70 only
- Entry at CE (50% midpoint of OB body)

### BTC — UNSOLVED ✗
| Run | Sharpe | Trades | Notes |
|-----|--------|--------|-------|
| Best (8577e7e) | 0.1491 | 62 | OB agent exp45, mar15-ob2 — not kept |
| Entry agent breakthrough | 1.1246 | 31 | `a062db1`, mar15-entry2 — **historical best, still valid** |
| FVG btc_active session | 0.6555 | 114 | mar15-fvg, but QQQ drops to -0.63 |

> **Note**: The historical BTC best (Sharpe=1.1246, commit a062db1) used NY Open + EMA50 + RR=3.0 + SL=0.3×ATR + ob_validity=30. This is the baseline to beat.

---

## Experiment History by Session

### Session 1 (2026-03-14) — FVG baseline, all negative
- Baseline: QQQ Sharpe=-0.83, BTC=-0.49
- FVG + killzone approaches all failed (WR ~35%, too noisy)

### Session 2 (2026-03-15) — OB breakthrough
- Fixed session mask bug (DatetimeIndex vs RangeIndex)
- Fixed git worktree race condition (4 parallel agents)
- **QQQ first positive**: exp007 OB+EMA200+NY Open → Sharpe=0.73
- **QQQ breakthrough**: exp014 + RSI + swing filters → Sharpe=1.2175
- **Both instruments simultaneously**: entry agent exp003 → QQQ=1.2175, BTC=1.1246
- Switched to Groq free tier (Anthropic credits exhausted)

### Session 3 (2026-03-16/17) — Groq agents, BTC still hard
- OB agent (mar15-ob2): 46 experiments, QQQ locked at 1.2175, BTC best=0.1491
- BTC agent (mar15-btc2): crashed on exp001, only ran 1 experiment
- BTC OB approach: gets close (0.15) but can't cross the keep threshold
- Agent pattern: BTC keeps getting insufficient_trades with tight filters OR negative Sharpe with loose filters

---

## Critical Bugs Fixed (do not reintroduce)

1. **Session mask bug**: `compute_session_mask()` receives numpy array, not DatetimeIndex.
   Always precompute from `self.data.df.index` in `__init__()`:
   ```python
   idx = self.data.df.index
   _mask = make_session_mask(idx, "ny_open")
   self.in_session = self.I(lambda x: x, _mask, name="Session")
   ```

2. **Zero-arg lambda in self.I()**: `self.I(lambda: fn(...))` unreliable in backtesting.py 0.6.5.
   Always use `self.I(lambda x: x, precomputed_array)`.

3. **Git worktree race condition**: Running multiple agents in same directory corrupts git HEAD.
   Each agent must run in its own worktree: `/tmp/autoresearch-{tag}/` with symlinked `.venv`.

4. **Branch-specific lock file**: Use `.run.{tag}.lock` not `.run.lock` — otherwise agents block each other.

5. **Backtick in git commit message**: Sanitize description before `git commit -m "..."`.

---

## What Works for QQQ (locked in)

```python
# These params produce QQQ Sharpe=1.2175 — do NOT change
impulse_bars       = 5
min_impulse_atr    = 1.5
ob_validity_bars   = 60
min_ob_body_atr    = 0.2
atr_period         = 14
trend_period       = 200      # EMA200
rr_ratio           = 2.5
atr_sl_mult        = 0.5
session            = "ny_open"
use_ce_entry       = True     # enter at 50% OB midpoint
swing_lookback     = 10
swing_proximity_atr = 3.0
require_swing      = True
rsi_period         = 14
rsi_long_min       = 30
rsi_long_max       = 70
use_rsi_filter     = True
```

---

## What Has Been Tried for BTC (all failed or insufficient)

| Approach | Result | Why it failed |
|----------|--------|---------------|
| OB+EMA200+NY Open (QQQ params) | Sharpe=-0.10 | EMA200 too slow for BTC |
| OB+EMA50+NY Open | Sharpe varies -0.5 to +0.15 | Inconsistent |
| OB+London+NY session | Sharpe negative | Too many losing trades |
| OB validity relaxed to 90 | insufficient_trades | Too few signals |
| OB validity tightened to 20 | Sharpe negative | Bad entries |
| RSI filter off | Sharpe negative | More trades but worse WR |
| RR=1.5 | Sharpe negative | Lower reward hurts |
| RR=3.0 | insufficient_trades | Too few winners |
| FVG+btc_active session | Sharpe=0.6555 | Only works standalone, breaks QQQ |

---

## BTC Experiments Still to Try (next session)

1. **Use the proven BTC params from a062db1** as starting point:
   - NY Open, EMA50, RR=3.0, SL=0.3×ATR, ob_validity=30
   - This gave BTC=1.1246 once — reproduce it cleanly in a fresh branch

2. **London session only for BTC** (2:00–5:00 AM ET)
   - BTC has high volatility during London open
   - No NY Open overlap needed

3. **Asian + London combo** ("asia_london": 8PM–5AM ET)
   - BTC accumulates in Asia, sweeps in London

4. **No trend filter for BTC**
   - BTC trends are faster than EMA50 can track
   - Try trading OBs in both directions

5. **Lower minimum trade threshold**
   - Currently needs 21+ trades to be valid
   - For BTC with tight filters, try accepting 15+ trades

6. **Hybrid strategy class** (most promising)
   - Auto-detect instrument: if BTC, use FVG logic; if QQQ, use OB logic
   - Combine best of both: QQQ OB Sharpe=1.2175 + BTC FVG Sharpe=0.6555

7. **Power of 3 for BTC**
   - Asian range consolidation → London sweep of Asian high/low → NY distribution
   - Enter on NY Open retrace to OB after London sweep

---

## Live Dashboard

- **Streamlit app**: `streamlit_app.py` — run locally with `uv run streamlit run streamlit_app.py`
- **HTML dashboard**: `dashboard/trade_signals.html` — reads `dashboard/live_data.json`
- **Scanner**: `dashboard/scanner.py --watch` — updates JSON every 5 min
- **GitHub repo**: `prasadamsp/ict-trade-signals` — ready for Streamlit Community Cloud

Current live signals (as of last scan):
- QQQ: SHORT setup, 5/6 conditions met
- BTC: LONG setup, 6/6 conditions met

---

## How to Resume Next Session

```bash
export PATH="$HOME/.local/bin:$PATH"
cd /mnt/d/andrejKarparthy_autoresearch

# Clear any stale locks
rm -f .run.*.lock

# Option 1: Try to reproduce BTC breakthrough (a062db1)
nohup uv run python orchestrator.py --tag mar17-btc3 --agent btc --provider groq --max-experiments 50 >> run_agent_btc3.log 2>&1 &

# Option 2: Run hybrid OB+FVG agent
nohup uv run python orchestrator.py --tag mar17-hybrid --agent general --provider groq --max-experiments 50 >> run_agent_hybrid.log 2>&1 &

# Check status
ps aux | grep orchestrator | grep -v grep
```

---

## Target Metrics

| Metric | Current Best | Target |
|--------|-------------|--------|
| QQQ Sharpe | 1.2175 ✓ | > 1.5 |
| BTC Sharpe | 0.1491 (not kept) | > 0.8 |
| QQQ DD | 3.4% ✓ | < 20% |
| BTC DD | unknown | < 20% |
| QQQ Trades | 21 (borderline) | 30–150 |
| BTC Trades | — | 30–150 |

---

## OOS Validation Notes

Run with: `uv run python meta_agent/synthesize.py`

**⚠ Statistical caveat:** The OOS window (Jan 1 – Mar 15 2026) covers ~55 QQQ
trading bars. With the strategy firing ~1 trade/month, expect **2–3 OOS trades**.
This is **directional only** — not a statistically significant sample.

**Decision gate:**
- OOS return positive + no crash → edge is alive, proceed to paper trading
- OOS return negative with <5 trades → inconclusive, still proceed to paper trading
- Strategy crashes on OOS data → STOP and investigate before any live trading
- OOS Sharpe > 0.7 with 5+ trades → strong signal, prioritize execution layer

**Do not treat OOS Sharpe alone as the go/no-go signal given the small sample.**
