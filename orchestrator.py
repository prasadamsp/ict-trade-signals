"""
orchestrator.py — Autonomous ICT research agent loop.

This script runs the Claude API in a loop to autonomously experiment
with ICT trading strategies. It manages git, runs backtests, logs results,
and keeps or discards experiments.

Usage:
  python orchestrator.py --tag mar14 --instrument QQQ BTC --agent ob
  python orchestrator.py --tag mar14   (defaults: both instruments, general agent)

Agents:
  general  — reads program.md (default)
  ob       — reads agents/ob/program.md (Order Block specialist)
  fvg      — reads agents/fvg/program.md (FVG specialist)
  entry    — reads agents/entry/program.md (Entry/timing specialist)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# CONFIG
# ============================================================

MODEL       = "claude-sonnet-4-6"
MAX_TOKENS  = 8096
MIN_SHARPE_IMPROVEMENT = 0.01   # must improve by at least this to "keep"
LOCKFILE    = None  # set per-tag in run_research_loop

# ============================================================
# GIT UTILITIES
# ============================================================

def git(cmd: str, check: bool = True) -> str:
    """Run a git command and return stdout."""
    result = subprocess.run(
        f"git {cmd}", shell=True, capture_output=True, text=True
    )
    if check and result.returncode != 0:
        print(f"[git ERROR] git {cmd}\n{result.stderr}")
        if check:
            raise RuntimeError(f"git {cmd} failed: {result.stderr}")
    return result.stdout.strip()


def current_commit() -> str:
    return git("rev-parse --short HEAD")


def last_keep_commit(results_path: Path) -> str | None:
    """Find the most recent 'keep' commit from results.tsv."""
    if not results_path.exists():
        return None
    lines = results_path.read_text().strip().split("\n")
    for line in reversed(lines[1:]):  # skip header
        parts = line.split("\t")
        if len(parts) >= 9 and parts[8] == "keep":
            return parts[0]
    return None


def setup_branch(tag: str) -> str:
    """Create and checkout the research branch."""
    branch = f"autoresearch/{tag}"
    existing = git("branch --list " + branch)
    if existing:
        print(f"[orchestrator] Branch {branch} already exists — resuming.")
        git(f"checkout {branch}")
    else:
        git(f"checkout -b {branch}")
        print(f"[orchestrator] Created branch: {branch}")
    return branch


# ============================================================
# RESULTS LOGGING
# ============================================================

RESULTS_HEADER = "commit\tinstrument\tsharpe\tmax_dd_pct\twin_rate\tnum_trades\tprofit_factor\treturn_pct\tstatus\tdescription\n"


def init_results(results_path: Path) -> None:
    if not results_path.exists():
        results_path.write_text(RESULTS_HEADER)
        print(f"[orchestrator] Initialized {results_path}")


def log_result(results_path: Path, commit: str, instrument: str,
               metrics: dict, description: str) -> None:
    """Append one experiment row to results.tsv."""
    # Sanitize description (no tabs)
    description = description.replace("\t", " ").replace("\n", " ")[:120]

    row = (
        f"{commit}\t{instrument}\t"
        f"{metrics.get('sharpe', 0.0):.6f}\t"
        f"{metrics.get('max_dd_pct', 0.0):.4f}\t"
        f"{metrics.get('win_rate', 0.0):.4f}\t"
        f"{metrics.get('num_trades', 0)}\t"
        f"{metrics.get('profit_factor', 0.0):.4f}\t"
        f"{metrics.get('return_pct', 0.0):.4f}\t"
        f"{metrics.get('status', 'crash')}\t"
        f"{description}\n"
    )
    with open(results_path, "a") as f:
        f.write(row)


def best_sharpe(results_path: Path, instrument: str) -> float:
    """Return the best Sharpe seen so far for this instrument."""
    if not results_path.exists():
        return 0.0
    lines = results_path.read_text().strip().split("\n")
    best = 0.0
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) >= 9 and parts[1] == instrument and parts[8] in ("keep", "ok"):
            try:
                best = max(best, float(parts[2]))
            except ValueError:
                pass
    return best


# ============================================================
# BACKTEST RUNNER
# ============================================================

def run_backtest(instrument: str) -> dict:
    """
    Run strategy.py for one instrument and parse metrics from stdout.
    Returns metrics dict.
    """
    log_file = f"run_{instrument}.log"
    cmd = f"{sys.executable} strategy.py {instrument}"

    print(f"  [run] python strategy.py {instrument} ...", end="", flush=True)
    t0 = time.time()
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=300
    )
    elapsed = time.time() - t0

    with open(log_file, "w") as f:
        f.write(result.stdout)
        if result.stderr:
            f.write("\n=== STDERR ===\n")
            f.write(result.stderr)

    if result.returncode != 0:
        print(f" CRASH ({elapsed:.1f}s)")
        return {"status": "crash", "sharpe": 0.0, "max_dd_pct": 0.0,
                "win_rate": 0.0, "num_trades": 0, "profit_factor": 0.0,
                "return_pct": 0.0, "error": result.stderr[:200]}

    # Parse metrics from stdout
    metrics = {"status": "crash", "sharpe": 0.0, "max_dd_pct": 0.0,
               "win_rate": 0.0, "num_trades": 0, "profit_factor": 0.0,
               "return_pct": 0.0}
    for line in result.stdout.splitlines():
        for key in ("sharpe", "max_dd_pct", "win_rate", "profit_factor", "return_pct"):
            if line.startswith(f"{key}:"):
                try:
                    metrics[key] = float(line.split(":")[1].strip())
                except ValueError:
                    pass
        if line.startswith("num_trades:"):
            try:
                metrics["num_trades"] = int(line.split(":")[1].strip())
            except ValueError:
                pass
        if line.startswith("status:"):
            metrics["status"] = line.split(":")[1].strip()

    status_icon = "✓" if metrics["status"] == "ok" else "✗"
    print(f" {status_icon} sharpe={metrics['sharpe']:.4f} trades={metrics['num_trades']} ({elapsed:.1f}s)")
    return metrics


# ============================================================
# CLAUDE AGENT
# ============================================================

def build_prompt(program_md: str, strategy_py: str,
                 results_tsv: str, recent_logs: str) -> str:
    return f"""## Research Program (program.md)

{program_md}

## Current strategy.py

```python
{strategy_py}
```

## Experiment Results So Far (results.tsv)

{results_tsv if results_tsv else "No experiments yet — this is the first run."}

## Recent Run Logs

{recent_logs if recent_logs else "No logs yet."}

---

Based on the above, propose your next experiment. Think step by step:
1. What has worked / what hasn't?
2. Which ICT concept should we test next?
3. What specific change will you make and why?

Then provide the COMPLETE updated strategy.py in a single ```python code block.
The code block must contain the entire file — not just the changed parts.
"""


def extract_strategy_code(response_text: str) -> str | None:
    """Extract the first Python code block from Claude's response."""
    pattern = r"```python\s*\n(.*?)```"
    match = re.search(pattern, response_text, re.DOTALL)
    if match:
        return match.group(1)
    # Fallback: try without language specifier
    match = re.search(r"```\s*\n(.*?)```", response_text, re.DOTALL)
    return match.group(1) if match else None


def extract_description(response_text: str) -> str:
    """Extract a 1-line experiment description from Claude's response."""
    # Look for numbered list item or the line before the code block
    lines = response_text.split("\n")
    for line in lines:
        line = line.strip()
        if len(line) > 20 and not line.startswith("```") and not line.startswith("#"):
            # Take first substantive line as description
            return line[:120]
    return "agent experiment"


def call_claude(client: anthropic.Anthropic, program_md: str,
                strategy_py: str, results_tsv: str, recent_logs: str,
                experiment_num: int) -> tuple[str, str]:
    """
    Call Claude API and return (new_strategy_py, description).
    """
    print(f"\n[claude] Calling {MODEL} for experiment #{experiment_num} ...")

    prompt = build_prompt(program_md, strategy_py, results_tsv, recent_logs)

    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=(
            "You are an expert ICT (Inner Circle Trader) algorithm researcher. "
            "Your goal is to maximize the Sharpe ratio of the trading strategy "
            "on QQQ (NASDAQ-100) and BTC/USD for IC Markets CFD trading. "
            "You modify strategy.py only — never market.py. "
            "Always respond with the COMPLETE updated strategy.py in a ```python code block. "
            "Never use look-ahead bias: never use .shift(-N) with negative N in indicators. "
            "Be concise in your reasoning (2-3 sentences), then provide the full file."
        ),
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.content[0].text
    new_code = extract_strategy_code(response_text)
    description = extract_description(response_text)

    if new_code is None:
        print("[claude] WARNING: no code block found in response — skipping this experiment")

    return new_code, description, response_text


# ============================================================
# MAIN LOOP
# ============================================================

def run_research_loop(
    tag: str,
    instruments: list[str],
    agent_type: str = "general",
    max_experiments: int | None = None,
) -> None:
    """The main autonomous research loop."""

    # ── Prevent concurrent runs on same tag (branch-specific lock) ───
    lockfile = Path(f".run.{tag}.lock")
    if lockfile.exists():
        print(f"[orchestrator] Lock file {lockfile} exists — another run is active for tag '{tag}'.")
        print(f"  Delete {lockfile} if you're sure no other run is active.")
        sys.exit(1)

    lockfile.write_text(str(os.getpid()))

    try:
        _research_loop(tag, instruments, agent_type, max_experiments)
    finally:
        lockfile.unlink(missing_ok=True)


def _research_loop(tag, instruments, agent_type, max_experiments):
    # ── Setup ────────────────────────────────────────────────────────
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    branch = setup_branch(tag)
    results_path = Path("results.tsv")
    init_results(results_path)

    # Choose program.md based on agent type
    program_map = {
        "general": "program.md",
        "ob":      "agents/ob/program.md",
        "fvg":     "agents/fvg/program.md",
        "entry":   "agents/entry/program.md",
        "btc":     "agents/btc/program.md",
    }
    program_file = Path(program_map.get(agent_type, "program.md"))
    if not program_file.exists():
        print(f"[orchestrator] WARNING: {program_file} not found, falling back to program.md")
        program_file = Path("program.md")

    print(f"\n{'='*60}")
    print(f"ICT Autoresearch — {branch}")
    print(f"Agent: {agent_type} | Instruments: {instruments}")
    print(f"Program: {program_file}")
    print(f"{'='*60}\n")

    experiment_num = 0

    # ── Baseline run (first experiment = no Claude, just run as-is) ──
    print("[orchestrator] Running baseline (strategy.py as-is)...")
    baseline_metrics: dict[str, dict] = {}
    for instrument in instruments:
        m = run_backtest(instrument)
        baseline_metrics[instrument] = m

    commit = current_commit()
    for instrument in instruments:
        log_result(results_path, commit, instrument,
                   baseline_metrics[instrument], "baseline")

    # Commit results.tsv
    git("add results.tsv")
    try:
        git('commit -m "init: add results.tsv baseline"')
    except RuntimeError:
        pass  # Nothing to commit if results already existed

    print("\n[orchestrator] Baseline complete. Starting agent loop...\n")

    # ── Main experiment loop ─────────────────────────────────────────
    while True:
        experiment_num += 1
        if max_experiments and experiment_num > max_experiments:
            print(f"[orchestrator] Reached max_experiments={max_experiments}. Stopping.")
            break

        # Read current state
        program_md   = program_file.read_text()
        strategy_py  = Path("strategy.py").read_text()
        results_tsv  = results_path.read_text() if results_path.exists() else ""

        # Collect recent logs
        recent_logs = ""
        for inst in instruments:
            log_p = Path(f"run_{inst}.log")
            if log_p.exists():
                log_content = log_p.read_text()[-3000:]  # last 3000 chars
                recent_logs += f"\n=== run_{inst}.log ===\n{log_content}"

        # Call Claude for next experiment
        try:
            new_code, description, full_response = call_claude(
                client, program_md, strategy_py, results_tsv,
                recent_logs, experiment_num
            )
        except anthropic.RateLimitError:
            print("[claude] Rate limited. Waiting 60s ...")
            time.sleep(60)
            continue
        except anthropic.APITimeoutError:
            print("[claude] Timeout. Waiting 30s ...")
            time.sleep(30)
            continue
        except Exception as e:
            print(f"[claude] Unexpected error: {e}. Waiting 30s ...")
            time.sleep(30)
            continue

        if new_code is None:
            print("[orchestrator] No code extracted — skipping to next experiment")
            continue

        # Safety check: Claude must not have modified market.py
        if "market.py" in new_code and len(new_code) > 5000:
            # Heuristic: if the code looks like market.py content, reject
            print("[orchestrator] WARNING: response may contain market.py content — skipping")
            continue

        # Write new strategy.py
        Path("strategy.py").write_text(new_code)

        # Git commit the change — sanitize message (remove backticks/quotes/newlines)
        git("add strategy.py")
        safe_desc = description[:80].replace("`", "'").replace('"', "'").replace("\n", " ")
        commit_msg = f"exp{experiment_num:04d}: {safe_desc}"
        try:
            git(f'commit -m "{commit_msg}"')
        except RuntimeError as e:
            print(f"[git] Commit failed (nothing changed?): {e}")
            continue

        commit = current_commit()
        print(f"[git] Committed: {commit} — {commit_msg}")

        # Run backtest for each instrument
        experiment_metrics: dict[str, dict] = {}
        for instrument in instruments:
            m = run_backtest(instrument)
            experiment_metrics[instrument] = m

        # ── Keep / Discard decision ──────────────────────────────────
        improved = False
        for instrument in instruments:
            m     = experiment_metrics[instrument]
            prior = best_sharpe(results_path, instrument)
            if m["status"] == "ok" and m["sharpe"] > prior + MIN_SHARPE_IMPROVEMENT:
                improved = True
                break

        if improved:
            status_label = "keep"
            print(f"  → KEEP (Sharpe improved)")
        else:
            # Check if we should discard
            all_invalid = all(
                m["status"] in ("crash", "insufficient_trades")
                for m in experiment_metrics.values()
            )
            if all_invalid:
                status_label = "discard"
            else:
                # Some trades but no improvement
                status_label = "discard"

            if status_label == "discard":
                print(f"  → DISCARD (no improvement) — reverting to last keep")
                git("revert HEAD --no-edit")
                # After revert, update strategy.py from working tree
                strategy_py = Path("strategy.py").read_text()

        # Log to results.tsv (with final status)
        for instrument in instruments:
            m = experiment_metrics[instrument]
            final_status = status_label if status_label in ("keep", "discard") else m["status"]
            log_result(results_path, commit, instrument, m,
                       f"{description} [{status_label}]")

        git("add results.tsv")
        try:
            git(f'commit -m "log: exp{experiment_num:04d} results [{status_label}]"')
        except RuntimeError:
            pass

        # Print summary
        print(f"\n[exp {experiment_num:04d}] {description[:80]}")
        for instrument in instruments:
            m = experiment_metrics[instrument]
            print(f"  {instrument}: sharpe={m['sharpe']:.4f} | dd={m['max_dd_pct']:.1f}% | "
                  f"wr={m['win_rate']:.1f}% | trades={m['num_trades']} | {m['status']}")
        print()

        # Small pause to respect API rate limits
        time.sleep(2)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ICT Autoresearch Agent Loop")
    parser.add_argument("--tag",         type=str,   default=datetime.now().strftime("%b%d").lower(),
                        help="Run tag (used for branch name). Default: today's date e.g. 'mar14'")
    parser.add_argument("--instrument",  type=str,   nargs="+", default=["QQQ", "BTC"],
                        choices=["QQQ", "BTC"],
                        help="Which instruments to backtest. Default: QQQ BTC")
    parser.add_argument("--agent",       type=str,   default="general",
                        choices=["general", "ob", "fvg", "entry", "btc"],
                        help="Which specialist agent program to use. Default: general")
    parser.add_argument("--max-experiments", type=int, default=None,
                        help="Stop after N experiments (default: run forever)")

    args = parser.parse_args()

    run_research_loop(
        tag=args.tag,
        instruments=args.instrument,
        agent_type=args.agent,
        max_experiments=args.max_experiments,
    )
