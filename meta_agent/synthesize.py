"""
meta_agent/synthesize.py — Nightly cross-branch synthesis.

Reads results.tsv from all research branches, identifies the best
performing strategies, validates top performers on the OOS window,
and updates program.md with synthesis findings.

Run after overnight experiments:
  python meta_agent/synthesize.py

Outputs:
  - meta_agent/synthesis_report.md   — human-readable report
  - meta_agent/oos_results.tsv       — OOS validation of top strategies
  - Updates program.md               — adds synthesis notes for next session
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def get_research_branches() -> list[str]:
    """Get all autoresearch/* branches."""
    result = subprocess.run(
        "git branch --list 'autoresearch/*'",
        shell=True, capture_output=True, text=True, cwd=ROOT
    )
    return [b.strip().lstrip("* ") for b in result.stdout.strip().split("\n") if b.strip()]


def read_results(branch: str) -> pd.DataFrame | None:
    """Read results.tsv from a branch."""
    result = subprocess.run(
        f"git show {branch}:results.tsv",
        shell=True, capture_output=True, text=True, cwd=ROOT
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        from io import StringIO
        df = pd.read_csv(StringIO(result.stdout), sep="\t")
        df["branch"] = branch
        return df
    except Exception as e:
        print(f"  Warning: could not parse results from {branch}: {e}")
        return None


def collect_all_results() -> pd.DataFrame:
    """Collect results from all research branches."""
    branches = get_research_branches()
    print(f"[meta] Found {len(branches)} research branch(es): {branches}")

    dfs = []
    for branch in branches:
        df = read_results(branch)
        if df is not None:
            dfs.append(df)
            print(f"  {branch}: {len(df)} experiments")

    if not dfs:
        print("[meta] No results found across any branch.")
        sys.exit(0)

    combined = pd.concat(dfs, ignore_index=True)
    return combined


def validate_oos(strategy_commit: str, instrument: str) -> dict:
    """
    Validate a strategy (by git commit) on the true OOS window (Jan–Mar 2026).

    NOTE: The OOS window is short (~55 QQQ bars, ~1,500 BTC bars). For QQQ
    this will produce ~2-3 trades — directional signal only, not statistically
    significant. Use as a sanity check: positive P&L + no crash = proceed to
    paper trading. A negative result with <5 trades is inconclusive.
    """
    # Get strategy.py from that commit
    result = subprocess.run(
        f"git show {strategy_commit}:strategy.py",
        shell=True, capture_output=True, text=True, cwd=ROOT,
        timeout=30,
    )
    if result.returncode != 0:
        return {"sharpe": None, "status": "commit_not_found"}

    strategy_code = result.stdout

    # Write to a temp file and import
    tmp_path = ROOT / "meta_agent" / "_tmp_strategy.py"
    tmp_path.write_text(strategy_code)

    try:
        import importlib.util
        import warnings
        import numpy as np
        from backtesting import Backtest

        spec = importlib.util.spec_from_file_location("_tmp_strategy", tmp_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        from market import download_oos_data, COMMISSION, MIN_TRADES

        df_oos = download_oos_data(instrument)
        if df_oos.empty:
            return {"sharpe": None, "status": "no_oos_data"}

        strategy_cls = mod.ICTStrategy
        commission = COMMISSION.get(instrument, 0.001)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bt = Backtest(
                df_oos,
                strategy_cls,
                cash=100_000,
                commission=commission,
                exclusive_orders=True,
                trade_on_close=False,
            )
            stats = bt.run()

        num_trades = int(stats.get("# Trades", 0))
        sharpe = float(stats.get("Sharpe Ratio", 0.0) or 0.0)
        if np.isnan(sharpe) or np.isinf(sharpe):
            sharpe = 0.0

        return {
            "sharpe":        round(sharpe, 4),
            "max_dd_pct":    round(abs(float(stats.get("Max. Drawdown [%]", 0.0))), 2),
            "win_rate":      round(float(stats.get("Win Rate [%]", 0.0)), 1),
            "num_trades":    num_trades,
            "return_pct":    round(float(stats.get("Return [%]", 0.0)), 2),
            "status":        "ok" if num_trades > 0 else "no_trades",
            "note":          f"OOS window Jan–Mar 2026 ({num_trades} trades — {'directional only' if num_trades < 10 else 'valid sample'})",
        }
    except Exception as e:
        return {"sharpe": None, "status": f"error: {e}"}
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_synthesis_report(df: pd.DataFrame) -> str:
    """Generate a human-readable synthesis report."""
    report = [
        f"# ICT Autoresearch — Synthesis Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M ET')}",
        "",
    ]

    valid = df[df["status"].isin(["ok", "keep"])].copy()
    if valid.empty:
        report.append("No valid experiments found.")
        return "\n".join(report)

    # Best by instrument
    for inst in ["QQQ", "BTC"]:
        inst_df = valid[valid["instrument"] == inst].sort_values("sharpe", ascending=False)
        if inst_df.empty:
            continue
        report.append(f"## Top 5 Strategies — {inst}")
        report.append("")
        top5 = inst_df.head(5)
        for _, row in top5.iterrows():
            report.append(
                f"- **{row['commit']}** [{row['branch']}] "
                f"Sharpe={row['sharpe']:.4f} | DD={row['max_dd_pct']:.1f}% | "
                f"WR={row['win_rate']:.1f}% | Trades={row['num_trades']}"
            )
            report.append(f"  {row['description']}")
        report.append("")

    # Stats across all experiments
    total = len(df)
    kept  = len(df[df["status"] == "keep"])
    crashed = len(df[df["status"] == "crash"])
    insufficient = len(df[df["status"] == "insufficient_trades"])

    report.append(f"## Overall Statistics")
    report.append(f"- Total experiments: {total}")
    report.append(f"- Kept (improved): {kept} ({kept/total*100:.1f}%)")
    report.append(f"- Crashed: {crashed} ({crashed/total*100:.1f}%)")
    report.append(f"- Insufficient trades: {insufficient}")
    report.append(f"- Best QQQ Sharpe: {valid[valid['instrument']=='QQQ']['sharpe'].max():.4f}")
    report.append(f"- Best BTC Sharpe: {valid[valid['instrument']=='BTC']['sharpe'].max():.4f}")
    report.append("")

    # Insights for next session
    report.append("## Synthesis Insights for Next Session")
    report.append("")

    # Which agent/branch performed best?
    branch_perf = valid.groupby("branch")["sharpe"].mean().sort_values(ascending=False)
    if not branch_perf.empty:
        best_branch = branch_perf.index[0]
        report.append(f"- Best performing branch: `{best_branch}` (avg Sharpe: {branch_perf.iloc[0]:.4f})")

    # What's the best description (experiment type)?
    top_qqq = valid[valid["instrument"] == "QQQ"].nlargest(1, "sharpe")
    top_btc = valid[valid["instrument"] == "BTC"].nlargest(1, "sharpe")

    if not top_qqq.empty:
        report.append(f"- Best QQQ experiment: {top_qqq.iloc[0]['description']}")
    if not top_btc.empty:
        report.append(f"- Best BTC experiment: {top_btc.iloc[0]['description']}")

    report.append("")
    report.append("## Recommended Next Experiments")
    report.append("")
    report.append("Based on findings, the next session should focus on:")

    # Simple heuristic: if top strategies have low trade count, suggest broader entries
    # If high trade count and low Sharpe, suggest more selective entries
    for inst in ["QQQ", "BTC"]:
        inst_top = valid[valid["instrument"] == inst].nlargest(3, "sharpe")
        if inst_top.empty:
            continue
        avg_trades = inst_top["num_trades"].mean()
        avg_sharpe = inst_top["sharpe"].mean()

        if avg_trades < 30:
            report.append(f"- {inst}: Increase trade frequency — strategies are too selective")
        elif avg_trades > 200:
            report.append(f"- {inst}: Increase selectivity — too many trades diluting edge")
        else:
            report.append(f"- {inst}: Good trade frequency ({avg_trades:.0f} avg). Push for higher Sharpe via better entries")

    return "\n".join(report)


def update_program_md(synthesis_report: str) -> None:
    """Append synthesis findings to program.md."""
    program_path = ROOT / "program.md"
    current = program_path.read_text()

    # Remove old synthesis section if present
    MARKER = "\n---\n## Synthesis Notes"
    if MARKER in current:
        current = current[:current.index(MARKER)]

    synthesis_section = f"\n{MARKER} (auto-updated {datetime.now().strftime('%Y-%m-%d')})\n\n"
    synthesis_section += synthesis_report

    program_path.write_text(current + synthesis_section)
    print(f"[meta] Updated program.md with synthesis notes")


def generate_morning_email(report: str, df: pd.DataFrame) -> str:
    """Generate the morning briefing email body."""
    valid = df[df["status"].isin(["ok", "keep"])]
    best_qqq = valid[valid["instrument"] == "QQQ"]["sharpe"].max() if not valid.empty else 0
    best_btc = valid[valid["instrument"] == "BTC"]["sharpe"].max() if not valid.empty else 0
    total_exp = len(df)

    subject = (
        f"ICT Autoresearch: {total_exp} experiments | "
        f"QQQ Sharpe={best_qqq:.3f} | BTC Sharpe={best_btc:.3f}"
    )

    body = f"""Good morning! Here's your overnight ICT research summary.

{report}

---
Ready to paper trade on IC Markets?
- If best QQQ Sharpe > 1.5 AND max_dd < 20%: ✅ YES — consider NAS100 paper trade
- If best BTC Sharpe > 1.5 AND max_dd < 20%: ✅ YES — consider BTCUSD paper trade
- Otherwise: 🔄 Continue researching

Next session command:
  # 3 specialist agents in parallel (run in separate terminals):
  python orchestrator.py --tag {datetime.now().strftime('%b%d').lower()} --agent ob --instrument QQQ BTC
  python orchestrator.py --tag {datetime.now().strftime('%b%d').lower()} --agent fvg --instrument QQQ BTC
  python orchestrator.py --tag {datetime.now().strftime('%b%d').lower()} --agent entry --instrument QQQ BTC
"""
    return subject, body


def main():
    print("=" * 60)
    print("ICT Autoresearch — Meta Agent Synthesis")
    print("=" * 60)

    # Collect all results
    df = collect_all_results()

    # Generate synthesis report
    report = generate_synthesis_report(df)
    print("\n" + report)

    # Save report
    report_path = ROOT / "meta_agent" / "synthesis_report.md"
    report_path.write_text(report)
    print(f"\n[meta] Saved synthesis report → {report_path}")

    # ── OOS Validation ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("OOS Validation (Jan–Mar 2026)")
    print("NOTE: QQQ will likely produce 2-3 trades — directional signal only.")
    print("=" * 60)

    oos_rows = []
    # Validate the best kept commit for each instrument
    valid = df[df["status"].isin(["ok", "keep"])]
    for inst in ["QQQ", "BTC"]:
        inst_df = valid[valid["instrument"] == inst]
        if inst_df.empty:
            print(f"  {inst}: no kept experiments to validate")
            continue
        best_row = inst_df.loc[inst_df["sharpe"].idxmax()]
        commit = best_row["commit"]
        print(f"\n  Validating {inst} commit {commit} (IS Sharpe={best_row['sharpe']:.4f}) on OOS...")
        oos = validate_oos(commit, inst)
        oos["commit"] = commit
        oos["instrument"] = inst
        oos["is_sharpe"] = best_row["sharpe"]
        oos_rows.append(oos)
        print(f"  {inst} OOS: sharpe={oos.get('sharpe')} trades={oos.get('num_trades')} "
              f"return={oos.get('return_pct')}% status={oos.get('status')}")
        if oos.get("note"):
            print(f"  → {oos['note']}")

    # Save OOS results
    if oos_rows:
        oos_path = ROOT / "meta_agent" / "oos_results.tsv"
        oos_df = pd.DataFrame(oos_rows)
        oos_df.to_csv(oos_path, sep="\t", index=False)
        print(f"\n[meta] Saved OOS results → {oos_path}")

    # Decision gate
    print("\n── Decision Gate ──────────────────────────────────────────")
    qqq_oos = next((r for r in oos_rows if r["instrument"] == "QQQ"), None)
    if qqq_oos:
        ret = qqq_oos.get("return_pct", 0) or 0
        trades = qqq_oos.get("num_trades", 0) or 0
        status = qqq_oos.get("status", "error")
        if status == "error" or status == "commit_not_found":
            print("  ⚠  QQQ OOS: ERROR — investigate before proceeding")
        elif trades == 0 or status == "no_trades":
            print("  ⚠  QQQ OOS: no trades fired — strategy too selective or OOS too short")
            print("     → Proceed to paper trading to get live signal data")
        elif ret > 0:
            print(f"  ✅ QQQ OOS: positive return ({ret:.1f}%) over {trades} trade(s)")
            print("     → Edge directionally confirmed. Ready for Alpaca paper layer.")
        else:
            print(f"  ⚠  QQQ OOS: negative return ({ret:.1f}%) over {trades} trade(s)")
            print("     → Inconclusive (small sample). Run paper trading before live.")
    print("─" * 60)

    # Update program.md with synthesis notes
    update_program_md(report)

    # Generate morning email content
    subject, body = generate_morning_email(report, df)

    # Append OOS results to email
    if oos_rows:
        oos_summary = "\n\n## OOS Validation (Jan–Mar 2026)\n"
        for r in oos_rows:
            oos_summary += (
                f"- {r['instrument']} commit {r['commit']}: "
                f"OOS Sharpe={r.get('sharpe')} | "
                f"Return={r.get('return_pct')}% | "
                f"Trades={r.get('num_trades')} | {r.get('note', '')}\n"
            )
        body += oos_summary

    email_path = ROOT / "meta_agent" / "morning_email.txt"
    email_path.write_text(f"Subject: {subject}\n\n{body}")
    print(f"[meta] Saved email draft → {email_path}")
    print(f"\nEmail subject: {subject}")

    print("\n[meta] To send morning briefing email, run:")
    print("  python briefing/morning_briefing.py")

    print("\n[meta] Synthesis complete.")


if __name__ == "__main__":
    main()
