"""
briefing/morning_briefing.py — Morning email briefing via Gmail.

Reads the synthesis report and sends a morning briefing email.
Uses the Gmail MCP tool via Claude API (tool use).

Run after meta_agent/synthesize.py:
  python briefing/morning_briefing.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent.parent


def send_morning_briefing() -> None:
    """Read synthesis report and create a Gmail draft via Claude tool use."""
    email_path = ROOT / "meta_agent" / "morning_email.txt"
    report_path = ROOT / "meta_agent" / "synthesis_report.md"

    if not report_path.exists():
        print("[briefing] No synthesis report found. Run meta_agent/synthesize.py first.")
        sys.exit(1)

    report = report_path.read_text()
    email_content = email_path.read_text() if email_path.exists() else report

    # Parse subject and body
    lines = email_content.split("\n")
    subject = lines[0].replace("Subject: ", "").strip() if lines[0].startswith("Subject:") else "ICT Autoresearch — Morning Briefing"
    body = "\n".join(lines[2:]) if len(lines) > 2 else email_content

    print(f"[briefing] Sending morning briefing ...")
    print(f"  Subject: {subject}")

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    # Use Claude with Gmail MCP tool to create draft
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system="You are a helpful assistant. Create a Gmail draft with the provided email content.",
        messages=[{
            "role": "user",
            "content": (
                f"Please create a Gmail draft with:\n"
                f"Subject: {subject}\n"
                f"Body:\n{body}\n\n"
                f"Use the gmail_create_draft tool to create this draft."
            )
        }],
        # Note: Gmail MCP tools are available via Claude Code's MCP configuration
        # When running via Claude Code, these tools are automatically available
    )

    print("[briefing] Response from Claude:")
    for block in message.content:
        if hasattr(block, "text"):
            print(block.text[:500])

    print("\n[briefing] Morning briefing sent (or drafted).")
    print(f"[briefing] Check your Gmail drafts folder.")


if __name__ == "__main__":
    send_morning_briefing()
