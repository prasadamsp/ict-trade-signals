#!/usr/bin/env bash
# =============================================================================
# run_research.sh — Start an overnight autoresearch session in tmux
#
# Usage:
#   ./run_research.sh btc              # BTC specialist agent
#   ./run_research.sh ob               # Order Block specialist
#   ./run_research.sh fvg              # FVG specialist
#   ./run_research.sh entry            # Entry timing specialist
#   ./run_research.sh general          # General agent (default)
#
# Runs in a tmux session named "research-<agent>".
# Results are committed to git and pushed to GitHub automatically.
#
# Check status:
#   tmux attach -t research-btc
#   tail -f run_agent_*.log
# =============================================================================

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

AGENT="${1:-general}"
DATE_TAG=$(date +%b%d | tr '[:upper:]' '[:lower:]')
TAG="${DATE_TAG}-${AGENT}"
SESSION="research-${AGENT}"
MAX_EXP=50

# Check .env has a key
if [ ! -f ".env" ]; then
    echo "ERROR: .env not found. Run: cp .env.example .env && nano .env"
    exit 1
fi
source .env
if [ -z "${GROQ_API_KEY:-}" ] && [ -z "${ANTHROPIC_API_KEY:-}" ] && [ -z "${GEMINI_API_KEY:-}" ]; then
    echo "ERROR: No API key found in .env. Add GROQ_API_KEY (free at console.groq.com)"
    exit 1
fi

# Choose provider
if [ -n "${GROQ_API_KEY:-}" ]; then
    PROVIDER="groq"
elif [ -n "${GEMINI_API_KEY:-}" ]; then
    PROVIDER="gemini"
else
    PROVIDER="anthropic"
fi

# Kill existing session if running
tmux kill-session -t "$SESSION" 2>/dev/null || true

echo "Starting research session: tag=$TAG agent=$AGENT provider=$PROVIDER max=$MAX_EXP"
echo "tmux session: $SESSION"

# Remove stale lock
rm -f ".run.${TAG}.lock"

# Create tmux session and run
tmux new-session -d -s "$SESSION" -x 220 -y 50
tmux send-keys -t "$SESSION" \
    "cd $(pwd) && export PATH=\"\$HOME/.local/bin:\$PATH\" && \
     uv run python orchestrator.py \
       --tag $TAG \
       --agent $AGENT \
       --provider $PROVIDER \
       --max-experiments $MAX_EXP \
     2>&1 | tee run_agent_${TAG}.log; \
     echo '=== Session complete. Syncing to GitHub... ==='; \
     ./sync_github.sh; \
     echo '=== Done ==='" \
    Enter

echo ""
echo "Research running in tmux session '$SESSION'"
echo "  Monitor:  tmux attach -t $SESSION"
echo "  Log file: tail -f run_agent_${TAG}.log"
echo "  Detach:   Ctrl+B then D"
