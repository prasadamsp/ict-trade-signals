#!/usr/bin/env bash
# =============================================================================
# run_scanner.sh — Start the live signal scanner in tmux
#
# Runs scanner.py --watch in a persistent tmux session.
# Updates dashboard/live_data.json every 5 minutes.
#
# Usage:
#   ./run_scanner.sh          # start scanner
#   ./run_scanner.sh stop     # stop scanner
#   ./run_scanner.sh status   # check if running
# =============================================================================

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

SESSION="scanner"

case "${1:-start}" in
    stop)
        tmux kill-session -t "$SESSION" 2>/dev/null && echo "Scanner stopped." || echo "Scanner was not running."
        exit 0
        ;;
    status)
        if tmux has-session -t "$SESSION" 2>/dev/null; then
            echo "Scanner is RUNNING (tmux session: $SESSION)"
            echo "  Attach: tmux attach -t $SESSION"
            tail -5 dashboard/scanner.log 2>/dev/null || true
        else
            echo "Scanner is NOT running."
        fi
        exit 0
        ;;
esac

# Start
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" -x 180 -y 40
tmux send-keys -t "$SESSION" \
    "cd $(pwd) && export PATH=\"\$HOME/.local/bin:\$PATH\" && \
     uv run python dashboard/scanner.py --watch 2>&1 | tee dashboard/scanner.log" \
    Enter

echo "Scanner running in tmux session '$SESSION'"
echo "  Monitor:  tmux attach -t $SESSION"
echo "  Log:      tail -f dashboard/scanner.log"
echo "  Stop:     ./run_scanner.sh stop"
