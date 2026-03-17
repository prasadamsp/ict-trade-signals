#!/usr/bin/env bash
# =============================================================================
# sync_github.sh — Push research results to GitHub and pull on local machine
#
# Run on VM after each research session to sync results back.
# Run on local machine to pull latest experiments.
#
# Usage:
#   ./sync_github.sh           # push current branch + results
#   ./sync_github.sh pull      # pull latest from all research branches
# =============================================================================

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

MODE="${1:-push}"

if [ "$MODE" = "pull" ]; then
    echo "[sync] Pulling all research branches from GitHub..."
    git fetch origin
    for branch in $(git branch -r | grep 'origin/autoresearch/' | sed 's|origin/||'); do
        echo "  Updating $branch..."
        git checkout "$branch" 2>/dev/null || git checkout -b "$branch" "origin/$branch"
        git pull --ff-only origin "$branch" 2>/dev/null || echo "  (skipped — diverged)"
    done
    # Return to original branch
    git checkout - 2>/dev/null || true
    echo "[sync] Pull complete."
    exit 0
fi

# Push mode — commit any uncommitted results then push
BRANCH=$(git rev-parse --abbrev-ref HEAD)
echo "[sync] Syncing branch: $BRANCH"

# Commit results.tsv + logs if changed
if ! git diff --quiet results.tsv 2>/dev/null; then
    git add results.tsv
    git commit -m "sync: results.tsv from VM $(date '+%Y-%m-%d %H:%M')" || true
fi

# Push to GitHub
echo "[sync] Pushing $BRANCH to GitHub..."
git push origin "$BRANCH" --force-with-lease

echo "[sync] Done. View results at:"
echo "  https://github.com/prasadamsp/ict-trade-signals/tree/$BRANCH"
echo ""
echo "On your local machine, run:"
echo "  ./sync_github.sh pull"
