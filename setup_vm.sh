#!/usr/bin/env bash
# =============================================================================
# setup_vm.sh — Bootstrap ICT Autoresearch on a fresh Ubuntu VM
#
# Tested on: Ubuntu 22.04 / 24.04 (Oracle Cloud Always Free, GCP e2-micro)
#
# Usage:
#   chmod +x setup_vm.sh
#   ./setup_vm.sh
#
# After setup:
#   cp .env.example .env && nano .env   # fill in GROQ_API_KEY
#   uv run python market.py             # download + cache data (~30s)
#   ./run_research.sh btc               # start overnight BTC session
#   ./run_scanner.sh                    # start live signal scanner
# =============================================================================

set -euo pipefail

REPO_URL="https://github.com/prasadamsp/ict-trade-signals.git"
REPO_DIR="$HOME/ict-research"

echo "============================================================"
echo " ICT Autoresearch — VM Bootstrap"
echo "============================================================"

# ── 1. System packages ───────────────────────────────────────────
echo "[1/5] Installing system dependencies..."
sudo apt-get update -q
sudo apt-get install -y -q \
    git curl tmux htop \
    python3-dev build-essential \
    libssl-dev libffi-dev

# ── 2. Install uv ────────────────────────────────────────────────
echo "[2/5] Installing uv..."
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
fi
echo "  uv $(uv --version)"

# ── 3. Clone repo ────────────────────────────────────────────────
echo "[3/5] Cloning repo..."
if [ -d "$REPO_DIR" ]; then
    echo "  Repo already exists at $REPO_DIR — pulling latest..."
    git -C "$REPO_DIR" pull --ff-only
else
    git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

# ── 4. Python env ────────────────────────────────────────────────
echo "[4/5] Creating Python environment..."
uv sync
echo "  Python env ready at .venv"

# ── 5. .env setup ────────────────────────────────────────────────
echo "[5/5] Setting up .env..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ""
    echo "  *** ACTION REQUIRED ***"
    echo "  Edit .env and fill in your GROQ_API_KEY:"
    echo "    nano $REPO_DIR/.env"
    echo ""
else
    echo "  .env already exists — skipping"
fi

# ── Done ─────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo " Setup complete!"
echo "============================================================"
echo ""
echo "Next steps:"
echo "  1. cd $REPO_DIR"
echo "  2. nano .env           # add GROQ_API_KEY"
echo "  3. uv run python market.py     # download data cache"
echo "  4. ./run_research.sh btc       # start overnight research"
echo "  5. ./run_scanner.sh            # start live scanner"
echo ""
echo "Monitor with:"
echo "  tmux ls                        # list sessions"
echo "  tmux attach -t research        # attach to research session"
echo "  tail -f run_agent_*.log        # watch live experiment logs"
