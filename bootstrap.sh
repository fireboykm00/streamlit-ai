#!/bin/sh
# One-command setup for Linux and macOS. Installs uv if needed, syncs the
# locked environment (Python 3.11 is provisioned automatically) and starts the
# app. Pass --setup-only to stop before launching Streamlit.
set -eu
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"
  else
    echo "uv not found; installing it..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
  fi
  export PATH
fi

uv sync

if [ "${1:-}" = "--setup-only" ]; then
  echo "Setup complete. Start with: uv run streamlit run app.py"
  exit 0
fi
exec uv run streamlit run app.py
