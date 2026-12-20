#!/bin/sh
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install it from https://docs.astral.sh/uv/ or run ./bootstrap.sh" >&2
  exit 1
fi
exec uv run streamlit run app.py
