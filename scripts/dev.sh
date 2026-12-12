#!/usr/bin/env bash
# Start backend (port 8000) and frontend (port 5173); Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m uvicorn app.main:app --app-dir backend --port 8000 --reload --reload-dir backend &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT
(cd frontend && npm run dev)
