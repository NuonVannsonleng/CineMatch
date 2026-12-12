#!/usr/bin/env bash
# Full ML pipeline: download -> preprocess -> EDA -> train -> evaluate -> report, then (re)seed the app DB.
# Usage (from anywhere):  bash scripts/run_pipeline.sh [--quick]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
export PYTHONIOENCODING=utf-8
step() { echo "==> $1"; shift; "$PY" "$@"; }
step download   -m ml.download
step preprocess -m ml.preprocess
step "cast & crew (Wikidata)" -m ml.credits
step eda        -m ml.eda
if [ "${1:-}" = "--quick" ]; then step "train (quick)" -m ml.train --quick; else step train -m ml.train; fi
step evaluate   -m ml.evaluate
step report     -m ml.report
(cd backend && step "db init + seed" -m app.manage init)
echo "Done. Report: reports/REPORT.md"
