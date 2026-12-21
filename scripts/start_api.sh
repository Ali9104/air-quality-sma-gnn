#!/usr/bin/env bash
# Usage: scripts/start_api.sh [3st|12st]   (default 12st)
cd "$(dirname "$0")/.." || exit 1
export AIRQ_CONFIG="${1:-12st}"
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
echo "Starting API with configuration $AIRQ_CONFIG"
exec "$PY" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
