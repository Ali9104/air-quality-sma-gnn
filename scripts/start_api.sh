#!/usr/bin/env bash
# Lance le service de modèles (API) sur http://127.0.0.1:8000
cd "$(dirname "$0")/.." || exit 1
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
exec "$PY" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
