#!/usr/bin/env bash
# Usage: scripts/start_jade.sh [3st|12st]   (default 12st)
cd "$(dirname "$0")/.." || exit 1
CFG="${1:-12st}"
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" scripts/check_api.py "$CFG" || exit 1
echo "Starting JADE with configuration $CFG"
exec mvn -f agents/pom.xml "-Dairquality.config=$CFG" exec:java
