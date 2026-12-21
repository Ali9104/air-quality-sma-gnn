"""Check that the API is running and serves the expected configuration.

Usage: python scripts/check_api.py [3st|12st]
Exit code 0 = OK, 1 = problem.
"""
import json
import sys
import urllib.request

expected = sys.argv[1] if len(sys.argv) > 1 else "12st"
url = "http://127.0.0.1:8000/health"

try:
    with urllib.request.urlopen(url, timeout=5) as response:
        data = json.load(response)
except Exception as exc:
    print(f"[FAIL] API not reachable at {url}: {exc}")
    print("       Start it first (scripts/start_api).")
    sys.exit(1)

served = data.get("config")
if not data.get("model_loaded"):
    print("[FAIL] API is running but the model is not loaded.")
    sys.exit(1)
if served != expected:
    print(f"[FAIL] API serves '{served}' but '{expected}' is expected.")
    print("       Stop the API (scripts/free_port_8000) and restart it with the right config.")
    sys.exit(1)

print(f"[OK] API ready, config {served}.")
