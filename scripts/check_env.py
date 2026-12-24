"""Check the Python environment. Usage: python scripts/check_env.py"""
import importlib
import sys

problems = 0

v = sys.version_info
print(f"Python {v.major}.{v.minor}.{v.micro}")
if not (3, 11) <= (v.major, v.minor) <= (3, 13):
    print("[WARN] Python 3.11-3.13 is recommended (3.14 may lack wheels).")

for name in ("numpy", "pandas", "matplotlib", "torch", "torch_geometric",
             "sklearn", "fastapi", "uvicorn", "pydantic", "httpx", "streamlit",
             "plotly", "pytest"):
    try:
        module = importlib.import_module(name)
        print(f"[OK]   {name} {getattr(module, '__version__', '')}")
    except Exception as exc:
        problems += 1
        print(f"[FAIL] {name}: {exc}")

try:
    from torch_geometric.nn import GCNConv  # noqa: F401
    print("[OK]   GCNConv import")
except Exception as exc:
    problems += 1
    print(f"[FAIL] GCNConv import: {exc}")
    print("       torch and torch-geometric versions are incompatible.")
    print("       Run: python -m pip install -r requirements.txt --force-reinstall")

print("\nEnvironment OK." if problems == 0 else f"\n{problems} problem(s) found.")
sys.exit(1 if problems else 0)
