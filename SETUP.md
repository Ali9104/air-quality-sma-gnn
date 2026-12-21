# Setup Guide

Quick, tested setup for the Python side (tests, API, dashboard) plus the JADE agents.

## 0. Prerequisites

- Git
- Python 3.11, 3.12 or 3.13 (avoid 3.14: some packages have no wheels yet)
- Java JDK 17 and Apache Maven (only for the JADE agents)
- A desktop session for JADE (its GUI is enabled, so it cannot start on a headless server)

The dataset (`data/`) and trained models (`models/`) are already in the repository.
Nothing needs to be downloaded or trained.

## 1. Clone

```
git clone https://github.com/Ali9104/air-quality-sma-gnn.git
cd air-quality-sma-gnn
```

## 2. Python environment

`torch` and `torch-geometric` are pinned as a pair in `requirements.txt`.
Unpinned, a new torch release can break `torch_geometric` on import.

Windows (PowerShell or CMD):

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

This single file covers the API, dashboard and tests.

Check the environment:

```
.venv\Scripts\python.exe scripts\check_env.py
```

(on Linux/macOS: `.venv/bin/python scripts/check_env.py`)

Run the tests (they must use the 3-station configuration):

PowerShell:

```
$env:AIRQ_CONFIG = "3st"
.venv\Scripts\python.exe -m pytest -q
```

CMD:

```
set "AIRQ_CONFIG=3st"
.venv\Scripts\python.exe -m pytest -q
```

Linux / macOS:

```
AIRQ_CONFIG=3st .venv/bin/python -m pytest -q
```

Expected: `31 passed`.

## 3. JADE (one time)

JADE is not on Maven Central. Download JADE 4.6.0 from https://jade.tilab.com/ and
install the jar into your local Maven repository with the exact coordinates used
by `agents/pom.xml`:

```
mvn install:install-file -Dfile="C:\JADE\jade.jar" -DgroupId=com.tilab.jade -DartifactId=jade -Dversion=4.6.0 -Dpackaging=jar
```

In PowerShell, keep the quotes around every `-D...` argument that contains a dot, for example `"-Dversion=4.6.0"`.

Build:

```
mvn -f agents/pom.xml clean test
```

## 4. Run the system

Use the helper scripts. They guarantee the API and JADE use the **same**
configuration (`12st` by default, or pass `3st`). A mismatch is the most common
failure: JADE logs `Configuration GNN incompatible` and the dashboard stays on
"En attente de la première prédiction".

Open three terminals in the project root.

| Terminal | Windows | Linux / macOS |
|---|---|---|
| 1. API (start first) | `scripts\start_api.bat` | `scripts/start_api.sh` |
| 2. JADE (start second) | `scripts\start_jade.bat` | `scripts/start_jade.sh` |
| 3. Dashboard | `scripts\start_dashboard.bat` | `scripts/start_dashboard.sh` |

In PowerShell, prefix the Windows scripts with `.\`, for example `.\scripts\start_api.bat`.

For three stations, add `3st` to the API and JADE scripts, for example `scripts\start_api.bat 3st`.

`start_jade` first checks that the API is running with the same configuration
and stops with a clear message if not.

Check the API: http://127.0.0.1:8000/health should show `"model_loaded": true`
and the config you chose.

Dashboard: http://localhost:8501. Select the same configuration in the sidebar and open
the "Simulation SMA en direct" tab.

Stop with Ctrl+C in each terminal, JADE first.

### Without the scripts (manual commands)

PowerShell:

```
$env:AIRQ_CONFIG = "12st"
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```
mvn -f agents/pom.xml "-Dairquality.config=12st" exec:java
```

CMD uses `set "AIRQ_CONFIG=12st"` on its own line. Older Windows PowerShell does not
support `&&`, so do not chain the commands.

## 5. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Dashboard: "En attente de la première prédiction" | JADE could not get a prediction. Read the JADE log for `[Prediction] Echec du cycle`. Usually an API config mismatch. |
| `Configuration GNN incompatible : 12st attendue` | The API serves a different config. Run `scripts\free_port_8000.bat`, then `scripts\start_api.bat 12st`, then restart JADE. |
| `only one usage of each socket address` (port 8000) | An old API is still running. Run `scripts\free_port_8000.bat`. |
| `&&` is not a valid statement separator | Old PowerShell. Run commands on separate lines. |
| `AttributeError: module 'torch.jit' has no attribute 'script'` | Incompatible torch/torch-geometric. Reinstall: `python -m pip install -r requirements.txt --force-reinstall`. |
| `ModuleNotFoundError: streamlit` or `plotly` | Install from the current root `requirements.txt`. |
| HTTP 422 from the API | API and JADE use different configurations. |
| Tests fail with 12 stations | Run pytest with `AIRQ_CONFIG` set to `3st`. |
| `Could not find artifact com.tilab.jade:jade:jar:4.6.0` | JADE jar not installed. Redo section 3. |
| `Dataset introuvable` | Not in the project root. `cd` into it. |
| Dashboard says "En attente du démarrage de JADE" | Normal until JADE has started. |
