@echo off
rem Lance le service de modèles (API) sur http://127.0.0.1:8000
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
