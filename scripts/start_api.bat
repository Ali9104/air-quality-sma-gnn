@echo off
rem Usage: scripts\start_api.bat [3st|12st]   (default 12st)
cd /d "%~dp0.."
set "AIRQ_CONFIG=%~1"
if "%AIRQ_CONFIG%"=="" set "AIRQ_CONFIG=12st"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
echo Starting API with configuration %AIRQ_CONFIG%
"%PY%" -m uvicorn api.main:app --host 127.0.0.1 --port 8000
