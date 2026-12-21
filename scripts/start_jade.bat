@echo off
rem Usage: scripts\start_jade.bat [3st|12st]   (default 12st)
cd /d "%~dp0.."
set "CFG=%~1"
if "%CFG%"=="" set "CFG=12st"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" scripts\check_api.py %CFG%
if errorlevel 1 exit /b 1
echo Starting JADE with configuration %CFG%
call mvn -f agents/pom.xml "-Dairquality.config=%CFG%" exec:java
