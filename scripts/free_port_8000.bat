@echo off
rem Stops whatever is listening on port 8000 (an old API instance).
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force; Write-Host ('Stopped process ' + $_.OwningProcess) }"
echo Port 8000 checked.
