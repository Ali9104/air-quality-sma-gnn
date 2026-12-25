@echo off
rem Lance les agents JADE (le service de modèles doit tourner : scripts\start_api.bat).
rem Exemples :
rem   scripts\start_jade.bat                               rejeu du test, 1 s par heure
rem   scripts\start_jade.bat --mode seul --vitesse-ms 200
rem   scripts\start_jade.bat --flux data/processed/flux_test_pannes.csv --gui
rem Options : voir agents/src/main/java/com/airquality/agents/Lanceur.java
cd /d "%~dp0.."
call mvn -q -f agents/pom.xml compile exec:java "-Dexec.args=%*"
