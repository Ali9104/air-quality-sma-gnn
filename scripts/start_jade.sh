#!/usr/bin/env bash
# Lance les agents JADE (le service de modèles doit tourner : scripts/start_api.sh).
# Exemple : scripts/start_jade.sh --mode seul --vitesse-ms 200
cd "$(dirname "$0")/.." || exit 1
exec mvn -q -f agents/pom.xml compile exec:java "-Dexec.args=$*"
