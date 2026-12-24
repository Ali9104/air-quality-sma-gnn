# Prétraitement

```bash
python preprocessing/pretraitement.py      # depuis la racine du dépôt (~5 s)
```

Lit les 12 fichiers bruts de `data/raw/` (UCI Beijing Multi-Site Air Quality, CC BY 4.0) et écrit
dans `data/processed/` :

| Fichier | Contenu |
|---|---|
| `donnees.npz` | `X` (heures, stations, 19 variables normalisées), `cible` (classe HJ 633-2012 à +6 h, -1 si inconnue), `cible_pm25`, `pm25`, `pm25_mesure`, `temps` |
| `meta.json` | stations, variables, seuils, classes, découpage chronologique, paramètres ajustés sur le train, graphe des stations |
| `rapport_qualite.json` | chiffres de chaque étape (doublons, aberrantes, capteurs bloqués, imputation) |
| `flux_validation.csv`, `flux_test.csv` | mesures **brutes** rejouées par les agents (72 h d'historique en tête) |

`python -m sma.scenario` ajoute `flux_*_pannes.csv` et `pannes_*.json` (pannes injectées).

Le notebook `01_pretraitement.ipynb` documente chaque étape (pourquoi, effet avant/après).
Le module est réutilisé tel quel par l'entraînement, l'API et l'analyse des agents.
