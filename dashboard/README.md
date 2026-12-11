# Dashboard qualité de l’air à Pékin

Le dashboard charge les séries du projet, affiche le réseau collaboratif et exécute les GCN déjà entraînés. Les configurations à 3 et 12 stations utilisent les mêmes fichiers et conventions que le pipeline Python existant.

## Démarrer

Depuis la racine du projet, avec Python 3.11 ou 3.12 :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

Sous Windows, activer l’environnement avec `.venv\Scripts\Activate.ps1` dans PowerShell. Ouvrir http://localhost:8501. L’API FastAPI et JADE peuvent rester arrêtés.

## Lire les résultats

| Vue | Source et portée |
| --- | --- |
| Indicateurs et courbes | `data/processed/air_quality_clean.csv`. Moyennes sur les valeurs disponibles après prétraitement. Le compteur indique les lignes station-heure. |
| Réseau collaboratif | `stations.json` et `adjacency_matrix.csv` dans `data/processed/`. La configuration sélectionne le sous-graphe et le filtre de station met en évidence les nœuds. |
| Prévisions GNN | Poids GCN et GCN + skip dans `models/`. Le pipeline prédit sur `test.csv` en conservant l’ordre des stations du checkpoint. Les dates affichées sont celles des cibles à t+1 et les points invalides sont exclus. |
| Métriques | `docs/results/metrics_{3st,12st}.json`. MAE, RMSE et R² des poids déployés et de la persistance sur l’ensemble du test de la configuration. |

Les deux bornes de la période sont incluses. Par défaut, la période couvre les 28 derniers jours des données historiques. La résolution journalière calcule la moyenne des points horaires disponibles. Une période en dehors du jeu de test peut afficher des observations sans afficher de prévision.

## Vérification

```bash
python -m pytest -q
```

Dans le navigateur, passer de 3 à 12 stations, choisir une station et une période, puis vérifier les quatre onglets. Choisir une date de 2013 pour vérifier l’état sans prévision.

Les captures d’écran se trouvent dans `dashboard/screenshots/`.
