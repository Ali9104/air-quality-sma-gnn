# Modèles de prédiction (MLP / GCN) et API FastAPI

Partie de **Youssef Benayed** : prédire le **PM2.5 à l'heure suivante (t+1)** pour chaque station,
comparer un modèle **individuel** (MLP) à un modèle **collaboratif** (GCN, PyTorch Geometric),
et exposer le tout via une API **FastAPI** consommée par le `PredictionAgent` JADE.

## 1. Contenu

| Chemin | Rôle |
|---|---|
| `gnn/config.py` | Chemins, stations, features, hyperparamètres |
| `gnn/data.py` | Chargement des `train/validation/test.csv` de Souhail, sous-graphe des stations |
| `gnn/models.py` | `NodeMLP`, `StationGCN` (avec option `skip`) |
| `gnn/train.py` | Entraînement (5 graines), sauvegarde des poids |
| `gnn/tune.py` | Choix du taux d'apprentissage, **validation uniquement** |
| `gnn/evaluate.py` | Évaluation sur le test, tableaux, intervalles de confiance, graphiques |
| `gnn/inference.py` | Rechargement des poids et prédiction depuis des valeurs brutes |
| `api/main.py` | API FastAPI (`GET /health`, `POST /predict`) — voir [`api/README.md`](../api/README.md) |
| `models/` | Poids déployés (`<modèle>_<config>.pt`) et toutes les graines (`models/runs/`) |
| `docs/results/` | Métriques (`metrics_*.json/.md`), historiques d'entraînement, sonde du taux d'apprentissage |
| `docs/figures/` | Graphiques |
| `tests/` | 31 tests `pytest` (données, modèles, API) |

## 2. Installation et reproduction

Python 3.11+ (testé avec 3.13).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt            # installe torch, torch_geometric, fastapi, ...

# Les données prétraitées sont déjà dans data/processed (branche de Souhail).
python -m gnn.tune --config 3st            # (optionnel) sonde du taux d'apprentissage, validation seule
python -m gnn.train --config 3st           # ~2 min sur CPU : 3 modèles x 5 graines
python -m gnn.evaluate --config 3st        # métriques + graphiques sur le test
python -m gnn.train --config 12st          # expérience complémentaire (graphe complet)
python -m gnn.evaluate --config 12st

python -m pytest tests -q                  # 31 tests
uvicorn api.main:app --port 8000           # API
```

Reproductibilité : graines fixées (0 à 4), découpe chronologique fournie par le prétraitement,
exécution CPU. Les résultats sont reproductibles à l'arrondi flottant près.

## 3. Données et format d'entrée

- **Entrée d'un échantillon** : la matrice **N stations × 4 features** de l'heure `t`, dans l'ordre
  `PM2.5, PM10, TEMP, HUM` (ordre des agents JADE). Pour JADE : N = 3, soit la matrice 3 × 4 du `PredictionAgent`.
- **Cible** : PM2.5 mesuré à `t+1` (µg/m³), non normalisé.
- **Normalisation** : z-score par feature (moyenne et écart-type **communs à toutes les stations**, calculés
  sur le train seul, `data/processed/normalization.json`). L'API reçoit des valeurs **brutes** et normalise
  elle-même : les paramètres sont stockés dans chaque fichier de poids.
- **Masque `valid`** : seules les stations dont l'entrée est complète et dont la cible est réellement mesurée
  comptent dans la perte et dans les métriques.
- **Découpe** (chronologique, 70/15/15 %) : train 2013-03 → 2015-12, validation 2015-12 → 2016-07,
  test 2016-07 → 2017-02. Aucun recouvrement.
- **Vérification anti-fuite** (`tests/test_models_data.py`) : pour tous les échantillons valides, la cible de
  l'heure `t` est exactement le PM2.5 mesuré à `t+1` (écart < 0,01 µg/m³) — la cible n'est jamais une valeur imputée,
  et aucune information postérieure à `t` n'est dans les entrées.

### Graphe

Sous-graphe induit par les stations dans `adjacency_matrix.csv` (3 plus proches voisines, symétrisé, Souhail).
Pour les 3 stations JADE, on retrouve exactement la chaîne `Aotizhongxin ↔ Changping ↔ Dingling`
(pas d'arête Aotizhongxin–Dingling), soit la topologie du SMA d'Ali. Arêtes non pondérées.

## 4. Modèles

Tous les modèles ont **la même taille** (2 couches cachées de 64 unités, ReLU, dropout 0,1, tête linéaire,
4 545 paramètres) : la seule différence est l'échange d'information entre stations.

| Modèle | Description |
|---|---|
| **MLP (individuel)** | MLP à poids partagés appliqué à chaque station séparément, sans voisins |
| **GCN simple** | 2 × `GCNConv` + tête linéaire (modèle collaboratif demandé) |
| **GCN + skip** | Idem, mais la tête reçoit aussi les 4 features propres de la station (+4 paramètres) |

Perte : MSE masquée sur le PM2.5 standardisé. Adam, lr = 1e-2, batch 256, arrêt anticipé (patience 10) sur la
MAE de validation. Le modèle déployé de chaque type est la graine de plus faible MAE de **validation**.

### Pourquoi une variante « GCN + skip » ?

J'ai commencé par le GCN simple, comme convenu. Il sous-ajuste : sa perte d'entraînement (≈ 0,098) reste bien
au-dessus de celle du MLP (≈ 0,068), quel que soit le taux d'apprentissage (`docs/results/lr_probe_3st.json`).
L'hypothèse : la normalisation symétrique de `GCNConv` mélange le PM2.5 propre de la station avec celui de
voisines, parfois éloignées (Aotizhongxin–Changping : 30 km), alors que le meilleur prédicteur de PM2.5(t+1) est
PM2.5(t) de la station elle-même. Ajouter les features propres à l'entrée de la tête corrige cela avec une
modification minimale. **Ce choix a été fait sur la validation uniquement** (`gnn.tune` ne charge jamais le test).
Le GCN simple reste entraîné et rapporté ci-dessous.

## 5. Protocole d'évaluation

- Mêmes points de test pour tous les modèles (masque `valid`), métriques en µg/m³ : **MAE, RMSE, R²**.
- **Baseline de persistance** : PM2.5(t+1) prédit = PM2.5(t). Elle est très forte (R² ≈ 0,94) ; tout modèle doit
  d'abord la battre pour être utile.
- Moyenne ± écart-type sur **5 graines**.
- Différences entre modèles avec **IC 95 % bootstrap par blocs de jours** (2000 rééchantillonnages), car les
  heures consécutives sont corrélées.
- Le test n'est utilisé qu'à la fin ; taux d'apprentissage et variante `skip` ont été choisis sur la validation.

## 6. Résultats (jeu de test, 2016-07 → 2017-02)

### 3 stations JADE (modèle déployé dans l'API) — 15 383 points valides

| Modèle | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---|---|
| Persistance | 10,16 | 19,77 | 0,944 |
| MLP (individuel) | 10,30 ± 0,12 | 19,59 ± 0,14 | 0,945 ± 0,001 |
| GCN simple | 14,22 ± 0,17 | 25,92 ± 0,19 | 0,904 ± 0,001 |
| **GCN + skip** | **10,09 ± 0,05** | **19,13 ± 0,05** | **0,947 ± 0,000** |

| Comparaison (modèles déployés) | Δ MAE | IC 95 % | Δ RMSE | IC 95 % |
|---|---|---|---|---|
| GCN + skip − MLP | −0,10 | [−0,20 ; +0,00] | −0,30 | [−0,49 ; −0,13] |
| GCN simple − MLP | +3,88 | [+3,16 ; +4,59] | +6,24 | [+4,67 ; +7,91] |

### 12 stations (graphe complet de Souhail) — 61 703 points valides

| Modèle | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---|---|
| Persistance | 10,80 | 21,58 | 0,946 |
| MLP (individuel) | 10,93 ± 0,15 | 21,50 ± 0,33 | 0,946 ± 0,002 |
| GCN simple | 14,65 ± 0,19 | 26,51 ± 0,19 | 0,918 ± 0,001 |
| **GCN + skip** | **10,58 ± 0,03** | **20,57 ± 0,07** | **0,951 ± 0,000** |

GCN + skip − MLP : ΔMAE = −0,22 [−0,29 ; −0,14], ΔRMSE = −0,70 [−0,83 ; −0,56].

### Lecture honnête des résultats

1. **Le MLP individuel n'améliore pas la persistance** : à 1 h, le PM2.5 courant explique déjà ~94 % de la variance.
2. **Le GCN simple est nettement moins bon** que le MLP et la persistance (différence significative, IC loin de 0).
3. **Le GCN + skip est le meilleur modèle**, mais le gain est **modeste** : −1 à −2 % de MAE et ≈ −1,5 % de RMSE sur
   3 stations (la MAE est à la limite de la significativité), −2 % de MAE et −3 % de RMSE sur 12 stations
   (significatif). La collaboration spatiale aide, surtout avec le graphe dense ; sur la chaîne à 3 stations,
   dont un lien de 30 km, l'apport est faible.
4. Les erreurs se concentrent sur les **changements brusques** (arrivée/départ d'un épisode de pollution) :
   toutes les approches prédisent avec un décalage d'une heure (voir `timeseries_3st.png`).

### Graphiques

| 3 stations | 12 stations |
|---|---|
| `docs/figures/training_curves_3st.png` | `docs/figures/training_curves_12st.png` |
| `docs/figures/metrics_comparison_3st.png` | `docs/figures/metrics_comparison_12st.png` |
| `docs/figures/per_station_mae_3st.png` | `docs/figures/per_station_mae_12st.png` |
| `docs/figures/pred_vs_obs_3st.png` | `docs/figures/pred_vs_obs_12st.png` |
| `docs/figures/timeseries_3st.png` | `docs/figures/timeseries_12st.png` |

![Comparaison 3 stations](../docs/figures/metrics_comparison_3st.png)
![Courbes d'entraînement 3 stations](../docs/figures/training_curves_3st.png)

## 7. API

Voir [`api/README.md`](../api/README.md) pour le contrat JSON, les exemples `curl` et les points à valider avec Ali.

```bash
uvicorn api.main:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @api/examples/predict_request.json
```

## 8. Limites connues

- **Un seul pas de temps en entrée** (heure `t`), aligné sur la matrice 3 × 4 du `PredictionAgent`. Un historique
  de quelques heures améliorerait probablement les prédictions mais change le contrat JADE.
- **Entrées JADE simulées** : le SMA génère aujourd'hui des mesures simulées ; les modèles sont entraînés sur des
  données réelles de Pékin (2013-2017). Les prédictions de l'API ne sont significatives que sur des mesures réelles.
- **Stations voisines sans mesure valide** : leur entrée vaut 0 (moyenne du train) et participe quand même à
  l'agrégation du GCN ; seul le masque de la perte les exclut.
- Taux d'apprentissage choisi sur les 3 stations puis réutilisé pour 12 ; largeur, dropout et profondeur non optimisés.
- Arêtes non pondérées ; la version pondérée par la distance (`adjacency_weighted.csv`) n'est pas testée.
- Évaluation hors ligne uniquement : pas encore de test d'intégration avec le `PredictionAgent` Java.
