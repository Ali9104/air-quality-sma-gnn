# Prédiction collaborative de la qualité de l'air

Douze stations de mesure de Pékin, représentées par des **agents JADE**, prévoient la classe de
qualité de l'air (PM2.5, norme chinoise HJ 633-2012) **6 heures à l'avance**. Les agents contrôlent leur
capteur, partagent leurs mesures, demandent de l'aide à leurs voisines quand ils sont incertains
(Contract Net + vote pondéré) et un Coordinateur choisit le modèle selon les performances récentes.
Les modèles comparés : persistance, gradient boosting, **LSTM**, **LSTM fédéré (FedAvg)**, **GNN** et un
ensemble.

- Rapport (données, prétraitement, modèles, architecture, résultats, limites, questions d'examen) :
  [docs/rapport.md](docs/rapport.md)
- Plan de la présentation : [docs/presentation.md](docs/presentation.md)
- Tous les résultats, figures comprises : [resultats/02_resultats.ipynb](resultats/02_resultats.ipynb)

## Contexte

- Master Big Data, Intelligence Artificielle et Applications Avancées — module Systèmes multi-agents
- Année 2026-2027, groupe 6

| Membre | Rôle |
| --- | --- |
| Ali Nouar | Systèmes multi-agents, JADE, intégration |
| Souhail El Bettachi | Prétraitement des données, construction du graphe |
| Youssef Benayed | GNN, évaluation, API REST |
| Mohamed Bakkouri | Tableau de bord, visualisation |

## Résultats principaux

| | F1 macro (test) |
| --- | --- |
| Persistance (référence) | 0,491 |
| LSTM / LSTM fédéré | 0,489 / 0,491 |
| GNN | 0,505 |
| **Ensemble final (modèle par défaut)** | **0,535** |

| Agents JADE, test avec pannes de capteurs injectées | F1 pendant les pannes | Pannes détectées |
| --- | --- | --- |
| Agents seuls | 0,23 | 59 % |
| Agents collaboratifs | **0,48** | **89 %** |

Détails, intervalles de confiance et tests de significativité : voir le rapport.

## Installation

Pré-requis : Git, **Python 3.11 à 3.13**, **Java 17** et **Maven** (pour les agents).

```bash
git clone https://github.com/Ali9104/air-quality-sma-gnn.git
cd air-quality-sma-gnn
python -m venv .venv
.venv\Scripts\activate            # Windows ; sous Linux / macOS : source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_env.py       # vérifie l'environnement
```

`torch` et `torch-geometric` sont fixés ensemble dans `requirements.txt` : une autre version de torch
peut casser torch-geometric.

**JADE (une seule fois).** JADE n'est pas sur Maven Central. Télécharger JADE 4.6.1 sur
<https://jade.tilab.com/>, puis installer le jar dans le dépôt Maven local :

```bash
mvn install:install-file "-Dfile=C:\JADE\lib\jade.jar" "-DgroupId=com.tilab.jade" "-DartifactId=jade" "-Dversion=4.6.1" "-Dpackaging=jar"
mvn -f agents/pom.xml test        # compile et lance les tests Java
```

Les données prétraitées, les modèles entraînés et les résultats sont déjà dans le dépôt : rien n'est à
télécharger ni à entraîner pour faire tourner le système.

## Lancer le système

Deux terminaux, depuis la racine du dépôt :

```bash
scripts\start_api.bat            # 1. service de modèles (http://127.0.0.1:8000)
scripts\start_dashboard.bat      # 2. tableau de bord (http://localhost:8501)
```

(sous Linux / macOS : `scripts/start_api.sh` et `scripts/start_dashboard.sh`.)

Dans le tableau de bord, choisir le mode des agents, les données (avec ou sans pannes), le modèle et la
vitesse, puis **Démarrer le rejeu**. Les données de test sont rejouées heure par heure (simulation). Le
fonctionnement des onglets est décrit dans [dashboard/README.md](dashboard/README.md).

Les agents peuvent aussi être lancés sans tableau de bord (journaux dans `runtime/`) :

```bash
scripts\start_jade.bat --mode collaboratif --flux data/processed/flux_test_pannes.csv --vitesse-ms 200
```

Options : [agents/README.md](agents/README.md).

## Reproduire les résultats

Chaque étape lit la sortie de la précédente. Les étapes d'entraînement et l'expérience sont longues
sur un processeur (jusqu'à plusieurs heures).

```bash
python preprocessing/pretraitement.py   # données brutes -> data/processed/
python -m sma.scenario                  # flux de rejeu avec pannes injectées
python -m modeles.entrainer             # modèles + choix des hyperparamètres (validation)
python -m modeles.ameliorer             # options du GNN, ensemble, modèle final
python -m modeles.evaluer               # évaluation unique sur le test -> resultats/
python -m sma.experience                # agents seuls / collaboratifs (API lancée à part)
python -m pytest                        # tests Python
```

Puis ouvrir `resultats/02_resultats.ipynb` et tout exécuter (environ 15 secondes : il ne fait que lire
les résultats).

## Organisation du dépôt

| Dossier | Contenu |
| --- | --- |
| `data/raw/` | 12 fichiers CSV d'origine (UCI Beijing Multi-Site, CC BY 4.0) |
| `data/processed/` | données prétraitées (`donnees.npz`, `meta.json`) et flux de rejeu |
| `preprocessing/` | prétraitement (`pretraitement.py`) et son notebook explicatif |
| `modeles/` | réseaux, entraînement, fédéré, évaluation ; `sauvegardes/` = modèles entraînés |
| `api/` | service de modèles FastAPI (sans état) |
| `agents/` | système multi-agent JADE (Java) |
| `sma/` | scénario de pannes et expérience collaboratif / seul |
| `dashboard/` | tableau de bord Streamlit |
| `resultats/` | métriques, prédictions du test, notebook de résultats et figures |
| `docs/` | rapport, présentation, schéma d'architecture |
| `tests/` | tests Python (pytest) |
| `scripts/` | lancement de l'API, des agents et du tableau de bord |

## Dépannage

- **Le tableau de bord indique « ancienne version de l'API »** : une ancienne API tourne sur le port
  8000. L'arrêter (`scripts\free_port_8000.bat`) puis relancer `scripts\start_api.bat`.
- **`Could not find artifact com.tilab.jade:jade:4.6.1`** : JADE n'est pas installé dans le dépôt
  Maven local (voir Installation).
- **`module 'torch.jit' has no attribute 'script'`** : versions de torch et torch-geometric
  incompatibles ; `python -m pip install -r requirements.txt --force-reinstall`.
- **Rien n'apparaît après Démarrer** : la première heure arrive après 10 à 20 secondes (compilation
  Maven) ; en cas d'échec, la fin du journal JADE s'affiche dans l'onglet Temps réel.

## Remerciements

UCI Machine Learning Repository pour le jeu de données *Beijing Multi-Site Air Quality* (Chen, 2017,
doi:10.24432/C5RK5G).
