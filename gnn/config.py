"""Configuration commune : chemins, stations, features, hyperparametres."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RUNS = MODELS / "runs"
FIGURES = ROOT / "docs" / "figures"
RESULTS = ROOT / "docs" / "results"

# Ordre des features : identique a celui des agents JADE (AgentConfig) et a
# normalization.json : PM2.5, PM10, temperature, humidite relative.
FEATURES = ["PM2.5", "PM10", "TEMP", "HUM"]

# Stations du prototype JADE (ordre impose par PredictionAgent).
JADE_STATIONS = ["Aotizhongxin", "Changping", "Dingling"]

# Deux jeux d'experiences :
#  - "3st"  : les 3 stations du SMA JADE, c'est le modele deploye dans l'API ;
#  - "12st" : le graphe complet prepare par Souhail (experience complementaire).
CONFIGS = ("3st", "12st")
MODEL_KINDS = ("mlp", "gcn", "gcn_skip")

# Hyperparametres volontairement simples.
HIDDEN = 64
DROPOUT = 0.1
LEARNING_RATE = 1e-2   # choisi sur la validation (voir gnn/tune.py)
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE = 10
SEEDS = (0, 1, 2, 3, 4)


def normalization():
    """Parametres z-score calcules sur le train seul par le pretraitement."""
    with open(DATA / "normalization.json", encoding="utf-8") as f:
        return json.load(f)


def stations_for(config):
    """Liste ordonnee des stations d'une configuration."""
    if config == "3st":
        return list(JADE_STATIONS)
    if config == "12st":
        return list(normalization()["stations"])
    raise ValueError(f"Configuration inconnue : {config!r} (attendu : {CONFIGS})")
