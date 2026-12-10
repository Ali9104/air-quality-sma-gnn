"""Chargement des modeles entraines et prediction a partir de valeurs brutes.

Utilise par gnn/evaluate.py et par l'API FastAPI. Les parametres de
normalisation sont stockes dans chaque fichier de poids : l'API n'a donc besoin
que du dossier models/ et recoit des valeurs en unites physiques.
"""
from pathlib import Path

import numpy as np
import torch

from gnn.config import MODEL_KINDS, MODELS
from gnn.models import build_model


def load_model(path):
    """Recharge un modele et ses metadonnees depuis un fichier de poids."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["kind"], ckpt["edge_index"], len(ckpt["stations"]),
                        ckpt["hidden"], ckpt["dropout"], in_dim=len(ckpt["features"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class Predictor:
    """Ensemble des modeles deployes d'une configuration (par defaut : 3 stations JADE)."""

    def __init__(self, config="3st", models_dir=MODELS):
        self.config = config
        self.models, self.meta = {}, {}
        for kind in MODEL_KINDS:
            path = Path(models_dir) / f"{kind}_{config}.pt"
            if path.exists():
                self.models[kind], self.meta[kind] = load_model(path)
        if not self.models:
            raise FileNotFoundError(
                f"Aucun modele {config} dans {models_dir}. Lancer : python -m gnn.train --config {config}")
        first = next(iter(self.meta.values()))
        self.stations = list(first["stations"])
        self.features = list(first["features"])

    @property
    def kinds(self):
        return list(self.models)

    def predict(self, kind, values):
        """values : (N, 4) valeurs brutes (ug/m3, ug/m3, degC, %) dans l'ordre des stations.

        Retourne le PM2.5 prevu a t+1 pour chaque station, en ug/m3 (>= 0).
        """
        meta = self.meta[kind]
        x = np.asarray(values, dtype=np.float32)
        if x.shape != (len(self.stations), len(self.features)):
            raise ValueError(f"Forme attendue {(len(self.stations), len(self.features))}, recu {x.shape}")
        mean = np.array(meta["feature_mean"], dtype=np.float32)
        std = np.array(meta["feature_std"], dtype=np.float32)
        with torch.no_grad():
            z = self.models[kind](torch.from_numpy((x - mean) / std)[None])[0].numpy()
        return np.clip(z * meta["target_std"] + meta["target_mean"], 0.0, None)
