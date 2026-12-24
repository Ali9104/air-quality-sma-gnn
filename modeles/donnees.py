"""Accès aux données prétraitées (Phase 1) pour l'entraînement et l'évaluation.

Un échantillon est un couple (t, station) :
  entrée = les 24 dernières heures X[t-23 .. t] (toutes les variables normalisées),
  cible  = classe HJ 633-2012 du PM2.5 mesuré à t+6 (cible[t] dans donnees.npz).
Les cibles manquantes (PM2.5 non mesuré à t+6) valent -1 et sont ignorées.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "preprocessing"))
import pretraitement as pp  # noqa: E402

SAUVEGARDES = RACINE / "modeles" / "sauvegardes"
RESULTATS = RACINE / "resultats"
N_CLASSES = len(pp.CLASSES)
PARTIES = ("train", "validation", "test")


@dataclass
class Donnees:
    X: np.ndarray          # (T, N, F) float32, variables normalisées
    cible: np.ndarray      # (T, N) int8, classe à t+6, -1 si inconnue
    cible_pm25: np.ndarray # (T, N) float32, PM2.5 mesuré à t+6 (µg/m³), NaN si inconnu
    meta: dict
    heures: dict           # partie -> tableau des heures t utilisables

    @property
    def n_stations(self):
        return self.X.shape[1]

    @property
    def n_features(self):
        return self.X.shape[2]

    def echantillons(self, partie, station=None):
        """Couples (t, n) à cible connue, triés par heure puis station."""
        t = self.heures[partie]
        stations = range(self.n_stations) if station is None else [station]
        tt, nn = np.meshgrid(t, list(stations), indexing="ij")
        tt, nn = tt.ravel(), nn.ravel()
        garde = self.cible[tt, nn] >= 0
        return tt[garde], nn[garde]

    def heures_completes(self, partie):
        """Heures t où au moins une station a une cible connue (pour le GNN)."""
        t = self.heures[partie]
        return t[(self.cible[t] >= 0).any(axis=1)]


def charger(dossier=pp.OUT, marge=pp.FENETRE):
    """marge : historique minimal (heures) exigé dans la partie ; 48 pour comparer
    équitablement des modèles à fenêtre de 24 h et de 48 h sur les mêmes échantillons."""
    arrays, meta = pp.charger_donnees(dossier)
    heures = {}
    for p in PARTIES:
        debut, fin = meta["decoupage"][p]["heures"]
        heures[p] = np.arange(debut + marge - 1, fin - pp.HORIZON)
    # réentraînement final : train et validation réunis (chaque fenêtre reste dans sa partie)
    heures["train+validation"] = np.concatenate([heures["train"], heures["validation"]])
    return Donnees(arrays["X"], arrays["cible"], arrays["cible_pm25"], meta, heures)


# ---------------------------------------------------------------- fenêtres
def _decalages(fenetre):
    return np.arange(-(fenetre - 1), 1)       # -23 .. 0 pour 24 h


def fenetres_station(X, t, n, fenetre=pp.FENETRE):
    """(B, L, F) : historique de la station n jusqu'à l'heure t (incluse)."""
    return X[t[:, None] + _decalages(fenetre), n[:, None]]


def fenetres_graphe(X, t, fenetre=pp.FENETRE):
    """(B, L, N, F) : historique de toutes les stations jusqu'à l'heure t."""
    return X[t[:, None] + _decalages(fenetre)]


def vers_echelle_modele(pm25, meta):
    """µg/m³ -> log puis z-score (échelle de la cible de régression)."""
    p = meta["params"]
    return (np.log1p(pm25) - p["moyenne"]["PM2.5"]) / p["ecart_type"]["PM2.5"]


def vers_microgrammes(z, meta):
    p = meta["params"]
    return np.expm1(z * p["ecart_type"]["PM2.5"] + p["moyenne"]["PM2.5"])


def poids_classes(cibles):
    """Poids inverses de la fréquence (comme class_weight='balanced' de scikit-learn)."""
    compte = np.bincount(cibles, minlength=N_CLASSES).astype(np.float64)
    compte[compte == 0] = 1
    return torch.tensor(compte.sum() / (N_CLASSES * compte), dtype=torch.float32)


def aretes(meta):
    """Graphe des stations au format PyTorch Geometric : (edge_index, edge_weight)."""
    poids = np.asarray(meta["graphe"]["poids"], dtype=np.float32)
    src, dst = np.nonzero(poids)
    return (torch.tensor(np.stack([src, dst]), dtype=torch.long),
            torch.tensor(poids[src, dst], dtype=torch.float32))


def orientations(meta):
    """(E, 2) : direction unitaire (est, nord) de chaque arête, de la source vers la cible."""
    ei, _ = aretes(meta)
    coords = np.array([meta["graphe"]["coordonnees"][s] for s in meta["stations"]])  # (lat, lon)
    src, dst = ei.numpy()
    lat_moy = np.radians(coords[:, 0].mean())
    est = (coords[dst, 1] - coords[src, 1]) * np.cos(lat_moy)
    nord = coords[dst, 0] - coords[src, 0]
    v = np.stack([est, nord], 1)
    return torch.tensor(v / np.linalg.norm(v, axis=1, keepdims=True), dtype=torch.float32)


def pm25_courant(fenetre, meta):
    """PM2.5 (µg/m³, imputé) à la dernière heure d'une fenêtre (..., 24, N, F) -> (..., N).

    On inverse la normalisation puis le log : exp(z * écart-type + moyenne) - 1.
    """
    i = meta["features"].index("PM2.5")
    return vers_microgrammes(fenetre[..., -1, :, i], meta)
