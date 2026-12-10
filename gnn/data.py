"""Chargement des jeux train / validation / test prepares par le pretraitement.

Un echantillon = une heure t. Il contient la matrice N x 4 des features
normalisees (une ligne par station) et la cible PM2.5 a t+1 (ug/m3) de chaque
station. Le masque `valid` indique quelles stations ont une entree complete et
une cible reellement mesuree : seules celles-ci comptent dans la perte et dans
les metriques.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from gnn.config import DATA, FEATURES, normalization, stations_for


@dataclass
class Split:
    X: torch.Tensor        # (T, N, 4) features normalisees
    y: torch.Tensor        # (T, N)    PM2.5 a t+1, en ug/m3 (non normalise)
    mask: torch.Tensor     # (T, N)    True si l'echantillon station est exploitable
    times: np.ndarray      # (T,)      horodatage de l'heure t

    def __len__(self):
        return self.X.shape[0]


def load_split(name, stations):
    """Charge un fichier CSV et le met en forme (T, N, ...) dans l'ordre `stations`."""
    df = pd.read_csv(DATA / f"{name}.csv", parse_dates=["timestamp"])
    df = df[df["station"].isin(stations)].copy()
    df["station"] = pd.Categorical(df["station"], categories=stations, ordered=True)
    df = df.sort_values(["timestamp", "station"])

    n = len(stations)
    if len(df) % n != 0:
        raise ValueError(f"{name}.csv : nombre de lignes incoherent pour {n} stations")
    order = df["station"].to_numpy().reshape(-1, n)
    if not (order == np.array(stations)).all():
        raise ValueError(f"{name}.csv : ordre des stations incorrect")

    t = len(df) // n
    X = df[FEATURES].to_numpy(dtype=np.float32).reshape(t, n, len(FEATURES))
    y = df["target_PM2.5"].to_numpy(dtype=np.float32).reshape(t, n)
    mask = df["valid"].to_numpy().astype(bool).reshape(t, n)
    times = df["timestamp"].to_numpy().reshape(t, n)[:, 0]

    keep = mask.any(axis=1)  # une heure sans aucune station exploitable n'apporte rien
    return Split(torch.from_numpy(X[keep]), torch.from_numpy(y[keep]),
                 torch.from_numpy(mask[keep]), times[keep])


def load_all(config):
    stations = stations_for(config)
    return stations, {name: load_split(name, stations)
                      for name in ("train", "validation", "test")}


def load_edge_index(stations):
    """Aretes du sous-graphe induit par `stations` (matrice d'adjacence de Souhail).

    Pour les 3 stations JADE, on retrouve exactement la chaine
    Aotizhongxin <-> Changping <-> Dingling.
    """
    adjacency = pd.read_csv(DATA / "adjacency_matrix.csv", index_col=0)
    sub = adjacency.loc[stations, stations].to_numpy()
    if not (sub == sub.T).all():
        raise ValueError("La matrice d'adjacence doit etre symetrique")
    src, dst = np.nonzero(sub)
    return torch.tensor(np.stack([src, dst]), dtype=torch.long)


def target_scaling():
    """Moyenne et ecart-type du PM2.5 (train), pour normaliser/denormaliser la cible."""
    params = normalization()
    return float(params["mean"]["PM2.5"]), float(params["std"]["PM2.5"])


def feature_scaling():
    params = normalization()
    mean = np.array([params["mean"][f] for f in FEATURES], dtype=np.float32)
    std = np.array([params["std"][f] for f in FEATURES], dtype=np.float32)
    return mean, std
