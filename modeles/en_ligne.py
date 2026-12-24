"""Préparation EN LIGNE : mesures brutes récentes -> fenêtre normalisée pour les modèles.

Utilisé par l'API (agents) et par l'analyse de l'expérience. Mêmes fonctions que le
prétraitement hors ligne (pretraitement.nettoyer puis transformer), avec les paramètres
ajustés sur le train : aucune statistique n'est recalculée en ligne.

Il faut au moins 24 h d'historique ; 48 h ou plus rendent la détection des capteurs
bloqués (24 h) et le report sur 3 h identiques au calcul hors ligne.
"""
import numpy as np
import pandas as pd

from .donnees import pp

COLONNES = ["timestamp", "station"] + pp.MESURES + ["wd"]


def fenetre_depuis_brut(lignes, stations, meta, longueur=pp.FENETRE, independantes=False):
    """lignes : liste de dicts ou DataFrame (timestamp, station, mesures, wd), valeurs
    manquantes = None/NaN. Renvoie (fenêtre (longueur, n_stations, F), dernière heure).

    independantes=True : chaque station est traitée comme si elle était seule (pas
    d'imputation par la moyenne des autres stations). Sert à traiter en un seul calcul
    les requêtes de plusieurs agents sans mélanger leurs données."""
    df = pd.DataFrame(lignes)
    for c in COLONNES:
        if c not in df:
            df[c] = np.nan
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for c in pp.MESURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["station"].isin(stations)].drop_duplicates(["timestamp", "station"], keep="last")
    if df.empty:
        raise ValueError("Aucune mesure pour les stations demandées")
    fin = df["timestamp"].max()
    heures = pd.date_range(max(df["timestamp"].min(), fin - pd.Timedelta(hours=71)), fin,
                           freq="h")
    if len(heures) < longueur:
        raise ValueError(f"Historique trop court : {len(heures)} h, il en faut {longueur}")
    grille = pd.MultiIndex.from_product([heures, stations], names=["timestamp", "station"])
    df = df.set_index(["timestamp", "station"])[pp.MESURES + ["wd"]].reindex(grille)
    params = meta["params"]
    propre = pp.nettoyer(df, params["planchers"])
    X, _ = pp.transformer(propre, params, spatial=not independantes)
    X = X.to_numpy().reshape(len(heures), len(stations), len(pp.FEATURES))
    return X[-longueur:], fin
