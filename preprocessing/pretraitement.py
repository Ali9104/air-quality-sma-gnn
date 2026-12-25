"""Prétraitement du jeu Beijing Multi-Site Air Quality (UCI, CC BY 4.0).

Usage (racine du dépôt) : python preprocessing/pretraitement.py

Le même module sert à l'entraînement (hors ligne) et à l'application (API, agents) :
    nettoyer()     règles fixes, sans paramètre appris (bornes, capteurs bloqués)
    ajuster()      statistiques apprises sur le TRAIN uniquement (médianes, moyennes, écarts-types)
    transformer()  imputation + variables dérivées + normalisation, avec les paramètres d'ajuster()

Cible : classe de qualité de l'air (norme chinoise HJ 633-2012, seuils PM2.5) dans HORIZON heures.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

STATIONS = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
            "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]
POLLUANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
METEO = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
MESURES = POLLUANTS + METEO

# Bornes physiques (µg/m³, °C, hPa, mm, m/s). O3 > 1000 : 3 valeurs isolées, la suivante vaut 674.
BORNES = {"PM2.5": (0, 1000), "PM10": (0, 1000), "SO2": (0, 1000), "NO2": (0, 1000),
          "CO": (0, 20000), "O3": (0, 1000), "TEMP": (-40, 50), "PRES": (950, 1060),
          "DEWP": (-50, 35), "RAIN": (0, 150), "WSPM": (0, 40)}
# Capteur bloqué : même valeur >= 24 h d'affilée, au-dessus du plancher de détection.
# SO2 exclu : ses valeurs sont arrondies à l'unité, les longues séries constantes sont normales.
BLOCAGE_HEURES = 24
BLOCAGE_VARIABLES = ["PM2.5", "PM10", "NO2", "CO", "O3"]
BLOCAGE_QUANTILE = 0.05
TROU_MAX = 3  # heures comblées par report de la dernière valeur (causal)

DIRECTIONS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
LOG = POLLUANTS + ["RAIN"]  # distributions très asymétriques -> log(1 + x)
TEMPS = ["heure_sin", "heure_cos", "jour_sin", "jour_cos", "weekend"]
FEATURES = POLLUANTS + METEO + ["vent_sin", "vent_cos"] + TEMPS + ["pm25_impute"]
NORMALISEES = POLLUANTS + METEO

# Norme HJ 633-2012, seuils PM2.5 (µg/m³), définis sur la moyenne 24 h ; appliqués ici à l'horaire.
SEUILS = [35, 75, 115, 150, 250]
CLASSES = ["Excellent", "Bon", "Légèrement pollué", "Modérément pollué",
           "Fortement pollué", "Gravement pollué"]
HORIZON = 6   # heures
FENETRE = 24  # heures d'historique en entrée
PARTS = {"train": 0.70, "validation": 0.15, "test": 0.15}

# Coordonnées (lat, lon) des stations, publiées dans :
# https://pmc.ncbi.nlm.nih.gov/articles/PMC9510312/
COORDS = {
    "Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220), "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655), "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352),
}
K_VOISINS = 3

log = logging.getLogger("pretraitement")


# ---------------------------------------------------------------- chargement
def charger_brut(dossier=RAW):
    """Les 12 CSV bruts en une table longue (une ligne = une station, une heure)."""
    fichiers = sorted(Path(dossier).glob("PRSA_Data_*.csv"))
    if len(fichiers) != 12:
        raise FileNotFoundError(f"12 fichiers attendus dans {dossier}, trouvés : {len(fichiers)}")
    brut = pd.concat((pd.read_csv(f) for f in fichiers), ignore_index=True)
    brut["timestamp"] = pd.to_datetime(brut[["year", "month", "day", "hour"]])
    return brut[["timestamp", "station"] + MESURES + ["wd"]]


def classe(pm25):
    """Indice de classe HJ 633-2012 (0 à 5) ; NaN reste NaN."""
    pm25 = np.asarray(pm25, dtype=float)
    out = np.digitize(pm25, SEUILS, right=True).astype(float)
    out[np.isnan(pm25)] = np.nan
    return out


# ---------------------------------------------------------------- nettoyage
def aligner(brut, rapport=None):
    """Supprime les doublons et place chaque station sur une grille horaire complète."""
    avant = len(brut)
    brut = brut.drop_duplicates(["station", "timestamp"])
    heures = pd.date_range(brut["timestamp"].min(), brut["timestamp"].max(), freq="h")
    grille = pd.MultiIndex.from_product([heures, STATIONS], names=["timestamp", "station"])
    df = brut.set_index(["timestamp", "station"]).reindex(grille)
    if rapport is not None:
        rapport["doublons"] = {"lignes_brutes": avant, "supprimes": avant - len(brut)}
        rapport["alignement"] = {"heures": len(heures), "lignes_grille": len(df),
                                 "lignes_ajoutees": len(df) - len(brut)}
    return df


def nettoyer(df, planchers, rapport=None):
    """Valeurs impossibles et capteurs bloqués -> NaN. `planchers` : quantile 5 % (train)."""
    df = df.copy()
    hors_bornes = {}
    for col, (bas, haut) in BORNES.items():
        faux = df[col].notna() & ~df[col].between(bas, haut)
        hors_bornes[col] = int(faux.sum())
        df.loc[faux, col] = np.nan
    faux = df["DEWP"] > df["TEMP"] + 0.5  # point de rosée au-dessus de la température
    hors_bornes["DEWP>TEMP"] = int(faux.sum())
    df.loc[faux, "DEWP"] = np.nan

    bloques = {}
    for col in BLOCAGE_VARIABLES:
        valeur = df[col]
        station = df.index.get_level_values("station")
        serie = (valeur.ne(valeur.groupby(station).shift())).groupby(station).cumsum()
        longueur = valeur.groupby([station, serie]).transform("size")
        faux = valeur.notna() & (longueur >= BLOCAGE_HEURES) & (valeur > planchers[col])
        bloques[col] = int(faux.sum())
        df.loc[faux, col] = np.nan
    if rapport is not None:
        rapport["aberrantes"] = {"hors_bornes": hors_bornes, "capteurs_bloques": bloques,
                                 "pm25_sup_pm10_conserves": int((df["PM2.5"] > df["PM10"]).sum())}
    return df


def planchers_detection(df):
    return {col: float(df[col].quantile(BLOCAGE_QUANTILE)) for col in BLOCAGE_VARIABLES}


# ---------------------------------------------------------------- ajustement (train)
def ajuster(df_train):
    """Paramètres appris sur le train : médianes par station, moyenne / écart-type."""
    imputé = _imputer(df_train, mediane=None)
    derive = _deriver(imputé)
    moyenne = derive[NORMALISEES].mean()
    ecart = derive[NORMALISEES].std(ddof=0).replace(0, 1.0)
    medianes = df_train.groupby(level="station")[MESURES].median()
    return {"moyenne": moyenne.to_dict(), "ecart_type": ecart.to_dict(),
            "medianes": medianes.to_dict(orient="index"),
            "vent_mode": df_train["wd"].mode().iloc[0]}


# ---------------------------------------------------------------- transformation
def _imputer(df, mediane, rapport=None, spatial=True):
    """1) report causal <= 3 h ; 2) moyenne des autres stations à la même heure ;
    3) médiane de la station (train). Aucune valeur future n'est utilisée.
    spatial=False : saute l'étape 2 (station qui ne connaît que ses propres mesures)."""
    df = df.copy()
    station = df.index.get_level_values("station")
    manquant_initial = df["PM2.5"].isna()
    avant = df[MESURES].isna().sum()

    df[MESURES + ["wd"]] = df[MESURES + ["wd"]].groupby(station).ffill(limit=TROU_MAX)
    apres_report = df[MESURES].isna().sum()

    heure = df.index.get_level_values("timestamp")
    if spatial:
        df[MESURES] = df[MESURES].fillna(df[MESURES].groupby(heure).transform("mean"))
    apres_spatial = df[MESURES].isna().sum()

    if mediane is not None:
        med = pd.DataFrame(mediane).T.reindex(station)
        med.index = df.index
        df[MESURES] = df[MESURES].fillna(med[MESURES])
    # pm25_impute = 1 si le PM2.5 manquait (ou était invalide) et a été comblé
    df["pm25_impute"] = (manquant_initial & df["PM2.5"].notna()).astype(float)
    if rapport is not None:
        rapport["imputation"] = {
            col: {"manquants": int(avant[col]),
                  "report_3h": int(avant[col] - apres_report[col]),
                  "spatial": int(apres_report[col] - apres_spatial[col]),
                  "mediane": int(apres_spatial[col] - df[col].isna().sum())}
            for col in MESURES}
    return df


def _deriver(df):
    """Encodage du vent, variables temporelles cycliques, log des distributions asymétriques."""
    out = df.copy()
    angle = out["wd"].map({d: i * 2 * np.pi / 16 for i, d in enumerate(DIRECTIONS)})
    out["vent_sin"], out["vent_cos"] = np.sin(angle), np.cos(angle)
    t = out.index.get_level_values("timestamp")
    out["heure_sin"], out["heure_cos"] = np.sin(2 * np.pi * t.hour / 24), np.cos(2 * np.pi * t.hour / 24)
    jour = t.day_of_year - 1
    out["jour_sin"], out["jour_cos"] = np.sin(2 * np.pi * jour / 365.25), np.cos(2 * np.pi * jour / 365.25)
    out["weekend"] = (t.day_of_week >= 5).astype(float)
    out[LOG] = np.log1p(out[LOG].clip(lower=0))
    return out


def transformer(df, params, rapport=None, spatial=True):
    """Table nettoyée -> features normalisées (mêmes étapes hors ligne et en ligne)."""
    imputé = _imputer(df, params["medianes"], rapport, spatial)
    imputé["wd"] = imputé["wd"].fillna(params["vent_mode"])
    derive = _deriver(imputé)
    moyenne, ecart = pd.Series(params["moyenne"]), pd.Series(params["ecart_type"])
    derive[NORMALISEES] = (derive[NORMALISEES] - moyenne) / ecart
    return derive[FEATURES].astype(np.float32), imputé["PM2.5"]


# ---------------------------------------------------------------- découpage
def bornes_decoupage(n_heures):
    """Indices [début, fin) de chaque partie, en heures, dans l'ordre chronologique."""
    fins = np.cumsum([int(round(n_heures * p)) for p in PARTS.values()])
    fins[-1] = n_heures
    debuts = np.r_[0, fins[:-1]]
    return {nom: (int(d), int(f)) for nom, d, f in zip(PARTS, debuts, fins)}


def indices_echantillons(debut, fin):
    """Heures t utilisables : fenêtre [t-23, t] et cible t+6 dans la même partie (pas de fuite)."""
    return np.arange(debut + FENETRE - 1, fin - HORIZON)


# ---------------------------------------------------------------- graphe
def haversine(a, b):
    lat1, lon1, lat2, lon2 = np.radians([*a, *b])
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def construire_graphe(k=K_VOISINS):
    """k plus proches voisines (symétrisé) ; poids gaussien de la distance."""
    dist = np.array([[haversine(COORDS[a], COORDS[b]) for b in STATIONS] for a in STATIONS])
    adj = np.zeros_like(dist, dtype=int)
    for i in range(len(STATIONS)):
        adj[i, [j for j in np.argsort(dist[i]) if j != i][:k]] = 1
    adj = np.maximum(adj, adj.T)
    sigma = dist[np.triu_indices_from(dist, 1)].std()
    poids = np.where(adj == 1, np.exp(-((dist / sigma) ** 2)), 0.0)
    return dist, adj, poids


# ---------------------------------------------------------------- chargement pour les modèles
def charger_donnees(dossier=OUT):
    """Données prêtes pour l'entraînement : tableaux (T, N, ...) et métadonnées."""
    arrays = dict(np.load(dossier / "donnees.npz"))
    meta = json.loads((dossier / "meta.json").read_text(encoding="utf-8"))
    return arrays, meta


# ---------------------------------------------------------------- flux de rejeu (agents)
HISTORIQUE_FLUX = 72  # heures fournies avant la période : mémoire initiale des agents


def ecrire_flux(brut, heures, parts, sortie=OUT):
    """Données BRUTES (avec leurs défauts) de la validation et du test, rejouées heure par
    heure par les agents. La validation sert à régler les agents, le test à l'expérience."""
    for nom in ("validation", "test"):
        debut, fin = parts[nom]
        debut_flux = heures[debut - HISTORIQUE_FLUX]
        dans = (brut["timestamp"] >= debut_flux) & (brut["timestamp"] <= heures[fin - 1])
        flux = brut[dans].sort_values(["timestamp", "station"])
        flux[["timestamp", "station"] + MESURES + ["wd"]].to_csv(sortie / f"flux_{nom}.csv",
                                                                 index=False)


# ---------------------------------------------------------------- pipeline complet
def executer(dossier_brut=RAW, sortie=OUT):
    rapport = {}
    brut = charger_brut(dossier_brut)
    rapport["exploration"] = {
        "lignes": len(brut), "stations": brut["station"].nunique(),
        "periode": [str(brut["timestamp"].min()), str(brut["timestamp"].max())],
        "manquants_pct": (brut[MESURES + ["wd"]].isna().mean() * 100).round(2).to_dict()}

    grille = aligner(brut, rapport)
    n_heures = grille.index.get_level_values("timestamp").nunique()
    parts = bornes_decoupage(n_heures)
    heures = grille.index.get_level_values("timestamp").unique()
    debut_train, fin_train = parts["train"]
    est_train = grille.index.get_level_values("timestamp") < heures[fin_train]

    planchers = planchers_detection(grille[est_train])
    propre = nettoyer(grille, planchers, rapport)
    params = ajuster(propre[est_train])
    params["planchers"] = planchers
    X, pm25 = transformer(propre, params, rapport)

    n = len(STATIONS)
    T = n_heures
    tableau = X.to_numpy().reshape(T, n, len(FEATURES))
    pm25_mesure = propre["PM2.5"].to_numpy().reshape(T, n)  # jamais imputé : sert de cible
    pm25_impute = pm25.to_numpy().reshape(T, n)              # entrée de la persistance
    cible_pm25 = np.full((T, n), np.nan, dtype=np.float32)
    cible_pm25[:-HORIZON] = pm25_mesure[HORIZON:]
    cible = classe(cible_pm25)
    if not np.isfinite(tableau).all():
        raise ValueError("Valeurs non finies après transformation")

    decoupage = {}
    for nom, (d, f) in parts.items():
        idx = indices_echantillons(d, f)
        valide = ~np.isnan(cible[idx])
        repartition = np.bincount(cible[idx][valide].astype(int), minlength=6)
        decoupage[nom] = {"heures": [d, f], "debut": str(heures[d]), "fin": str(heures[f - 1]),
                          "echantillons": int(valide.sum()),
                          "classes": repartition.tolist()}
    rapport["decoupage"] = decoupage

    dist, adj, poids = construire_graphe()
    sortie.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        sortie / "donnees.npz", X=tableau, cible=np.nan_to_num(cible, nan=-1).astype(np.int8),
        cible_pm25=cible_pm25, pm25=pm25_impute.astype(np.float32),
        pm25_mesure=pm25_mesure.astype(np.float32),
        temps=heures.to_numpy().astype("datetime64[h]").astype(np.int64))
    meta = {"source": "UCI Beijing Multi-Site Air Quality, doi:10.24432/C5RK5G, CC BY 4.0",
            "stations": STATIONS, "features": FEATURES, "normalisees": NORMALISEES,
            "log": LOG, "seuils": SEUILS, "classes": CLASSES, "horizon": HORIZON,
            "fenetre": FENETRE, "decoupage": decoupage, "params": params,
            "graphe": {"k": K_VOISINS, "adjacence": adj.tolist(),
                       "poids": np.round(poids, 4).tolist(),
                       "distance_km": np.round(dist, 2).tolist(),
                       "coordonnees": {s: list(COORDS[s]) for s in STATIONS}}}
    (sortie / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    (sortie / "rapport_qualite.json").write_text(json.dumps(rapport, indent=1, ensure_ascii=False),
                                                 encoding="utf-8")

    ecrire_flux(brut, heures, parts, sortie)
    log.info("Terminé : %d heures, %d features, échantillons %s", T, len(FEATURES),
             {k: v["echantillons"] for k, v in decoupage.items()})
    return rapport


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    executer()
