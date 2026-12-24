"""Service de modèles (FastAPI) : un OUTIL appelé par les agents, sans aucune décision.

Lancement (depuis la racine du dépôt) :
    uvicorn api.main:app --port 8000
Documentation interactive : http://localhost:8000/docs

Le service est sans état : chaque requête apporte l'historique brut nécessaire. Les
décisions (fiabilité du capteur, demande d'aide, vote, choix du modèle) sont prises par
les agents JADE, pas ici.
"""
import json
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from modeles.donnees import SAUVEGARDES, pm25_courant, pp
from modeles.en_ligne import fenetre_depuis_brut
from modeles.prediction import DESCRIPTIONS, charger, modeles_disponibles, nom_defaut

# Modèles utilisables par UNE station seule (n'ont besoin que de ses propres mesures)
INDIVIDUELS = ["persistance", "gradient_boosting", "lstm", "federe"]
ETAT = {}


def _meta():
    return json.loads((pp.OUT / "meta.json").read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(app):
    ETAT["meta"] = _meta()
    ETAT["modeles"] = {n: charger(n, ETAT["meta"]) for n in modeles_disponibles()}
    yield
    ETAT.clear()


app = FastAPI(title="Service de modèles — qualité de l'air", lifespan=lifespan)


class Mesure(BaseModel):
    timestamp: str
    station: Optional[str] = None      # obligatoire seulement pour /prevoir_central
    PM2_5: Optional[float] = Field(None, alias="PM2.5")
    PM10: Optional[float] = None
    SO2: Optional[float] = None
    NO2: Optional[float] = None
    CO: Optional[float] = None
    O3: Optional[float] = None
    TEMP: Optional[float] = None
    PRES: Optional[float] = None
    DEWP: Optional[float] = None
    RAIN: Optional[float] = None
    WSPM: Optional[float] = None
    wd: Optional[str] = None

    def ligne(self):
        return self.model_dump(by_alias=True)


class RequeteStation(BaseModel):
    station: str
    historique: List[Mesure] = Field(..., description="Mesures brutes horaires (>= 24 h)")
    modeles: Optional[List[str]] = Field(None, description="Défaut : tous les individuels")


class RequeteCentrale(BaseModel):
    historique: List[Mesure] = Field(..., description="Mesures brutes de toutes les stations")
    modele: Optional[str] = None


def _probas(nom, fenetre):
    if nom not in ETAT["modeles"]:
        raise HTTPException(404, f"Modèle inconnu : {nom}")
    return ETAT["modeles"][nom].probas(fenetre)


@app.get("/sante")
def sante():
    return {"statut": "ok", "modeles": list(ETAT.get("modeles", {})), "defaut": nom_defaut(),
            "individuels": INDIVIDUELS, "horizon_h": pp.HORIZON, "classes": pp.CLASSES}


@app.get("/modeles")
def modeles():
    defaut = json.loads((SAUVEGARDES / "defaut.json").read_text(encoding="utf-8")) \
        if (SAUVEGARDES / "defaut.json").exists() else {}
    return {"defaut": defaut, "individuels": INDIVIDUELS,
            "modeles": {n: {"description": DESCRIPTIONS.get(n, n),
                            "individuel": n in INDIVIDUELS} for n in ETAT["modeles"]}}


class RequeteLot(BaseModel):
    requetes: List[RequeteStation]


def _prevoir_lot(requetes):
    """Requêtes de plusieurs stations traitées en un calcul, SANS mélanger leurs données :
    chaque station est prétraitée comme si elle était seule (independantes=True)."""
    meta = ETAT["meta"]
    stations = [r.station for r in requetes]
    inconnues = [s for s in stations if s not in meta["stations"]]
    if inconnues:
        raise HTTPException(422, f"Station inconnue : {inconnues}")
    if len(set(stations)) != len(stations):
        raise HTTPException(422, "Une station apparaît deux fois dans le lot")
    noms = requetes[0].modeles or INDIVIDUELS
    hors = [n for n in noms if n not in INDIVIDUELS]
    if hors:
        raise HTTPException(422, f"Modèles non individuels : {hors}")
    lignes = [dict(m.ligne(), station=r.station) for r in requetes for m in r.historique]
    try:
        fenetre, fin = fenetre_depuis_brut(lignes, stations, meta, independantes=True)
    except ValueError as e:
        raise HTTPException(422, str(e))
    probas = {n: _probas(n, fenetre) for n in noms}
    actuel = pm25_courant(fenetre, meta)
    reponses = []
    for i, s in enumerate(stations):
        p = {n: probas[n][i].astype(float).round(4).tolist() for n in noms}
        reponses.append({"station": s, "heure": str(fin), "horizon_h": pp.HORIZON,
                         "pm25_actuel": round(float(actuel[i]), 1), "probas": p,
                         "classes": {n: int(np.argmax(v)) for n, v in p.items()}})
    return reponses


@app.post("/prevoir_station")
def prevoir_station(req: RequeteStation):
    """Prévision d'UNE station à partir de SES mesures seulement (modèles individuels)."""
    return _prevoir_lot([req])[0]


@app.post("/prevoir_stations")
def prevoir_stations(lot: RequeteLot):
    """Plusieurs stations en un appel (utilisé par l'agent ServiceModeles pour aller vite).
    Résultat identique à un appel /prevoir_station par station."""
    return _prevoir_lot(lot.requetes)


@app.post("/prevoir_central")
def prevoir_central(req: RequeteCentrale):
    """Prévision de toutes les stations par un modèle central (GNN, ensemble final...)."""
    meta = ETAT["meta"]
    nom = req.modele or nom_defaut()
    if any(m.station is None for m in req.historique):
        raise HTTPException(422, "Chaque mesure doit indiquer sa station")
    try:
        fenetre, fin = fenetre_depuis_brut([m.ligne() for m in req.historique],
                                           meta["stations"], meta,
                                           longueur=ETAT["modeles"][nom].fenetre
                                           if nom in ETAT["modeles"] else pp.FENETRE)
    except ValueError as e:
        raise HTTPException(422, str(e))
    p = _probas(nom, fenetre)
    return {"modele": nom, "heure": str(fin), "horizon_h": pp.HORIZON,
            "stations": {s: {"probas": p[i].astype(float).round(4).tolist(),
                             "classe": int(np.argmax(p[i]))}
                         for i, s in enumerate(meta["stations"])}}
