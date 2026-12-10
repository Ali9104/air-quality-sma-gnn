"""API FastAPI de prediction du PM2.5 a l'heure suivante.

Lancement (depuis la racine du depot) :
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Variables d'environnement :
    AIRQ_CONFIG   jeu de modeles charge : "3st" (defaut, stations JADE) ou "12st"
    AIRQ_MODEL    modele utilise par defaut : "gcn_skip" (defaut), "gcn" ou "mlp"

Le contrat JSON est decrit dans api/README.md.
"""
import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from gnn.inference import Predictor

CONFIG = os.environ.get("AIRQ_CONFIG", "3st")
DEFAULT_MODEL = os.environ.get("AIRQ_MODEL", "gcn_skip")


class StationInput(BaseModel):
    """Mesures de l'heure courante pour une station (unites physiques, non normalisees)."""
    name: str = Field(description="Nom de la station, ex. Aotizhongxin")
    pm25: float = Field(ge=0, le=1000, allow_inf_nan=False, description="PM2.5 (ug/m3)")
    pm10: float = Field(ge=0, le=1000, allow_inf_nan=False, description="PM10 (ug/m3)")
    temperature: float = Field(ge=-60, le=60, allow_inf_nan=False, description="Temperature (degC)")
    humidity: float = Field(ge=0, le=100, allow_inf_nan=False, description="Humidite relative (%)")


class PredictRequest(BaseModel):
    cycle: Optional[int] = Field(default=None, description="Numero de cycle JADE, renvoye tel quel")
    model: Optional[str] = Field(default=None, description="mlp, gcn ou gcn_skip (defaut : serveur)")
    stations: List[StationInput]

    @field_validator("stations")
    @classmethod
    def no_duplicates(cls, stations):
        names = [s.name for s in stations]
        if len(set(names)) != len(names):
            raise ValueError("Noms de stations dupliques")
        return stations


class StationPrediction(BaseModel):
    station: str
    pm25_next_hour: float = Field(description="PM2.5 prevu a t+1 (ug/m3)")


class PredictResponse(BaseModel):
    cycle: Optional[int]
    model: str
    horizon_hours: int = 1
    unit: str = "ug/m3"
    predictions: List[StationPrediction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    config: str
    default_model: Optional[str]
    available_models: List[str]
    stations: List[str]
    features: List[str]


state = {"predictor": None, "error": None}


@asynccontextmanager
async def lifespan(app):
    try:
        state["predictor"] = Predictor(CONFIG)
    except Exception as exc:  # l'API demarre quand meme : /health indique le probleme
        state["error"] = str(exc)
    yield


app = FastAPI(title="Air Quality SMA + GNN - API de prediction", version="1.0.0",
              lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """422 sans renvoyer la valeur recue : un NaN/Infinity n'est pas serialisable en JSON."""
    errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


def default_kind(predictor):
    return DEFAULT_MODEL if DEFAULT_MODEL in predictor.models else predictor.kinds[0]


@app.get("/health", response_model=HealthResponse)
def health():
    predictor = state["predictor"]
    if predictor is None:
        return HealthResponse(status="degraded", model_loaded=False, config=CONFIG,
                              default_model=None, available_models=[], stations=[], features=[])
    return HealthResponse(status="ok", model_loaded=True, config=predictor.config,
                          default_model=default_kind(predictor),
                          available_models=predictor.kinds, stations=predictor.stations,
                          features=["pm25", "pm10", "temperature", "humidity"])


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    predictor = state["predictor"]
    if predictor is None:
        raise HTTPException(503, detail=f"Modele non charge : {state['error']}")

    kind = request.model or default_kind(predictor)
    if kind not in predictor.models:
        raise HTTPException(422, detail=f"Modele inconnu {kind!r}. Disponibles : {predictor.kinds}")

    received = {s.name: s for s in request.stations}
    missing = [n for n in predictor.stations if n not in received]
    unknown = [n for n in received if n not in predictor.stations]
    if missing or unknown:
        raise HTTPException(422, detail={
            "message": "Les stations doivent etre exactement : " + ", ".join(predictor.stations),
            "missing": missing, "unknown": unknown})

    # Ordre canonique impose par le modele, quel que soit l'ordre recu.
    values = [[received[n].pm25, received[n].pm10, received[n].temperature, received[n].humidity]
              for n in predictor.stations]
    result = predictor.predict(kind, values)
    return PredictResponse(
        cycle=request.cycle, model=kind,
        predictions=[StationPrediction(station=n, pm25_next_hour=round(float(v), 2))
                     for n, v in zip(predictor.stations, result)])
