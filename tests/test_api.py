"""Tests du service de modèles (API) utilisé par les agents."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from modeles.donnees import charger, fenetres_graphe, pp
from modeles.prediction import charger as charger_modele


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:            # charge les modèles (lifespan)
        yield c


@pytest.fixture(scope="module")
def flux():
    return pd.read_csv(pp.OUT / "flux_test.csv", parse_dates=["timestamp"])


def historique(flux, station, fin, heures=48):
    h = flux[(flux.station == station) & (flux.timestamp <= fin)
             & (flux.timestamp > fin - pd.Timedelta(hours=heures))]
    h = h.assign(timestamp=h.timestamp.astype(str))
    return h.drop(columns="station").replace({np.nan: None}).to_dict("records")


def test_sante(client):
    r = client.get("/sante").json()
    assert r["statut"] == "ok" and r["defaut"] in r["modeles"]
    assert set(r["individuels"]) <= set(r["modeles"])


def test_prevision_identique_au_hors_ligne(client, flux):
    """Une heure de test, préparée en ligne depuis le brut = la fenêtre hors ligne."""
    d = charger()
    t = int(d.heures["test"][200])
    fin = pd.Timestamp(d.meta["decoupage"]["test"]["debut"]) + pd.Timedelta(
        hours=t - d.meta["decoupage"]["test"]["heures"][0])
    i = d.meta["stations"].index("Dongsi")
    r = client.post("/prevoir_station", json={"station": "Dongsi",
                                              "historique": historique(flux, "Dongsi", fin)})
    assert r.status_code == 200 and r.json()["heure"] == str(fin)
    hors_ligne = charger_modele("federe", d.meta).probas(
        fenetres_graphe(d.X, np.array([t]))[:, :, [i]])[0, 0]
    np.testing.assert_allclose(r.json()["probas"]["federe"], hors_ligne, atol=1e-3)


def test_lot_egal_aux_appels_separes(client, flux):
    """Le lot ne mélange pas les stations, même quand l'une a des trous."""
    fin = flux.timestamp.iloc[0] + pd.Timedelta(hours=60)
    a = historique(flux, "Dongsi", fin)
    b = historique(flux, "Huairou", fin)
    for ligne in b[-5:]:
        ligne["PM2.5"] = None                       # 5 h de PM2.5 manquant à Huairou
    seuls = [client.post("/prevoir_station", json={"station": s, "historique": h}).json()
             for s, h in (("Dongsi", a), ("Huairou", b))]
    lot = client.post("/prevoir_stations", json={"requetes": [
        {"station": "Dongsi", "historique": a}, {"station": "Huairou", "historique": b}]}).json()
    for s, l in zip(seuls, lot):
        for m in s["probas"]:
            np.testing.assert_allclose(s["probas"][m], l["probas"][m], atol=1e-4)


def test_erreurs(client, flux):
    fin = flux.timestamp.iloc[0] + pd.Timedelta(hours=60)
    h = historique(flux, "Dongsi", fin)
    assert client.post("/prevoir_station",
                       json={"station": "Paris", "historique": h}).status_code == 422
    assert client.post("/prevoir_station",
                       json={"station": "Dongsi", "historique": h[-10:]}).status_code == 422
    assert client.post("/prevoir_station", json={"station": "Dongsi", "historique": h,
                                                 "modeles": ["final"]}).status_code == 422


def test_prevision_centrale(client, flux):
    fin = flux.timestamp.iloc[0] + pd.Timedelta(hours=60)
    lignes = flux[(flux.timestamp <= fin) & (flux.timestamp > fin - pd.Timedelta(hours=48))]
    lignes = lignes.assign(timestamp=lignes.timestamp.astype(str)).replace({np.nan: None})
    r = client.post("/prevoir_central", json={"historique": lignes.to_dict("records")})
    assert r.status_code == 200
    assert len(r.json()["stations"]) == 12
