"""Tests des modèles (Phase 2) : pas de fuite, formes, FedAvg, rôle du graphe."""
import json

import numpy as np
import pytest
import torch

from modeles.donnees import (RESULTATS, SAUVEGARDES, aretes, charger, fenetres_graphe,
                             fenetres_station, pm25_courant, pp)
from modeles.federe import fedavg
from modeles.prediction import Predicteur, construire_reseau
from modeles.references import persistance, variables_tabulaires
from modeles.reseaux import GNNTemporel, LSTMStation


@pytest.fixture(scope="module")
def d():
    return charger()


def test_echantillons_dans_leur_partie(d):
    for partie in ("train", "validation", "test"):
        debut, fin = d.meta["decoupage"][partie]["heures"]
        t, n = d.echantillons(partie)
        assert t.min() - (pp.FENETRE - 1) >= debut      # la fenêtre ne déborde pas avant
        assert t.max() + pp.HORIZON < fin               # la cible reste dans la partie
        assert (d.cible[t, n] >= 0).all()               # cibles inconnues exclues


def test_fenetre_finit_a_t_sans_futur(d):
    t, n = np.array([500, 900]), np.array([0, 5])
    w = fenetres_station(d.X, t, n)
    assert w.shape == (2, pp.FENETRE, d.n_features)
    np.testing.assert_array_equal(w[:, -1], d.X[t, n])
    np.testing.assert_array_equal(w[:, 0], d.X[t - 23, n])
    X2 = d.X.copy()
    X2[501:] = 99                                       # modifier le futur de t = 500
    np.testing.assert_array_equal(fenetres_station(X2, t[:1], n[:1]), w[:1])
    tab = variables_tabulaires(w[:1], d.meta["features"])
    np.testing.assert_array_equal(
        variables_tabulaires(fenetres_station(X2, t[:1], n[:1]), d.meta["features"]), tab)


def test_persistance_utilise_le_pm25_actuel(d):
    t = np.array([1000, 2000, 3000])
    pm = pm25_courant(fenetres_graphe(d.X, t), d.meta)
    p = pp.classe(pm.astype(float)).astype(int)
    np.testing.assert_allclose(pm, np.load(pp.OUT / "donnees.npz")["pm25"][t], rtol=1e-3)
    np.testing.assert_array_equal(persistance(pm).argmax(-1), p)


def test_fedavg_moyenne_ponderee():
    a = {"w": torch.tensor([0.0, 0.0])}
    b = {"w": torch.tensor([4.0, 8.0])}
    np.testing.assert_allclose(fedavg([a, b], [3, 1])["w"].numpy(), [1.0, 2.0])


def test_formes_et_probabilites(d):
    for type_ in ("lstm", "gnn"):
        m = construire_reseau(type_, {"cache": 16, "couches": 1}, d.meta)
        p = Predicteur(type_, d.meta, m, type_).probas(fenetres_graphe(d.X, np.array([800]))[0])
        assert p.shape == (d.n_stations, 6)
        np.testing.assert_allclose(p.sum(-1), 1, rtol=1e-5)


def test_seul_le_gnn_utilise_les_voisins(d):
    """Modifier une station change la prédiction de ses voisines avec le GNN, pas avec le LSTM."""
    torch.manual_seed(0)
    ei, ew = aretes(d.meta)
    adj = np.asarray(d.meta["graphe"]["adjacence"])
    j = 0
    voisine = int(np.flatnonzero(adj[j])[0])
    x = torch.from_numpy(fenetres_graphe(d.X, np.array([800])))
    x2 = x.clone()
    x2[:, :, j] += 3.0
    gnn = GNNTemporel(d.n_features, ei, ew, d.n_stations, cache=16).eval()
    lstm = LSTMStation(d.n_features, cache=16).eval()
    with torch.no_grad():
        assert not torch.allclose(gnn(x)[0, voisine], gnn(x2)[0, voisine])
        par_station = lambda t: lstm(t[0].permute(1, 0, 2))      # (N, 24, F) -> (N, 6)
        assert torch.allclose(par_station(x)[voisine], par_station(x2)[voisine])


def test_modele_par_defaut_choisi_sur_la_validation():
    f, g = SAUVEGARDES / "defaut.json", RESULTATS / "metriques.json"
    if not (f.exists() and g.exists()):
        pytest.skip("lancer d'abord python -m modeles.evaluer")
    defaut = json.loads(f.read_text(encoding="utf-8"))["defaut"]
    res = json.loads(g.read_text(encoding="utf-8"))
    if "final" in res:          # recette choisie sur la validation, puis réentraînée
        assert defaut == "final"
    else:
        assert defaut == max(res, key=lambda k: res[k]["validation"]["f1_macro"])
    # aucun modèle entraîné sur la validation n'est noté sur la validation
    assert res.get("final", {"validation": None})["validation"] is None
