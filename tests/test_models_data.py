"""Tests des donnees (pas de fuite), des modeles et de l'inference."""
import numpy as np
import pytest
import torch

from gnn.config import JADE_STATIONS, MODELS
from gnn.data import load_all, load_edge_index, target_scaling
from gnn.inference import Predictor
from gnn.metrics import all_metrics
from gnn.models import build_model, count_parameters


@pytest.fixture(scope="module")
def data():
    return load_all("3st")


def test_station_order_matches_jade(data):
    stations, _ = data
    assert stations == JADE_STATIONS


def test_graph_is_the_jade_chain():
    edges = set(map(tuple, load_edge_index(JADE_STATIONS).t().tolist()))
    # Aotizhongxin(0) <-> Changping(1) <-> Dingling(2), pas d'arete 0-2
    assert edges == {(0, 1), (1, 0), (1, 2), (2, 1)}


def test_splits_are_chronological(data):
    _, s = data
    assert s["train"].times[-1] < s["validation"].times[0]
    assert s["validation"].times[-1] < s["test"].times[0]


def test_target_is_next_hour_measurement(data):
    """Pas de fuite : y(t) est exactement le PM2.5 mesure a t+1 (X[t+1, :, 0] denormalise)."""
    _, s = data
    mean, std = target_scaling()
    for split in s.values():
        consecutive = (split.times[1:] - split.times[:-1]) == np.timedelta64(1, "h")
        ok = consecutive[:, None] & split.mask[:-1].numpy() & split.mask[1:].numpy()
        nxt = split.X[1:, :, 0].numpy() * std + mean
        assert ok.sum() > 1000
        assert np.allclose(nxt[ok], split.y[:-1].numpy()[ok], atol=0.01)


@pytest.mark.parametrize("kind", ["mlp", "gcn", "gcn_skip"])
def test_model_shapes_and_parameters(kind):
    ei = load_edge_index(JADE_STATIONS)
    model = build_model(kind, ei, 3)
    assert model(torch.randn(5, 3, 4)).shape == (5, 3)
    assert count_parameters(model) in (4545, 4545 + 4)


def test_gcn_uses_neighbours_mlp_does_not():
    """Changer le voisin direct modifie la sortie du GCN mais jamais celle du MLP."""
    ei = load_edge_index(JADE_STATIONS)
    x = torch.randn(1, 3, 4)
    x2 = x.clone()
    x2[0, 1] += 3.0  # Changping, voisin d'Aotizhongxin
    for kind, depends in (("mlp", False), ("gcn", True), ("gcn_skip", True)):
        model = build_model(kind, ei, 3).eval()
        changed = not torch.allclose(model(x)[0, 0], model(x2)[0, 0])
        assert changed is depends, kind


def test_metrics_known_values():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.0, 2.0, 3.0, 6.0])
    m = all_metrics(y, p)
    assert m["MAE"] == pytest.approx(0.5)
    assert m["RMSE"] == pytest.approx(1.0)
    assert m["R2"] == pytest.approx(1 - 4 / 5)
    # le masque exclut le point faux
    assert all_metrics(y, p, np.array([1, 1, 1, 0], bool))["MAE"] == 0.0


@pytest.mark.skipif(not (MODELS / "gcn_skip_3st.pt").exists(), reason="modeles non entraines")
def test_predictor_matches_training_pipeline(data):
    """L'inference sur valeurs brutes doit redonner les predictions de l'entrainement."""
    from gnn.train import predict
    from gnn.inference import load_model
    _, s = data
    mean, std = target_scaling()
    predictor = Predictor("3st")
    model, _ = load_model(MODELS / "gcn_skip_3st.pt")
    t = 100
    raw = (s["test"].X[t].numpy() * np.array(predictor.meta["gcn_skip"]["feature_std"])
           + np.array(predictor.meta["gcn_skip"]["feature_mean"]))
    expected = np.clip(predict(model, s["test"])[t], 0, None)
    assert np.allclose(predictor.predict("gcn_skip", raw), expected, atol=1e-2)
