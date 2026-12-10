"""Metriques d'evaluation (MAE, RMSE, R2) calculees uniquement sur les points valides."""
import numpy as np


def _select(y_true, y_pred, mask):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if mask is None:
        return y_true.ravel(), y_pred.ravel()
    mask = np.asarray(mask, bool)
    return y_true[mask], y_pred[mask]


def mae(y_true, y_pred, mask=None):
    t, p = _select(y_true, y_pred, mask)
    return float(np.mean(np.abs(t - p)))


def rmse(y_true, y_pred, mask=None):
    t, p = _select(y_true, y_pred, mask)
    return float(np.sqrt(np.mean((t - p) ** 2)))


def r2(y_true, y_pred, mask=None):
    t, p = _select(y_true, y_pred, mask)
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - t.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)


def all_metrics(y_true, y_pred, mask=None):
    return {"MAE": mae(y_true, y_pred, mask),
            "RMSE": rmse(y_true, y_pred, mask),
            "R2": r2(y_true, y_pred, mask)}
