"""Métriques de classification (6 classes HJ 633-2012).

Métrique principale : F1 macro (moyenne des F1 des 6 classes). Elle donne le même poids
aux classes rares (pollution sévère) qu'aux classes fréquentes, contrairement à l'accuracy.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .donnees import N_CLASSES

ETIQUETTES = list(range(N_CLASSES))


def calculer(y, probas):
    """y : (n,) classes vraies ; probas : (n, 6). Renvoie un dict sérialisable en JSON."""
    y = np.asarray(y)
    probas = np.asarray(probas, dtype=np.float64)
    pred = probas.argmax(1)
    return {
        "f1_macro": float(f1_score(y, pred, average="macro", labels=ETIQUETTES, zero_division=0)),
        "f1_par_classe": f1_score(y, pred, average=None, labels=ETIQUETTES,
                                  zero_division=0).round(4).tolist(),
        "precision_macro": float(precision_score(y, pred, average="macro", labels=ETIQUETTES,
                                                 zero_division=0)),
        "rappel_macro": float(recall_score(y, pred, average="macro", labels=ETIQUETTES,
                                           zero_division=0)),
        "rappel_par_classe": recall_score(y, pred, average=None, labels=ETIQUETTES,
                                          zero_division=0).round(4).tolist(),
        "precision_par_classe": precision_score(y, pred, average=None, labels=ETIQUETTES,
                                                zero_division=0).round(4).tolist(),
        # AUC un-contre-tous, moyenne macro. Pour la persistance (probabilités 0/1)
        # elle se réduit à (rappel + spécificité) / 2 : à lire avec prudence.
        "auc_macro": float(roc_auc_score(y, probas, multi_class="ovr", average="macro",
                                         labels=ETIQUETTES)),
        "accuracy": float(accuracy_score(y, pred)),
        # erreur d'au plus une classe : utile car les classes sont ordonnées
        "accuracy_a_une_classe": float(np.mean(np.abs(pred - y) <= 1)),
        "matrice_confusion": confusion_matrix(y, pred, labels=ETIQUETTES).tolist(),
        "n": int(len(y)),
    }
