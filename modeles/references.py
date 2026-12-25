"""Modèles de référence.

- Persistance : « la classe dans 6 h sera la classe actuelle ». C'est le minimum à battre :
  un modèle qui ne fait pas mieux n'apporte rien.
- Gradient boosting (HistGradientBoostingClassifier, scikit-learn) : modèle classique sur
  des variables construites à la main à partir de la même fenêtre de 24 h. Il dit si
  l'apprentissage profond vaut vraiment son coût.

Les deux sont individuels : une station n'utilise que ses propres mesures.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .donnees import N_CLASSES, pp


def persistance(pm25_actuel):
    """Probabilités (..., 6) : 1 pour la classe actuelle, 0 ailleurs."""
    classe = pp.classe(np.asarray(pm25_actuel, dtype=np.float64)).astype(int)
    return np.eye(N_CLASSES, dtype=np.float32)[classe]


# ---------------------------------------------------------------- variables tabulaires
def variables_tabulaires(fenetre, features):
    """(B, 24, F) -> (B, K) : résumé de la fenêtre pour un modèle classique.

    Uniquement des valeurs de la fenêtre [t-23, t] : aucune information future.
    """
    f = {nom: i for i, nom in enumerate(features)}
    der = fenetre[:, -1, :]                       # toutes les variables à l'heure t
    pm = fenetre[:, :, f["PM2.5"]]
    colonnes = [der]
    colonnes.append(pm[:, [-2, -3, -4, -7, -13, -24]])          # retards 1, 2, 3, 6, 12, 23 h
    colonnes.append(np.stack([pm.mean(1), pm.max(1), pm.min(1), pm.std(1),
                              pm[:, -6:].mean(1),
                              pm[:, -1] - pm[:, -4], pm[:, -1] - pm[:, -7]], axis=1))
    for nom in ["PM10", "CO", "NO2"]:
        v = fenetre[:, :, f[nom]]
        colonnes.append(np.stack([v.mean(1), v[:, -1] - v[:, -7]], axis=1))
    colonnes.append(np.stack([
        fenetre[:, -6:, f["WSPM"]].mean(1),
        fenetre[:, -1, f["DEWP"]] - fenetre[:, -7, f["DEWP"]],
        fenetre[:, -1, f["PRES"]] - fenetre[:, -7, f["PRES"]],   # tendance de pression
        fenetre[:, -6:, f["RAIN"]].sum(1)], axis=1))
    return np.concatenate(colonnes, axis=1).astype(np.float32)


def gradient_boosting(learning_rate=0.1, max_leaf_nodes=31, graine=0):
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=500,
        class_weight="balanced", early_stopping=True,  # arrêt sur notre validation (X_val)
        n_iter_no_change=20, random_state=graine)
