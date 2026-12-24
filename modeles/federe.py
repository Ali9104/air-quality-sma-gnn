"""Apprentissage fédéré FedAvg (McMahan et al., 2017), écrit à la main.

Chaque station est un client qui garde ses données. À chaque tour :
  1. le serveur envoie le modèle global (un LSTMStation) à toutes les stations ;
  2. chaque station l'entraîne une époque sur SES données seulement ;
  3. le serveur fait la moyenne des poids, pondérée par le nombre d'échantillons de chaque
     station : w = somme_k (n_k / n) * w_k.
Seuls les poids circulent, jamais les mesures.

Simplifications de la simulation (à dire à l'oral) :
- la normalisation et l'imputation spatiale de la Phase 1 utilisent des statistiques
  communes à toutes les stations ; dans un vrai déploiement fédéré, il faudrait les
  calculer localement ou par agrégation sécurisée ;
- la validation est calculée de façon centralisée ; en vrai, chaque client enverrait sa
  matrice de confusion et le serveur les additionnerait (le résultat serait identique).
"""
import copy
import time

import numpy as np
import torch

from .donnees import poids_classes
from .entrainement import epoque_station, evaluer_partie
from .prediction import Predicteur


def fedavg(etats, tailles):
    """Moyenne des state_dict pondérée par la taille des jeux locaux."""
    total = float(sum(tailles))
    moyenne = {}
    for cle in etats[0]:
        moyenne[cle] = sum(e[cle].float() * (k / total) for e, k in zip(etats, tailles))
        moyenne[cle] = moyenne[cle].to(etats[0][cle].dtype)
    return moyenne


def entrainer_federe(modele_global, donnees, tours=40, epoques_locales=1, patience=6,
                     lr=1e-3, graine=0, journal=print):
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    clients = []
    for s in range(donnees.n_stations):
        t, n = donnees.echantillons("train", station=s)
        y = donnees.cible[t, n]
        clients.append((t, n, y, poids_classes(y.astype(int))))  # poids calculés localement
    tailles = [len(c[0]) for c in clients]

    historique = []
    meilleur, meilleure_f1, sans_progres = None, -1.0, 0
    for tour in range(1, tours + 1):
        debut = time.time()
        etats, pertes = [], []
        for t, n, y, poids in clients:
            local = copy.deepcopy(modele_global)
            opt = torch.optim.AdamW(local.parameters(), lr=lr, weight_decay=1e-4)
            for _ in range(epoques_locales):
                p = epoque_station(local, opt, donnees.X, t, n, y, poids, rng=rng)
            etats.append(local.state_dict())
            pertes.append(p)
        modele_global.load_state_dict(fedavg(etats, tailles))

        m, _ = evaluer_partie(Predicteur("federe", donnees.meta, modele_global, "federe"),
                              donnees, "validation")
        perte = float(np.average(pertes, weights=tailles))
        historique.append({"epoque": tour, "perte_train": perte, "f1_val": m["f1_macro"],
                           "accuracy_val": m["accuracy"],
                           "duree_s": round(time.time() - debut, 1)})
        journal(f"  tour {tour:2d}  perte locale {perte:.4f}  val F1 {m['f1_macro']:.4f}  "
                f"({historique[-1]['duree_s']} s)")
        if m["f1_macro"] > meilleure_f1:
            meilleur, meilleure_f1, sans_progres = copy.deepcopy(modele_global.state_dict()), \
                m["f1_macro"], 0
        else:
            sans_progres += 1
            if sans_progres >= patience:
                break
    modele_global.load_state_dict(meilleur)
    modele_global.eval()
    return modele_global, historique, meilleure_f1
