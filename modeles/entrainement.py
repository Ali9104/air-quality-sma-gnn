"""Boucles d'entraînement communes aux réseaux (LSTM, GNN) et évaluation sur une partie.

Règles anti-fuite :
- seules les parties « train » (apprentissage) et « validation » (arrêt précoce, choix des
  hyperparamètres) sont utilisées ici ; le test n'est lu que par modeles/evaluer.py ;
- l'arrêt précoce garde les poids de la meilleure époque en F1 macro de validation.
"""
import copy
import time

import numpy as np
import torch
from torch import nn

from .donnees import fenetres_graphe, fenetres_station, poids_classes, vers_echelle_modele
from .metriques import calculer
from .prediction import Predicteur


def probas_partie(predicteur, donnees, partie, lot_heures=512):
    """Probabilités (T_partie, N, 6) pour toutes les heures utilisables d'une partie."""
    heures = donnees.heures[partie]
    morceaux = [predicteur.probas(fenetres_graphe(donnees.X, heures[i:i + lot_heures],
                                                  predicteur.fenetre))
                for i in range(0, len(heures), lot_heures)]
    return heures, np.concatenate(morceaux)


def concentrations_partie(predicteur, donnees, partie, lot_heures=512):
    """PM2.5 prévu (T_partie, N) en µg/m³, ou None si le modèle ne prédit que des classes."""
    if not predicteur.donne_concentration:
        return None
    heures = donnees.heures[partie]
    return np.concatenate([
        predicteur.concentrations(fenetres_graphe(donnees.X, heures[i:i + lot_heures],
                                                  predicteur.fenetre))
        for i in range(0, len(heures), lot_heures)])


def evaluer_partie(predicteur, donnees, partie):
    heures, p = probas_partie(predicteur, donnees, partie)
    y = donnees.cible[heures]
    garde = y >= 0
    return calculer(y[garde], p[garde]), (heures, p)


def perte_validation(predicteur, donnees, poids):
    """Entropie croisée pondérée sur la validation (pour les courbes d'apprentissage)."""
    heures, p = probas_partie(predicteur, donnees, "validation")
    y = donnees.cible[heures]
    garde = y >= 0
    y, p = y[garde].astype(int), np.clip(p[garde], 1e-7, 1)
    w = poids.numpy()[y]
    return float(-(w * np.log(p[np.arange(len(y)), y])).sum() / w.sum())


# ---------------------------------------------------------------- une époque
def epoque_station(modele, opt, X, t, n, y, poids, lot=512, rng=None):
    """Une passe sur des échantillons (t, n) : modèle individuel (LSTM)."""
    modele.train()
    critere = nn.CrossEntropyLoss(weight=poids)
    ordre = (rng or np.random.default_rng()).permutation(len(t))
    total = 0.0
    for i in range(0, len(ordre), lot):
        j = ordre[i:i + lot]
        x = torch.from_numpy(fenetres_station(X, t[j], n[j]))
        perte = critere(modele(x), torch.from_numpy(y[j].astype(np.int64)))
        opt.zero_grad()
        perte.backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
        total += perte.item() * len(j)
    return total / len(ordre)


def epoque_graphe(modele, opt, X, cible, heures, poids, lot=32, rng=None,
                  cible_reg=None, lam=0.0):
    """Une passe sur des heures : toutes les stations à la fois (GNN).

    Si lam > 0 : perte = entropie croisée + lam * Huber(PM2.5 prévu, PM2.5 mesuré à t+6),
    le PM2.5 étant en échelle log + z-score (cible_reg, NaN si inconnu).
    """
    modele.train()
    critere = nn.CrossEntropyLoss(weight=poids, ignore_index=-1)
    huber = nn.HuberLoss()
    ordre = (rng or np.random.default_rng()).permutation(heures)
    total, compte = 0.0, 0
    for i in range(0, len(ordre), lot):
        t = ordre[i:i + lot]
        logits, reg = modele.forward_complet(
            torch.from_numpy(fenetres_graphe(X, t, modele.fenetre)))
        y = torch.from_numpy(cible[t].astype(np.int64))
        perte = critere(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        if lam > 0:
            r = torch.from_numpy(cible_reg[t])
            connu = ~torch.isnan(r)
            perte = perte + lam * huber(reg[connu], r[connu])
        opt.zero_grad()
        perte.backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
        k = int((y >= 0).sum())
        total += perte.item() * k
        compte += k
    return total / compte


# ---------------------------------------------------------------- entraînement complet
def entrainer_reseau(type_, modele, donnees, epoques=30, patience=5, lr=1e-3, graine=0,
                     journal=print, lam=0.0, partie="train", validation=True):
    """Entraîne un LSTM ou un GNN ; renvoie (meilleur modèle, historique, meilleure F1 val).

    validation=False : réentraînement final sur `partie` pendant exactement `epoques`
    époques (nombre fixé auparavant sur la validation), sans arrêt précoce.
    """
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    opt = torch.optim.AdamW(modele.parameters(), lr=lr, weight_decay=1e-4)
    t, n = donnees.echantillons(partie)
    poids = poids_classes(donnees.cible[t, n].astype(int))
    heures_train = donnees.heures_completes(partie)
    cible_reg = (vers_echelle_modele(donnees.cible_pm25, donnees.meta).astype(np.float32)
                 if lam > 0 else None)

    historique = []
    meilleur, meilleure_f1, sans_progres = None, -1.0, 0
    for e in range(1, epoques + 1):
        debut = time.time()
        if type_ == "gnn":
            perte = epoque_graphe(modele, opt, donnees.X, donnees.cible, heures_train, poids,
                                  rng=rng, cible_reg=cible_reg, lam=lam)
        else:
            perte = epoque_station(modele, opt, donnees.X, t, n, donnees.cible[t, n], poids,
                                   rng=rng)
        if not validation:
            historique.append({"epoque": e, "perte_train": perte,
                               "duree_s": round(time.time() - debut, 1)})
            journal(f"  époque {e:2d}/{epoques}  perte {perte:.4f}  ({historique[-1]['duree_s']} s)")
            continue
        pred = Predicteur(type_, donnees.meta, modele, type_)
        m, _ = evaluer_partie(pred, donnees, "validation")
        historique.append({"epoque": e, "perte_train": perte,
                           "perte_val": perte_validation(pred, donnees, poids),
                           "f1_val": m["f1_macro"], "accuracy_val": m["accuracy"],
                           "duree_s": round(time.time() - debut, 1)})
        journal(f"  époque {e:2d}  perte {perte:.4f}  val F1 {m['f1_macro']:.4f}  "
                f"({historique[-1]['duree_s']} s)")
        if m["f1_macro"] > meilleure_f1:
            meilleur, meilleure_f1, sans_progres = copy.deepcopy(modele.state_dict()), m["f1_macro"], 0
        else:
            sans_progres += 1
            if sans_progres >= patience:
                break
    if meilleur is not None:
        modele.load_state_dict(meilleur)
    modele.eval()
    return modele, historique, meilleure_f1
