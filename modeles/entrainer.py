"""Entraîne tous les modèles et choisit leurs hyperparamètres sur la VALIDATION.

Le test n'est jamais lu ici (voir modeles/evaluer.py).

    python -m modeles.entrainer                      # tout
    python -m modeles.entrainer --modeles lstm gnn   # seulement certains
    python -m modeles.entrainer --rapide             # vérification express (2 époques)

Sorties : modeles/sauvegardes/<nom>.pt|.joblib et resultats/entrainement.json
(grille testée, F1 de validation, courbes d'apprentissage).
"""
import argparse
import json
import time

import numpy as np

from .donnees import RESULTATS, charger, fenetres_station
from .entrainement import entrainer_reseau, evaluer_partie
from .federe import entrainer_federe
from .prediction import Predicteur, construire_reseau, sauvegarder
from .references import gradient_boosting, variables_tabulaires
from .reseaux import nb_parametres

# Petite grille : taille de l'état caché x nombre de couches LSTM (dropout 0,2, lr 1e-3)
GRILLE_RESEAUX = [{"cache": 64, "couches": 1}, {"cache": 64, "couches": 2},
                  {"cache": 128, "couches": 1}, {"cache": 128, "couches": 2}]
GRILLE_GB = [{"learning_rate": 0.1, "max_leaf_nodes": 31},
             {"learning_rate": 0.05, "max_leaf_nodes": 63},
             {"learning_rate": 0.1, "max_leaf_nodes": 127}]
FICHIER = RESULTATS / "entrainement.json"


def lire_resultats():
    return json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}


def ecrire_resultats(res):
    RESULTATS.mkdir(parents=True, exist_ok=True)
    FICHIER.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def tableau_station(d, partie):
    t, n = d.echantillons(partie)
    return variables_tabulaires(fenetres_station(d.X, t, n), d.meta["features"]), d.cible[t, n]


def entrainer_gb(d, rapide):
    xtr, ytr = tableau_station(d, "train")
    xva, yva = tableau_station(d, "validation")
    essais, meilleur = [], None
    for config in (GRILLE_GB[:1] if rapide else GRILLE_GB):
        debut = time.time()
        gb = gradient_boosting(**config)
        if rapide:
            gb.set_params(max_iter=20)
        gb.fit(xtr, ytr, X_val=xva, y_val=yva)
        m, _ = evaluer_partie(Predicteur("gradient_boosting", d.meta, gb), d, "validation")
        essais.append({"config": config, "f1_val": m["f1_macro"], "iterations": int(gb.n_iter_),
                       "duree_s": round(time.time() - debut, 1)})
        print(f"  {config} -> val F1 {m['f1_macro']:.4f} ({gb.n_iter_} arbres)")
        if meilleur is None or m["f1_macro"] > meilleur[1]:
            meilleur = (gb, m["f1_macro"], config)
    gb, f1, config = meilleur
    sauvegarder("gradient_boosting", "gradient_boosting", gb, config,
                {"f1_val": f1, "n_variables": xtr.shape[1]})
    return {"config": config, "f1_val": f1, "grille": essais}


def entrainer_reseaux(type_, d, rapide):
    essais, meilleur = [], None
    epoques = 2 if rapide else 30
    for config in (GRILLE_RESEAUX[:1] if rapide else GRILLE_RESEAUX):
        cfg = {**config, "dropout": 0.2}
        print(f"  {type_} {cfg}")
        modele = construire_reseau(type_, cfg, d.meta)
        modele, hist, f1 = entrainer_reseau(type_, modele, d, epoques=epoques)
        essais.append({"config": cfg, "f1_val": f1, "epoques": len(hist),
                       "parametres": nb_parametres(modele), "historique": hist})
        if meilleur is None or f1 > meilleur[1]:
            meilleur = (modele, f1, cfg, hist)
    modele, f1, cfg, hist = meilleur
    sauvegarder(type_, type_, modele, cfg, {"f1_val": f1, "parametres": nb_parametres(modele)})
    return {"config": cfg, "f1_val": f1, "parametres": nb_parametres(modele),
            "historique": hist, "grille": [{k: v for k, v in e.items() if k != "historique"}
                                           for e in essais]}


def entrainer_fed(d, rapide, res):
    # même architecture que le meilleur LSTM centralisé : comparaison équitable
    cfg = res.get("lstm", {}).get("config", {"cache": 64, "couches": 1, "dropout": 0.2})
    print(f"  federe {cfg}")
    modele = construire_reseau("federe", cfg, d.meta)
    modele, hist, f1 = entrainer_federe(modele, d, tours=2 if rapide else 40)
    p = nb_parametres(modele)
    sauvegarder("federe", "federe", modele, cfg, {"f1_val": f1, "parametres": p})
    # coût de communication : chaque tour, chaque client reçoit et renvoie tous les poids
    octets = len(hist) * d.n_stations * 2 * p * 4
    return {"config": cfg, "f1_val": f1, "parametres": p, "tours": len(hist),
            "communication_mo": round(octets / 1e6, 1), "historique": hist}


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--modeles", nargs="+",
                   default=["gradient_boosting", "lstm", "gnn", "federe"])
    a.add_argument("--rapide", action="store_true")
    args = a.parse_args()

    d = charger()
    res = lire_resultats()
    m, _ = evaluer_partie(Predicteur("persistance", d.meta), d, "validation")
    res["persistance"] = {"config": {}, "f1_val": m["f1_macro"]}
    print(f"persistance : val F1 {m['f1_macro']:.4f}")
    for nom in args.modeles:
        print(f"== {nom}")
        np.random.seed(0)
        if nom == "gradient_boosting":
            res[nom] = entrainer_gb(d, args.rapide)
        elif nom in ("lstm", "gnn"):
            res[nom] = entrainer_reseaux(nom, d, args.rapide)
        elif nom == "federe":
            res[nom] = entrainer_fed(d, args.rapide, res)
        else:
            raise SystemExit(f"Modèle inconnu : {nom}")
        res[nom]["rapide"] = args.rapide
        ecrire_resultats(res)       # après chaque modèle : rien n'est perdu en cas d'arrêt
        print(f"   -> meilleure val F1 {res[nom]['f1_val']:.4f}")


if __name__ == "__main__":
    main()
