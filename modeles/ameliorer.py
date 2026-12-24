"""Améliorations du GNN, choisies sur la VALIDATION, puis modèle final.

    python -m modeles.ameliorer

Règles fixées AVANT de voir de nouveaux résultats de test :
1. Chaque amélioration est ajoutée seule au meilleur GNN de la Phase 2 et entraînée avec
   2 graines aléatoires. Elle est retenue si sa F1 macro de validation MOYENNE dépasse
   celle du GNN de base (mêmes 2 graines). Deux graines évitent de prendre le hasard
   d'un entraînement pour un progrès.
2. Si plusieurs sont retenues, on teste leur combinaison ; on garde la meilleure moyenne.
3. Ensemble : p = a * GNN amélioré + (1 - a) * gradient boosting, a choisi sur la
   validation parmi {0 ; 0,25 ; 0,5 ; 0,75 ; 1}.
4. Modèle final : les deux composants sont réentraînés sur train + validation avec les
   réglages choisis (nombre d'époques / d'arbres fixé par l'arrêt précoce de l'étape 1).
   Il n'a plus de validation propre : son seul score honnête est celui du test.

Tous les modèles sont comparés sur les mêmes échantillons (48 h d'historique exigées).
"""
import json

import numpy as np
from sklearn.metrics import f1_score

from .donnees import RESULTATS, charger, fenetres_station
from .entrainement import entrainer_reseau, probas_partie
from .prediction import (charger as charger_modele, construire_reseau, sauvegarder,
                         sauvegarder_ensemble)
from .references import gradient_boosting, variables_tabulaires

BASE = {"cache": 64, "couches": 1, "dropout": 0.2}       # meilleur GNN de la Phase 2
LAMBDA = 0.5                                             # poids de la perte de régression
VARIANTES = {
    "base": {},
    "multitache": {"multitache": True},
    "vent": {"vent": True},
    "station": {"station": True},
    "fenetre48": {"fenetre": 48},
}
GRAINES = (0, 1)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FICHIER = RESULTATS / "ameliorations.json"


def f1_val(d, probas_val):
    heures = d.heures["validation"]
    y = d.cible[heures]
    garde = y >= 0
    return f1_score(y[garde], probas_val[garde].argmax(1), average="macro", labels=range(6))


def essai(d, options, graine):
    cfg = {**BASE, **options}
    modele = construire_reseau("gnn", cfg, d.meta)
    lam = LAMBDA if cfg.get("multitache") else 0.0
    modele, hist, f1 = entrainer_reseau("gnn", modele, d, graine=graine, lam=lam)
    meilleure_epoque = max(hist, key=lambda h: h["f1_val"])["epoque"]
    return modele, {"config": cfg, "graine": graine, "f1_val": f1,
                    "meilleure_epoque": meilleure_epoque, "historique": hist}


def main():
    d = charger(marge=48)
    res = json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}
    res.setdefault("essais", {})
    modeles = {}

    def lancer(nom, options):
        for g in GRAINES:
            cle = f"{nom}/graine{g}"
            print(f"== {cle}")
            modeles[cle], res["essais"][cle] = essai(d, options, g)
            FICHIER.parent.mkdir(parents=True, exist_ok=True)
            FICHIER.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        moyenne = float(np.mean([res["essais"][f"{nom}/graine{g}"]["f1_val"] for g in GRAINES]))
        print(f"   {nom} : F1 val moyenne {moyenne:.4f}")
        return moyenne

    # 1. une amélioration à la fois
    moyennes = {nom: lancer(nom, opt) for nom, opt in VARIANTES.items()}
    retenues = [n for n in VARIANTES if n != "base" and moyennes[n] > moyennes["base"]]
    options = {}
    # 2. combinaison
    if len(retenues) >= 2:
        combo = {k: v for n in retenues for k, v in VARIANTES[n].items()}
        moyennes["combinaison"] = lancer("combinaison", combo)
        VARIANTES["combinaison"] = combo
    choix = max(moyennes, key=moyennes.get)
    options = VARIANTES[choix]
    print(f"Retenues seules : {retenues} ; choix final : {choix} ({moyennes[choix]:.4f})")

    # meilleur des 2 entraînements du réglage choisi -> gnn_ameliore
    cles = [f"{choix}/graine{g}" for g in GRAINES]
    cle = max(cles, key=lambda k: res["essais"][k]["f1_val"])
    gnn = modeles[cle]
    cfg = res["essais"][cle]["config"]
    sauvegarder("gnn_ameliore", "gnn", gnn, cfg, {"f1_val": res["essais"][cle]["f1_val"]})

    # 3. poids de l'ensemble sur la validation
    gb = charger_modele("gradient_boosting", d.meta)
    _, p_gnn = probas_partie(charger_modele("gnn_ameliore", d.meta), d, "validation")
    _, p_gb = probas_partie(gb, d, "validation")
    scores = {a: f1_val(d, a * p_gnn + (1 - a) * p_gb) for a in ALPHAS}
    alpha = max(scores, key=scores.get)
    print("Poids de l'ensemble (F1 val) :", {a: round(s, 4) for a, s in scores.items()})
    sauvegarder_ensemble("ensemble", {"gnn_ameliore": alpha, "gradient_boosting": 1 - alpha})

    # 4. réentraînement sur train + validation
    epoques = int(round(np.mean([res["essais"][k]["meilleure_epoque"] for k in cles])))
    print(f"== gnn_final : {epoques} époques sur train + validation")
    gnn_final = construire_reseau("gnn", cfg, d.meta)
    gnn_final, hist_final, _ = entrainer_reseau(
        "gnn", gnn_final, d, epoques=epoques, partie="train+validation", validation=False,
        lam=LAMBDA if cfg.get("multitache") else 0.0)
    sauvegarder("gnn_final", "gnn", gnn_final, cfg, {"epoques": epoques})

    entr = json.loads((RESULTATS / "entrainement.json").read_text(encoding="utf-8"))
    cfg_gb = entr["gradient_boosting"]["config"]
    arbres = int(gb.modele.n_iter_)
    print(f"== gradient_boosting_final : {arbres} arbres sur train + validation")
    t, n = d.echantillons("train+validation")
    x = variables_tabulaires(fenetres_station(d.X, t, n), d.meta["features"])
    gb_final = gradient_boosting(**cfg_gb)
    gb_final.set_params(max_iter=arbres, early_stopping=False)
    gb_final.fit(x, d.cible[t, n])
    sauvegarder("gradient_boosting_final", "gradient_boosting", gb_final, cfg_gb,
                {"arbres": arbres})
    sauvegarder_ensemble("final", {"gnn_final": alpha, "gradient_boosting_final": 1 - alpha})

    res["resume"] = {"moyennes_val": moyennes, "retenues": retenues, "choix": choix,
                     "config_gnn": cfg, "essai_garde": cle,
                     "ensemble": {"scores_val": {str(a): s for a, s in scores.items()},
                                  "alpha_gnn": alpha},
                     "final": {"epoques_gnn": epoques, "arbres_gb": arbres,
                               "historique_gnn": hist_final}}
    FICHIER.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Terminé.")


if __name__ == "__main__":
    main()
