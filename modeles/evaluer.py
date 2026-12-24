"""Évaluation FINALE sur le test (une seule fois, après tous les choix) et modèle par défaut.

    python -m modeles.evaluer

Modèle par défaut (règle fixée avant l'évaluation) :
- s'il existe, le modèle « final » (ensemble choisi sur la validation puis réentraîné sur
  train + validation, voir modeles/ameliorer.py) ;
- sinon, le modèle qui a la meilleure F1 macro sur la VALIDATION.
Choisir sur le test reviendrait à utiliser le test pour décider, donc à surestimer.

Tous les modèles sont évalués sur les mêmes échantillons (48 h d'historique exigées).
Les modèles entraînés sur la validation (SUR_VALIDATION) n'ont pas de score de validation.

Sorties :
  resultats/metriques.json        métriques validation + test de chaque modèle
  resultats/predictions_test.npz  probabilités du test (courbes ROC du notebook de résultats)
  modeles/sauvegardes/defaut.json modèle par défaut et justification
"""
import json

import numpy as np
from sklearn.metrics import f1_score

from .donnees import RESULTATS, SAUVEGARDES, charger
from .entrainement import concentrations_partie, evaluer_partie
from .prediction import SUR_VALIDATION, modeles_disponibles
from .prediction import charger as charger_modele

TIRAGES = 300


def intervalle_f1(y, pred, jours, graine=0):
    """IC à 95 % de la F1 macro par bootstrap sur des JOURS entiers.

    On tire des jours et non des heures : deux heures voisines sont très corrélées, tirer
    des heures isolées donnerait un intervalle faussement étroit.
    """
    rng = np.random.default_rng(graine)
    uniques = np.unique(jours)
    par_jour = {j: np.flatnonzero(jours == j) for j in uniques}
    valeurs = []
    for _ in range(TIRAGES):
        idx = np.concatenate([par_jour[j] for j in rng.choice(uniques, len(uniques))])
        valeurs.append(f1_score(y[idx], pred[idx], average="macro", labels=range(6),
                                zero_division=0))
    return [float(np.percentile(valeurs, 2.5)), float(np.percentile(valeurs, 97.5))]


def main():
    d = charger(marge=48)
    entrainement = {}
    f = RESULTATS / "entrainement.json"
    if f.exists():
        entrainement = json.loads(f.read_text(encoding="utf-8"))

    resultats, predictions = {}, {}
    for nom in modeles_disponibles():
        pred = charger_modele(nom, d.meta)
        val = None if nom in SUR_VALIDATION else evaluer_partie(pred, d, "validation")[0]
        test, (heures, p) = evaluer_partie(pred, d, "test")
        y = d.cible[heures]
        garde = y >= 0
        jours = np.broadcast_to((heures // 24)[:, None], y.shape)[garde]
        test["f1_macro_ic95"] = intervalle_f1(y[garde], p[garde].argmax(1), jours)
        c = concentrations_partie(pred, d, "test")
        if c is not None:                      # régression : erreur en µg/m³
            vrai = d.cible_pm25[heures]
            connu = ~np.isnan(vrai)
            ecart = c[connu] - vrai[connu]
            test["mae"] = float(np.abs(ecart).mean())
            test["rmse"] = float(np.sqrt((ecart ** 2).mean()))
        resultats[nom] = {"description": pred.description, "validation": val, "test": test,
                          "config": entrainement.get(nom, {}).get("config", {}),
                          "rapide": entrainement.get(nom, {}).get("rapide", False)}
        predictions[nom] = p.astype(np.float16)
        vf = "  —   " if val is None else f"{val['f1_macro']:.4f}"
        print(f"{nom:24s} val F1 {vf} | test F1 {test['f1_macro']:.4f} "
              f"[{test['f1_macro_ic95'][0]:.3f}-{test['f1_macro_ic95'][1]:.3f}]  "
              f"acc {test['accuracy']:.4f}  AUC {test['auc_macro']:.4f}"
              + (f"  MAE {test['mae']:.1f}" if "mae" in test else ""))

    avec_val = [k for k in resultats if resultats[k]["validation"] is not None]
    if "final" in resultats:
        defaut, critere = "final", ("ensemble choisi sur la validation, "
                                    "réentraîné sur train + validation")
    else:
        defaut = max(avec_val, key=lambda k: resultats[k]["validation"]["f1_macro"])
        critere = "meilleure F1 macro sur la validation"
    RESULTATS.mkdir(parents=True, exist_ok=True)
    (RESULTATS / "metriques.json").write_text(
        json.dumps(resultats, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(RESULTATS / "predictions_test.npz", heures=heures,
                        cible=d.cible[heures], **predictions)
    (SAUVEGARDES / "defaut.json").write_text(json.dumps({
        "defaut": defaut,
        "critere": critere,
        "f1_validation": (resultats[defaut]["validation"] or {}).get("f1_macro"),
        "f1_test": resultats[defaut]["test"]["f1_macro"]}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    print(f"\nModèle par défaut : {defaut} ({critere})")


if __name__ == "__main__":
    main()
