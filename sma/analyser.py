"""Analyse d'un rejeu des agents : qualité des prévisions, détection des pannes, coût.

    python -m sma.analyser runtime/collaboratif [runtime/seul ...]

Les prévisions des agents (previsions.jsonl) sont comparées à la VRAIE classe à +6 h
(donnees.npz), sur les mêmes heures que l'évaluation des modèles (Phase 2). Même quand un
capteur est en panne, la vérité reste la mesure réelle : on mesure si les agents s'en
sortent malgré la panne.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from modeles.donnees import charger, pp

ETIQUETTES = list(range(6))


def en_heures(dates):
    """Horodatages -> entiers (heures depuis 1970), comme le tableau temps de donnees.npz."""
    return pd.to_datetime(dates).to_numpy().astype("datetime64[h]").astype(np.int64)


def charger_previsions(dossier):
    p = pd.read_json(Path(dossier) / "previsions.jsonl", lines=True)
    p["h"] = en_heures(p["heure"])
    return p


def pannes_injectees(flux_nom):
    """(station, heure) des pannes du scénario, avec leur type ; vide si flux sans panne."""
    if "pannes" not in flux_nom:
        return {}
    partie = "test" if "test" in flux_nom else "validation"
    res = {}
    for p in json.loads((pp.OUT / f"pannes_{partie}.json").read_text(encoding="utf-8")):
        for h in pd.date_range(p["debut"], p["fin"], freq="h"):
            res[(p["station"], int(h.value // 3_600_000_000_000))] = p["type"]
    return res


def metriques(y, pred):
    return {"f1_macro": float(f1_score(y, pred, average="macro", labels=ETIQUETTES,
                                       zero_division=0)),
            "accuracy": float(accuracy_score(y, pred)),
            "f1_par_classe": f1_score(y, pred, average=None, labels=ETIQUETTES,
                                      zero_division=0).round(4).tolist(),
            "n": int(len(y))}


def analyser(dossier, d=None):
    d = d or charger(marge=48)
    resume = json.loads((Path(dossier) / "resume.json").read_text(encoding="utf-8"))
    partie = "test" if "test" in resume["flux"] else "validation"
    temps = np.load(pp.OUT / "donnees.npz")["temps"]
    indice = {int(t): i for i, t in enumerate(temps)}
    garde = set(temps[d.heures[partie]].tolist())

    p = charger_previsions(dossier)
    p = p[p["h"].isin(garde)].copy()
    s = {s: i for i, s in enumerate(d.meta["stations"])}
    p["vraie"] = [int(d.cible[indice[h], s[st]]) for h, st in zip(p["h"], p["station"])]
    p = p[p["vraie"] >= 0]
    injectees = pannes_injectees(resume["flux"])
    p["panne"] = [injectees.get((st, h)) for st, h in zip(p["station"], p["h"])]

    res = {"dossier": str(dossier), "mode": resume["mode"], "flux": resume["flux"],
           "seuil": resume["seuil_confiance"], "duree_s": resume["duree_s"],
           "global": metriques(p["vraie"], p["classe"]),
           "local_seul": metriques(p["vraie"], p["classe_locale"])}
    if injectees:
        en_panne = p["panne"].notna()
        res["pendant_pannes"] = metriques(p.loc[en_panne, "vraie"], p.loc[en_panne, "classe"])
        res["hors_pannes"] = metriques(p.loc[~en_panne, "vraie"], p.loc[~en_panne, "classe"])
        # détection : heures de panne injectée signalées « défaillant » (rappel), et fausses
        # alarmes = signalements hors panne injectée alors qu'une valeur a bien été reçue
        signale = p["capteur"] == "defaillant"
        res["detection"] = {
            "rappel": float(signale[en_panne].mean()),
            "rappel_par_type": {t: float(signale[p["panne"] == t].mean())
                                for t in ("bloque", "derive", "absent")},
            "fausses_alarmes_pct": float((signale & ~en_panne & p["pm25_brut"].notna()).sum()
                                         / max(1, (~en_panne).sum()) * 100)}
    aide = p["aide"].astype(bool)
    res["aide"] = {"taux_demande": float(aide.mean()),
                   "classe_changee_par_le_vote": float((p.loc[aide, "classe"]
                                                        != p.loc[aide, "classe_locale"]).mean())
                   if aide.any() else 0.0,
                   "juste_avant_vote": float((p.loc[aide, "classe_locale"]
                                              == p.loc[aide, "vraie"]).mean()) if aide.any() else None,
                   "juste_apres_vote": float((p.loc[aide, "classe"]
                                              == p.loc[aide, "vraie"]).mean()) if aide.any() else None}
    res["messages_total"] = int(sum(resume["messages"].values()))
    res["messages_par_heure"] = res["messages_total"] / max(1, resume["heures_rejouees"])
    res["messages"] = resume["messages"]
    res["decisions"] = resume["decisions"]
    return res


def reference_centrale(flux_nom, modele="final", d=None):
    """Le modèle central (toutes les stations, aucun agent) sur le MÊME flux brut,
    pannes comprises, préparé en ligne comme le ferait un serveur central."""
    from modeles.en_ligne import fenetre_depuis_brut
    from modeles.prediction import charger as charger_modele
    d = d or charger(marge=48)
    partie = "test" if "test" in flux_nom else "validation"
    temps = np.load(pp.OUT / "donnees.npz")["temps"]
    flux = pd.read_csv(pp.OUT / flux_nom, parse_dates=["timestamp"])
    flux["h"] = en_heures(flux["timestamp"])
    pred = charger_modele(modele, d.meta)
    par_h = {h: g for h, g in flux.groupby("h")}
    y, yp, panne = [], [], []
    injectees = pannes_injectees(flux_nom)
    for t in d.heures[partie]:
        h = int(temps[t])
        lignes = pd.concat([par_h[k] for k in range(h - 47, h + 1) if k in par_h])
        fenetre, _ = fenetre_depuis_brut(lignes.drop(columns="h"), d.meta["stations"], d.meta)
        p = pred.probas(fenetre)
        for i, st in enumerate(d.meta["stations"]):
            if d.cible[t, i] >= 0:
                y.append(int(d.cible[t, i]))
                yp.append(int(np.argmax(p[i])))
                panne.append((st, h) in injectees)
    y, yp, panne = map(np.asarray, (y, yp, panne))
    res = {"modele": modele, "flux": flux_nom, "global": metriques(y, yp)}
    if injectees:
        res["pendant_pannes"] = metriques(y[panne], yp[panne])
        res["hors_pannes"] = metriques(y[~panne], yp[~panne])
    return res


def main():
    d = charger(marge=48)
    for dossier in sys.argv[1:]:
        r = analyser(dossier, d)
        print(json.dumps({k: v for k, v in r.items() if k not in ("messages", "decisions")},
                         indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
