"""Expérience : agents COLLABORATIFS contre agents SEULS, avec et sans pannes de capteurs.

    uvicorn api.main:app --port 8000        # dans un autre terminal
    python -m sma.experience                # ~1 h (rejeux en parallèle)

1. Réglage sur la VALIDATION : seuil de confiance en dessous duquel une station demande
   de l'aide, parmi SEUILS (0 = ne demande de l'aide que si son capteur est défaillant).
   Critère : F1 macro moyenne des rejeux sans panne et avec pannes.
2. Test (une fois) : seul / collaboratif (seuil retenu), sans et avec pannes, plus la
   référence centrale (modèle « final » de la Phase 2 sur le même flux brut).
Sortie : resultats/experience_sma.json
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from modeles.donnees import RACINE, RESULTATS, charger

from .analyser import analyser, reference_centrale

SEUILS = [0.0, 0.45, 0.6]
PARALLELE = 4


def mvn():
    return "mvn.cmd" if sys.platform == "win32" else "mvn"


def rejouer(nom, flux, mode, seuil, port, api):
    sortie = f"runtime/experience/{nom}"
    if (RACINE / sortie / "resume.json").exists():      # déjà fait : reprise après arrêt
        print(f"  déjà fait : {nom}", flush=True)
        return nom, RACINE / sortie
    args = (f"--flux data/processed/{flux} --mode {mode} --seuil {seuil} --vitesse-ms 0 "
            f"--rapide --port {port} --api {api} --sortie {sortie}")
    r = subprocess.run([mvn(), "-q", "-o", "-f", "agents/pom.xml", "exec:java",
                        f"-Dexec.args={args}"], cwd=RACINE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0 or not (RACINE / sortie / "resume.json").exists():
        raise RuntimeError(f"rejeu {nom} en échec :\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    print(f"  terminé : {nom}", flush=True)
    return nom, RACINE / sortie


def lancer(plan, api):
    """plan : liste de (nom, flux, mode, seuil). Rejeux en parallèle (ports différents)."""
    with ThreadPoolExecutor(PARALLELE) as ex:
        futurs = [ex.submit(rejouer, nom, f, m, s, 1200 + i, api)
                  for i, (nom, f, m, s) in enumerate(plan)]
        return dict(f.result() for f in futurs)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--api", default="http://127.0.0.1:8000")
    args = a.parse_args()
    subprocess.run([mvn(), "-q", "-o", "-f", "agents/pom.xml", "compile"], cwd=RACINE,
                   check=True)
    d = charger(marge=48)
    res = {"seuils_testes": SEUILS}

    print("1. Réglage du seuil sur la validation")
    plan = [(f"val_seul_{p}", f"flux_validation{s}.csv", "seul", 0.0)
            for p, s in (("propre", ""), ("pannes", "_pannes"))]
    plan += [(f"val_collab_{seuil}_{p}", f"flux_validation{s}.csv", "collaboratif", seuil)
             for seuil in SEUILS for p, s in (("propre", ""), ("pannes", "_pannes"))]
    dossiers = lancer(plan, args.api)
    res["validation"] = {n: analyser(dos, d) for n, dos in dossiers.items()}
    score = {s: (res["validation"][f"val_collab_{s}_propre"]["global"]["f1_macro"]
                 + res["validation"][f"val_collab_{s}_pannes"]["global"]["f1_macro"]) / 2
             for s in SEUILS}
    seuil = max(score, key=score.get)
    res["seuil_retenu"] = seuil
    res["score_validation_par_seuil"] = score
    print(f"   seuil retenu : {seuil} ({score})")

    print("2. Test : seul / collaboratif, sans et avec pannes")
    plan = [(f"test_{m}_{p}", f"flux_test{s}.csv", m, seuil if m == "collaboratif" else 0.0)
            for m in ("seul", "collaboratif") for p, s in (("propre", ""), ("pannes", "_pannes"))]
    dossiers = lancer(plan, args.api)
    res["test"] = {n: analyser(dos, d) for n, dos in dossiers.items()}
    print("3. Référence centrale (modèle final, mêmes flux)")
    res["central"] = {}
    for p, s in (("propre", ""), ("pannes", "_pannes")):
        cache = RACINE / "runtime" / "experience" / f"central_{p}.json"
        if not cache.exists():                     # long (~10 min) : gardé en cas d'arrêt
            cache.write_text(json.dumps(reference_centrale(f"flux_test{s}.csv", "final", d)),
                             encoding="utf-8")
        res["central"][p] = json.loads(cache.read_text(encoding="utf-8"))
        print(f"  terminé : central_{p}", flush=True)

    RESULTATS.mkdir(exist_ok=True)
    (RESULTATS / "experience_sma.json").write_text(json.dumps(res, indent=1,
                                                              ensure_ascii=False),
                                                   encoding="utf-8")
    print("\nF1 macro (test)        sans panne   avec pannes   pendant les pannes")
    for m in ("seul", "collaboratif"):
        r1, r2 = res["test"][f"test_{m}_propre"], res["test"][f"test_{m}_pannes"]
        print(f"  agents {m:13s} {r1['global']['f1_macro']:.4f}       "
              f"{r2['global']['f1_macro']:.4f}        {r2['pendant_pannes']['f1_macro']:.4f}")
    c1, c2 = res["central"]["propre"], res["central"]["pannes"]
    print(f"  central (final)      {c1['global']['f1_macro']:.4f}       "
          f"{c2['global']['f1_macro']:.4f}        {c2['pendant_pannes']['f1_macro']:.4f}")


if __name__ == "__main__":
    main()
