"""Outils du tableau de bord : lecture des journaux des agents, pilotage du rejeu, API.

Le tableau de bord ne prend aucune décision : il lit ce que les agents JADE écrivent
dans runtime/live/ (messages.jsonl, decisions.jsonl, previsions.jsonl, etat.json) et
peut lancer ou arrêter un rejeu (processus Maven -> Lanceur JADE).
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

RACINE = Path(__file__).resolve().parent.parent
DONNEES = RACINE / "data" / "processed"
RESULTATS = RACINE / "resultats"
LIVE = RACINE / "runtime" / "live"
LANCEMENT = LIVE / "lancement.json"

FLUX = {
    "Test (données réelles)": "flux_test.csv",
    "Test avec pannes de capteurs injectées": "flux_test_pannes.csv",
}
# Agents : un modèle individuel (chaque station prévoit avec ses seules données).
MODELES_AGENTS = ["persistance", "gradient_boosting", "lstm", "federe"]


# ---------------------------------------------------------------- lecture des journaux

def lire_fin(chemin, n):
    """Les n dernières lignes JSON d'un fichier .jsonl, sans lire tout le fichier."""
    chemin = Path(chemin)
    if not chemin.exists() or n <= 0:
        return []
    with open(chemin, "rb") as f:
        f.seek(0, os.SEEK_END)
        taille = f.tell()
        bloc, donnees = 65536, b""
        while taille > 0 and donnees.count(b"\n") <= n:
            pas = min(bloc, taille)
            taille -= pas
            f.seek(taille)
            donnees = f.read(pas) + donnees
    lignes = donnees.splitlines()
    if taille > 0:
        lignes = lignes[1:]          # première ligne possiblement coupée
    sortie = []
    for ligne in lignes[-n:]:
        try:
            sortie.append(json.loads(ligne))
        except json.JSONDecodeError:  # ligne en cours d'écriture
            pass
    return sortie


def lire_json(chemin):
    try:
        return json.loads(Path(chemin).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def meta():
    return lire_json(DONNEES / "meta.json")


def verite(nom_flux="flux_test.csv"):
    """PM2.5 réellement mesuré (flux sans pannes), tableau heure x station."""
    df = pd.read_csv(DONNEES / nom_flux, usecols=["timestamp", "station", "PM2.5"],
                     parse_dates=["timestamp"])
    return df.pivot(index="timestamp", columns="station", values="PM2.5")


def charger_flux(nom_flux):
    return pd.read_csv(DONNEES / nom_flux, parse_dates=["timestamp"])


def historique_brut(df, heure, heures=72):
    """Les mesures brutes des `heures` dernières heures (toutes stations) jusqu'à `heure`."""
    fin = pd.Timestamp(heure)
    df = df[(df.timestamp > fin - pd.Timedelta(hours=heures)) & (df.timestamp <= fin)]
    df["timestamp"] = df.timestamp.dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


# ---------------------------------------------------------------- API (service de modèles)

def etat_api(url):
    """(compatible, détail) : l'API répond-elle et est-ce la version actuelle ?"""
    try:
        r = requests.get(url.rstrip("/") + "/sante", timeout=2)
        r.raise_for_status()
        sante = r.json()
    except (requests.RequestException, ValueError):
        return False, None
    if "individuels" not in sante:      # ancienne version du projet
        return False, sante
    return True, sante


def prevision_centrale(url, df_flux, heure, modele):
    """Prévision des 12 stations par un modèle central, sur le même flux que les agents."""
    hist = historique_brut(df_flux, heure)
    lignes = json.loads(hist.to_json(orient="records"))
    r = requests.post(url.rstrip("/") + "/prevoir_central",
                      json={"historique": lignes, "modele": modele}, timeout=20)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- pilotage du rejeu

def _mvn():
    for nom in ("mvn.cmd", "mvn") if sys.platform == "win32" else ("mvn",):
        chemin = shutil.which(nom)
        if chemin:
            return chemin
    return None


def _vivant(pid):
    if sys.platform == "win32":
        sortie = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                capture_output=True, text=True).stdout
        return str(pid) in sortie
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def lancement():
    """Le rejeu lancé depuis le tableau de bord (ou None) et s'il tourne encore."""
    info = lire_json(LANCEMENT)
    if not info:
        return None, False
    termine = (LIVE / "resume.json").exists()
    return info, (not termine) and _vivant(info["pid"])


def _vider(dossier, essais=10):
    """Recrée un dossier vide. Sous Windows, un processus qui vient d'être arrêté peut
    garder ses fichiers ouverts quelques instants : on réessaie."""
    for _ in range(essais):
        try:
            if dossier.exists():
                shutil.rmtree(dossier)
            dossier.mkdir(parents=True)
            return
        except PermissionError:
            time.sleep(0.5)
    raise RuntimeError(f"Impossible de vider {dossier} : un rejeu précédent tourne-t-il encore ?")


def demarrer(mode, nom_flux, modele, fixe, vitesse_ms, api):
    """Vide runtime/live puis lance le rejeu JADE en arrière-plan. Renvoie le PID."""
    mvn = _mvn()
    if mvn is None:
        raise RuntimeError("Maven (mvn) introuvable dans le PATH")
    _vider(LIVE)
    options = ["--mode", mode, "--flux", f"data/processed/{nom_flux}",
               "--modele", modele, "--vitesse-ms", str(vitesse_ms),
               "--api", api, "--sortie", "runtime/live", "--port", "1180"]
    if fixe:
        options.append("--modele-fixe")
    commande = [mvn, "-q", "-f", "agents/pom.xml", "compile", "exec:java",
                "-Dexec.args=" + " ".join(options)]
    supp = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if sys.platform == "win32" else {"start_new_session": True})
    env = dict(os.environ, MAVEN_OPTS="-Dsun.stdout.encoding=UTF-8 -Dsun.stderr.encoding=UTF-8")
    with open(LIVE / "jade.log", "w", encoding="utf-8") as journal:   # le fils garde sa copie
        proc = subprocess.Popen(commande, cwd=RACINE, stdout=journal, env=env,
                                stderr=subprocess.STDOUT, **supp)
    LANCEMENT.write_text(json.dumps({
        "pid": proc.pid, "mode": mode, "flux": nom_flux, "modele": modele,
        "modele_fixe": fixe, "vitesse_ms": vitesse_ms, "api": api,
        "debut": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False),
        encoding="utf-8")
    return proc.pid


def arreter(pid):
    """Arrête le rejeu lancé par le tableau de bord (et ses processus enfants)."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except OSError:
            pass
    for _ in range(20):          # attendre la fin effective (au plus 5 s)
        if not _vivant(pid):
            break
        time.sleep(0.25)


def fin_journal_jade(n=15):
    chemin = LIVE / "jade.log"
    if not chemin.exists():
        return ""
    lignes = chemin.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lignes[-n:])
