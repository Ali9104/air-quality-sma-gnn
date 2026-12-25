"""Interface commune à tous les modèles : utilisée par l'évaluation, l'API et les agents.

Entrée  : fenêtres (B, 24, N, F), variables normalisées par pretraitement.transformer
Sortie  : probabilités (B, N, 6) des classes HJ 633-2012 à +6 h

Ainsi l'application et l'évaluation passent exactement par le même code.
"""
import json

import joblib
import numpy as np
import torch

from .donnees import SAUVEGARDES, aretes, orientations, pm25_courant, vers_microgrammes
from .references import persistance, variables_tabulaires
from .reseaux import GNNTemporel, LSTMStation

DESCRIPTIONS = {
    "persistance": "Référence : la classe dans 6 h = la classe actuelle",
    "gradient_boosting": "Modèle classique (arbres de décision boostés), individuel",
    "lstm": "LSTM individuel : chaque station n'utilise que son historique",
    "gnn": "GNN temporel : LSTM + échange entre stations voisines (graphe)",
    "federe": "LSTM entraîné en fédéré (FedAvg) : les données restent dans chaque station",
    "gnn_ameliore": "GNN + améliorations retenues sur la validation",
    "ensemble": "Moyenne pondérée GNN amélioré + gradient boosting (poids choisi sur la validation)",
    "final": "Ensemble réentraîné sur train + validation : modèle livré",
    "gnn_final": "Composant du modèle final (GNN, train + validation)",
    "gradient_boosting_final": "Composant du modèle final (gradient boosting, train + validation)",
}
# modèles entraînés sur la validation : leur score de validation ne veut rien dire
SUR_VALIDATION = {"final", "gnn_final", "gradient_boosting_final"}


class Predicteur:
    def __init__(self, nom, meta, modele=None, type_=None, composants=None):
        self.nom = nom
        self.type = type_ or nom
        self.meta = meta
        self.modele = modele
        self.features = meta["features"]
        self.composants = composants or []          # ensemble : [(Predicteur, poids), ...]
        self.fenetre = getattr(modele, "fenetre", 24)
        if self.composants:
            self.fenetre = max(c.fenetre for c, _ in self.composants)
        if isinstance(modele, torch.nn.Module):
            modele.eval()

    @property
    def donne_concentration(self):
        if self.composants:
            return any(c.donne_concentration for c, _ in self.composants)
        return self.type == "persistance" or getattr(self.modele, "multitache", False)

    def concentrations(self, fenetres, lot=256):
        """PM2.5 prévu à +6 h (µg/m³), (B, N), si le modèle sait le faire, sinon None."""
        fenetres = np.asarray(fenetres, dtype=np.float32)
        if fenetres.ndim == 3:                         # une seule fenêtre
            r = self.concentrations(fenetres[None], lot)
            return None if r is None else r[0]
        if self.composants:
            c = [c for c, _ in self.composants if c.donne_concentration]
            return c[0].concentrations(fenetres, lot) if c else None
        if self.type == "persistance":
            return pm25_courant(fenetres, self.meta)
        if not getattr(self.modele, "multitache", False):
            return None
        with torch.no_grad():
            z = [self.modele.forward_complet(torch.from_numpy(fenetres[i:i + lot]))[1].numpy()
                 for i in range(0, len(fenetres), lot)]
        return vers_microgrammes(np.concatenate(z), self.meta)

    @property
    def description(self):
        return DESCRIPTIONS.get(self.nom, self.type)

    def probas(self, fenetres, lot=256):
        fenetres = np.asarray(fenetres, dtype=np.float32)
        if fenetres.ndim == 3:                         # une seule fenêtre (24, N, F)
            return self.probas(fenetres[None], lot)[0]
        if self.composants:
            return sum(w * c.probas(fenetres, lot) for c, w in self.composants)
        fenetres = fenetres[:, -self.fenetre:]
        b, l, n, f = fenetres.shape
        if self.type == "persistance":
            return persistance(pm25_courant(fenetres, self.meta))
        if self.type == "gradient_boosting":
            parstation = fenetres.transpose(0, 2, 1, 3).reshape(b * n, l, f)
            p = self.modele.predict_proba(variables_tabulaires(parstation, self.features))
            return p.reshape(b, n, -1).astype(np.float32)
        sorties = []
        with torch.no_grad():
            for i in range(0, b, lot):
                x = torch.from_numpy(fenetres[i:i + lot])
                if self.type == "gnn":
                    logits = self.modele(x)
                else:                                   # lstm et federe : par station
                    k = x.shape[0]
                    logits = self.modele(x.permute(0, 2, 1, 3).reshape(k * n, l, f))
                    logits = logits.reshape(k, n, -1)
                sorties.append(torch.softmax(logits, -1).numpy())
        return np.concatenate(sorties)


# ---------------------------------------------------------------- sauvegarde / chargement
def construire_reseau(type_, config, meta):
    nf = len(meta["features"])
    if type_ == "gnn":
        ei, ew = aretes(meta)
        extra = {}
        if config.get("vent"):
            extra = {"orientation": orientations(meta),
                     "i_vent": (meta["features"].index("vent_sin"),
                                meta["features"].index("vent_cos"))}
        return GNNTemporel(nf, ei, ew, len(meta["stations"]), **config, **extra)
    return LSTMStation(nf, **config)


def sauvegarder(nom, type_, modele, config, infos=None):
    SAUVEGARDES.mkdir(parents=True, exist_ok=True)
    infos = infos or {}
    if isinstance(modele, torch.nn.Module):
        torch.save({"type": type_, "config": config, "etat": modele.state_dict(),
                    "infos": infos}, SAUVEGARDES / f"{nom}.pt")
    else:
        joblib.dump({"type": type_, "config": config, "modele": modele, "infos": infos},
                    SAUVEGARDES / f"{nom}.joblib")


def sauvegarder_ensemble(nom, poids):
    """poids : {nom_du_modèle: poids}, somme = 1."""
    SAUVEGARDES.mkdir(parents=True, exist_ok=True)
    (SAUVEGARDES / f"{nom}.json").write_text(json.dumps(
        {"type": "ensemble", "composants": poids}, indent=1), encoding="utf-8")


def modeles_disponibles():
    noms = ["persistance"]
    noms += sorted(p.stem for p in SAUVEGARDES.glob("*.pt"))
    noms += sorted(p.stem for p in SAUVEGARDES.glob("*.joblib"))
    noms += sorted(p.stem for p in SAUVEGARDES.glob("*.json") if p.stem != "defaut")
    return noms


def charger(nom, meta):
    if nom == "persistance":
        return Predicteur(nom, meta)
    pt, jl = SAUVEGARDES / f"{nom}.pt", SAUVEGARDES / f"{nom}.joblib"
    if pt.exists():
        d = torch.load(pt, map_location="cpu", weights_only=False)
        reseau = construire_reseau(d["type"], d["config"], meta)
        reseau.load_state_dict(d["etat"])
        return Predicteur(nom, meta, reseau, d["type"])
    if jl.exists():
        d = joblib.load(jl)
        return Predicteur(nom, meta, d["modele"], d["type"])
    js = SAUVEGARDES / f"{nom}.json"
    if js.exists():
        d = json.loads(js.read_text(encoding="utf-8"))
        comp = [(charger(c, meta), w) for c, w in d["composants"].items()]
        return Predicteur(nom, meta, type_="ensemble", composants=comp)
    raise FileNotFoundError(f"Modèle inconnu : {nom!r} (disponibles : {modeles_disponibles()})")


def nom_defaut():
    f = SAUVEGARDES / "defaut.json"
    return json.loads(f.read_text(encoding="utf-8"))["defaut"] if f.exists() else "persistance"
