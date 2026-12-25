"""Scénario de pannes de capteurs, injectées dans le flux rejoué par les agents.

    python -m sma.scenario            # écrit flux_<partie>_pannes.csv et pannes_<partie>.json

Trois types de panne, sur le PM2.5 de 4 stations, un épisode environ tous les 7 jours :
- bloque : le capteur répète la même valeur (valeur du début de l'épisode) ;
- derive : le capteur surestime fortement (3 x valeur réelle + 150 µg/m³) ;
- absent : le capteur n'envoie plus rien.
Le scénario est tiré au hasard avec une graine fixe : il est identique d'une exécution à
l'autre et pour les deux modes (agents seuls / collaboratifs), ce qui rend la comparaison
équitable. La vérité (cibles) reste le PM2.5 réel : on mesure si les agents s'en sortent.
"""
import json

import numpy as np
import pandas as pd

from modeles.donnees import pp

STATIONS_EN_PANNE = ["Dongsi", "Huairou", "Gucheng", "Nongzhanguan"]
TYPES = ["bloque", "derive", "absent"]
ECART_JOURS = 7
DUREE_H = (12, 48)


def generer(flux, graine=0):
    rng = np.random.default_rng(graine)
    heures = pd.to_datetime(flux["timestamp"]).drop_duplicates().sort_values().to_numpy()
    debut_utile = pp.HISTORIQUE_FLUX + pp.FENETRE          # mémoire initiale intacte
    pannes = []
    for k, station in enumerate(STATIONS_EN_PANNE):
        t = debut_utile + int(rng.integers(0, 24 * ECART_JOURS))
        i = k
        while t < len(heures) - DUREE_H[1]:
            duree = int(rng.integers(*DUREE_H))
            pannes.append({"station": station, "type": TYPES[i % len(TYPES)],
                           "debut": str(pd.Timestamp(heures[t])),
                           "fin": str(pd.Timestamp(heures[t + duree - 1]))})
            i += 1
            t += duree + 24 * ECART_JOURS + int(rng.integers(-48, 48))
    return pannes


def appliquer(flux, pannes):
    """Copie du flux avec les pannes appliquées au PM2.5."""
    flux = flux.copy()
    ts = pd.to_datetime(flux["timestamp"])
    for p in pannes:
        dans = (flux["station"] == p["station"]) & (ts >= p["debut"]) & (ts <= p["fin"])
        if p["type"] == "absent":
            flux.loc[dans, "PM2.5"] = np.nan
        elif p["type"] == "derive":
            flux.loc[dans, "PM2.5"] = 3 * flux.loc[dans, "PM2.5"] + 150
        else:                                        # bloque
            avant = flux.loc[(flux["station"] == p["station"]) & (ts <= p["debut"]), "PM2.5"]
            flux.loc[dans, "PM2.5"] = avant.dropna().iloc[-1]
    return flux


def main():
    for partie in ("validation", "test"):
        flux = pd.read_csv(pp.OUT / f"flux_{partie}.csv")
        pannes = generer(flux, graine=0 if partie == "test" else 1)
        appliquer(flux, pannes).to_csv(pp.OUT / f"flux_{partie}_pannes.csv", index=False)
        (pp.OUT / f"pannes_{partie}.json").write_text(json.dumps(pannes, indent=1),
                                                       encoding="utf-8")
        heures = sum((pd.Timestamp(p["fin"]) - pd.Timestamp(p["debut"])).total_seconds() / 3600
                     + 1 for p in pannes)
        print(f"{partie} : {len(pannes)} pannes, {heures:.0f} heures-station "
              f"({heures / (flux['station'].nunique() * flux['timestamp'].nunique()):.1%})")


if __name__ == "__main__":
    main()
