"""Dessine docs/figures/architecture.png (architecture du système multi-agent).

    python docs/schema_architecture.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SORTIE = Path(__file__).resolve().parent / "figures" / "architecture.png"
ENCRE, ENCRE2, BORD = "#191919", "#666666", "#c2c2c2"
AGENT, OUTIL = "#e8f1fc", "#f4f4f4"          # agents JADE / composants hors agents
BLEU, ORANGE, AQUA, VERT = "#257de0", "#f47230", "#00b894", "#008a17"


def boite(ax, x, y, l, h, titre, texte="", fond=AGENT):
    ax.add_patch(FancyBboxPatch((x, y), l, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fond, ec=BORD, lw=1.2))
    ax.text(x + l / 2, y + h - 0.22, titre, ha="center", va="top", fontsize=11,
            fontweight="bold", color=ENCRE)
    if texte:
        ax.text(x + l / 2, y + h - 0.58, texte, ha="center", va="top", fontsize=8.6,
                color=ENCRE2, linespacing=1.45)


def fleche(ax, a, b, texte, couleur, courbe=0.0, decalage=(0, 0), ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.6,
                                 color=couleur, connectionstyle=f"arc3,rad={courbe}"))
    mx, my = (a[0] + b[0]) / 2 + decalage[0], (a[1] + b[1]) / 2 + decalage[1]
    ax.text(mx, my, texte, ha=ha, va="center", fontsize=8.2, color=ENCRE, linespacing=1.3,
            bbox=dict(fc="white", ec="none", pad=1.2))


fig, ax = plt.subplots(figsize=(13, 8.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 8.2)
ax.axis("off")

boite(ax, 0.3, 6.6, 2.6, 1.2, "Flux rejoué", "données de test heure par heure\n(simulation, pas de capteurs réels)", OUTIL)
boite(ax, 0.3, 4.1, 2.6, 1.3, "Horloge", "diffuse les mesures de\nl'heure, attend la fin\ndu traitement")
boite(ax, 4.2, 3.0, 4.2, 2.9, "12 agents Station",
      "contrôle de son capteur (règles)\ncomparaison aux voisines\nremplacement d'une valeur défaillante\n"
      "prévision locale + confiance\ndemande d'aide si confiance < 0,6\nvote pondéré, réputation des voisines\nalerte si forte pollution prévue")
boite(ax, 9.9, 4.4, 2.8, 1.3, "ServiceModeles", "regroupe les demandes\nd'une heure en un appel")
boite(ax, 9.9, 6.6, 2.8, 1.2, "API FastAPI", "modèles entraînés\n(sans état, sans décision)", OUTIL)
boite(ax, 4.2, 0.4, 4.2, 1.6, "Coordinateur", "choisit le modèle (72 dernières heures)\nalerte ville si ≥ 3 stations en alerte")
boite(ax, 9.9, 0.4, 2.8, 1.6, "Journaux", "messages, décisions,\nprévisions, états\n→ tableau de bord", OUTIL)

fleche(ax, (1.6, 6.6), (1.6, 5.4), "lecture", ENCRE2, decalage=(0.45, 0))
fleche(ax, (2.9, 4.75), (4.2, 4.75), "mesure-capteur\nINFORM", BLEU, decalage=(0, 0.42))
# échanges entre stations : boucle au-dessus de la boîte
fleche(ax, (5.0, 5.9), (7.6, 5.9), "mesure-partagee INFORM\naide-prevision : CFP → PROPOSE / REFUSE\n→ ACCEPT-PROPOSAL (Contract Net)",
       ORANGE, courbe=-0.55, decalage=(0, 1.05))
fleche(ax, (8.4, 4.95), (9.9, 4.95), "prevision-locale\nREQUEST", AQUA, decalage=(0, 0.33))
fleche(ax, (9.9, 4.6), (8.4, 4.6), "INFORM / FAILURE", AQUA, decalage=(0, -0.25))
fleche(ax, (11.3, 5.7), (11.3, 6.6), "HTTP\nPOST", ENCRE2, decalage=(0.45, 0))
fleche(ax, (5.6, 3.0), (5.6, 2.0), "prevision-finale\nINFORM", VERT, decalage=(-0.85, 0))
fleche(ax, (7.0, 2.0), (7.0, 3.0), "choix-modele\nalerte-ville\nINFORM", VERT, decalage=(0.85, 0))
fleche(ax, (4.2, 1.2), (1.6, 4.1), "heure-terminee INFORM", ENCRE2, courbe=-0.25, decalage=(-0.75, -0.3))
fleche(ax, (8.4, 1.2), (9.9, 1.2), "chaque agent\nécrit", ENCRE2, decalage=(0, 0.32))

ax.text(0.3, 0.05, "Bleu clair : agents JADE.  Gris : composants hors agents (ils ne décident rien).  "
        "Étiquette = ontologie + performatif FIPA-ACL.", fontsize=8.5, color=ENCRE2)
SORTIE.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SORTIE, dpi=150, bbox_inches="tight")
print("écrit", SORTIE)
