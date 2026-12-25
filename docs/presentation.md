# Présentation — plan des diapositives

Soutenance d'environ 15 minutes, puis questions. Une diapositive = un message. Les figures viennent de
`docs/figures/` et `resultats/figures/` ; les réponses aux questions probables sont à la fin de
`docs/rapport.md`.

---

### 1. Titre

**Prédiction collaborative de la qualité de l'air** — systèmes multi-agents + GNN + apprentissage fédéré.
Groupe 6, module Systèmes multi-agents.

> **À dire :** 12 stations de Pékin qui prévoient leur pollution à 6 heures et s'entraident.

### 2. Le problème

- Prévoir, 6 h à l'avance, la classe PM2.5 (norme HJ 633-2012, 6 classes) de chaque station.
- La pollution se déplace d'une station à l'autre ; un capteur peut tomber en panne.
- Question : des stations qui **collaborent** prévoient-elles mieux que des stations isolées ?

> **À dire :** on prévoit une classe, parce que c'est ce qui sert à décider d'une alerte.

### 3. Les données et le protocole

- UCI Beijing Multi-Site (CC BY 4.0) : 12 stations, 2013-2017, horaire, polluants + météo.
- Découpage **chronologique** 70 / 15 / 15 ; tout est ajusté sur le train, choisi sur la validation ;
  le test ne sert qu'à la fin.
- Figure : `resultats/figures/repartition_classes.png`.

> **À dire :** classes déséquilibrées → F1 macro. Pas de découpage aléatoire : ce serait de la fuite.

### 4. Les modèles

- Références : persistance, gradient boosting.
- Individuels : LSTM, LSTM **fédéré** (FedAvg : les données restent dans chaque station).
- Collaboratif : **GNN** (même encodeur LSTM + 2 couches de graphe entre voisines).
- Ensemble GNN + gradient boosting, réentraîné sur train + validation → **modèle final**.

> **À dire :** LSTM et GNN ont le même encodeur ; leur écart mesure l'apport du graphe et rien d'autre.

### 5. Résultats des modèles

- Tableau (rapport, § 6.1) : persistance 0,491 → GNN 0,505 → final **0,535** de F1 macro.
- Significatif : final − persistance +0,044 ; GNN − LSTM +0,016. Fédéré ≈ LSTM.
- Figure : `resultats/figures/matrices_confusion.png`.

> **À dire :** la persistance est forte (corrélation 0,77 à 6 h). Les erreurs restantes se font vers
> une classe voisine.

### 6. Architecture multi-agent

- Figure : `docs/figures/architecture.png`.
- Horloge (rejeu), 12 Stations, Coordinateur, ServiceModeles ; API Python sans état, sans décision.

> **À dire :** les agents décident tout ; l'API n'est qu'une calculatrice de probabilités.

### 7. Ce que décide une station

1. Mon capteur est-il fiable ? (absent, hors bornes, figé, saut ; écart aux voisines)
2. Si non : remplacer par la moyenne des voisines.
3. Ma confiance est-elle sous 0,6 ? → demander de l'aide.
4. Quelles propositions croire ? vote pondéré confiance × proximité × réputation.
5. 6 h plus tard : mettre à jour la réputation des voisines.
6. Forte pollution prévue → alerte.

> **À dire :** chaque décision est journalisée avec sa raison ; on la voit dans le tableau de bord.

### 8. Contract Net en action

- Figure : `docs/figures/renifleur_contract_net.png` (renifleur du tableau de bord).
- CFP → PROPOSE / REFUSE → ACCEPT-PROPOSAL.

> **À dire :** une voisine dont le capteur est en panne refuse : elle ne propage pas une mauvaise valeur.

### 9. Le Coordinateur

- Choisit le modèle individuel qui a le mieux marché sur les 72 dernières heures.
- Hystérésis : 2 points d'écart et 24 h minimum entre deux changements.
- Alerte ville si au moins 3 stations prévoient une forte pollution.

### 10. Expérience : collaboration contre agents seuls

- Rejeu de tout le test, avec et sans pannes injectées (bloquée, dérive, muette).
- Figure : `resultats/figures/sma_pannes.png`.
- Pendant les pannes : F1 **0,48** collaboratif contre **0,23** seul ; dérives détectées 89 % contre 8 %.

> **À dire :** sans pannes, la collaboration n'apporte presque rien (+0,004) : c'est honnête. Sa
> valeur est la robustesse. Coût : 110 messages par heure contre 49.

### 11. Démonstration

- `scripts/start_api.bat`, puis `scripts/start_dashboard.bat`, puis **Démarrer le rejeu** (flux avec
  pannes, mode collaboratif).
- Montrer : station en panne dans le tableau, renifleur filtré sur `aide-prevision`, décisions d'une
  station dans l'onglet Agents.

> **Préparer :** lancer l'API avant la soutenance ; les premières prévisions arrivent après ~20 s.

### 12. Limites et suite

- Prévision à 6 h difficile pour les classes intermédiaires.
- Pannes simulées, règles de détection fixes ; un seul jeu de données.
- Suite : apprendre les règles de détection, donner aux agents le message du GNN, distribuer les agents.

### 13. Conclusion

- Meilleur modèle : ensemble final, F1 0,535, significativement au-dessus de la persistance.
- Le graphe aide ; le fédéré ne coûte rien.
- Les agents collaboratifs protègent la prévision quand les capteurs tombent en panne.
