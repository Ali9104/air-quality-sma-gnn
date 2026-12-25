# Prédiction collaborative de la qualité de l'air

**Module :** Systèmes multi-agents — Master Big Data, Intelligence Artificielle et Applications
Avancées, 2026-2027, groupe 6.
**Approches utilisées :** systèmes multi-agents (JADE), réseau de neurones de graphe (GNN), LSTM,
apprentissage fédéré (FedAvg).

Tous les chiffres de ce rapport sont produits par le notebook `resultats/02_resultats.ipynb`, qui
lit les résultats enregistrés par les scripts du projet.

---

## 1. Problème

Pékin compte des dizaines de stations de mesure de la qualité de l'air. Chacune voit sa propre
pollution, mais la pollution se déplace avec le vent d'une zone à l'autre, et un capteur peut tomber en
panne. **Objectif :** que chaque station prévoie, **6 heures à l'avance**, la classe de qualité de l'air
de sa zone, et que les stations **collaborent** pour mieux prévoir et pour repérer les capteurs
défaillants.

La cible est la **classe PM2.5** de la norme chinoise HJ 633-2012 (concentration en µg/m³) :

| Classe | Excellent | Bon | Légèrement pollué | Modérément pollué | Fortement pollué | Gravement pollué |
| --- | --- | --- | --- | --- | --- | --- |
| PM2.5 | ≤ 35 | 35–75 | 75–115 | 115–150 | 150–250 | > 250 |

Une classe plutôt qu'une concentration : c'est ce qui sert à décider (alerte, recommandations), et
c'est ce que demandent les métriques du sujet (F1, précision, rappel, AUC).

## 2. Données

- **Source :** *Beijing Multi-Site Air Quality*, UCI Machine Learning Repository (Chen, 2017),
  doi:10.24432/C5RK5G, licence CC BY 4.0. Mesures du Beijing Municipal Environmental Monitoring Center,
  météo de la China Meteorological Administration.
- **Contenu :** 12 stations, mesures horaires du 1er mars 2013 au 28 février 2017 (35 064 heures,
  420 768 lignes). Six polluants (PM2.5, PM10, SO2, NO2, CO, O3) et la météo (température, pression,
  point de rosée, pluie, vitesse et direction du vent).
- **Manquants :** de 0,1 % (météo) à 4,9 % (CO).

## 3. Prétraitement

Code : `preprocessing/pretraitement.py`, expliqué pas à pas dans `preprocessing/01_pretraitement.ipynb`.
Le **même code** sert à l'entraînement, à l'API et aux agents.

1. **Découpage chronologique** 70 / 15 / 15 % : train (mars 2013 – déc. 2015), validation
   (déc. 2015 – juil. 2016), test (juil. 2016 – févr. 2017). Un découpage aléatoire ferait fuir
   l'information (deux heures voisines se ressemblent trop).
2. **Nettoyage :** valeurs hors bornes physiques retirées (16 valeurs d'O3) ; capteurs **bloqués**
   (même valeur pendant 24 h au-dessus du plancher de détection : 517 heures de CO, 1 143 d'O3) retirés.
3. **Imputation causale** (sans regarder le futur) : report de la dernière valeur sur 3 heures au plus,
   puis moyenne des autres stations à la même heure, puis médiane du train. Un indicateur
   « PM2.5 imputé » est ajouté en entrée.
4. **Transformations :** log(1 + x) des polluants et de la pluie (distributions très asymétriques),
   normalisation (moyenne et écart-type **du train**), direction du vent en sinus / cosinus, heure et
   jour de l'année en sinus / cosinus, week-end. 19 variables au total.
5. **Échantillons :** fenêtre des 24 dernières heures → classe à t + 6 h, sans chevauchement entre
   parties : 288 032 échantillons de train, 61 476 de validation, 61 519 de test.
6. **Graphe des stations :** chaque station est reliée à ses 3 plus proches voisines (graphe
   symétrisé), poids gaussien de la distance.

Les classes sont déséquilibrées (36 % « Excellent », 4 % « Gravement pollué » dans le train) : la
métrique principale est donc la **F1 macro**, qui donne le même poids à chaque classe, et les pertes
sont pondérées par l'inverse de la fréquence des classes.

## 4. Modèles

| Modèle | Ce qu'il voit | Principe |
| --- | --- | --- |
| Persistance | sa station | « la classe dans 6 h = la classe actuelle » : la référence minimale |
| Gradient boosting | sa station | arbres boostés (scikit-learn) sur des résumés de la fenêtre (retards, moyennes, tendances) |
| LSTM | sa station | réseau récurrent sur les 24 h (2 couches, 64 neurones), mêmes poids pour toutes les stations |
| LSTM fédéré (FedAvg) | sa station | même LSTM, entraîné sans centraliser les données : chaque station entraîne une copie locale, le serveur moyenne les poids (29 tours, 154 Mo échangés) |
| GNN | les 12 stations | le même encodeur LSTM résume chaque station, puis 2 couches de convolution de graphe (GCN) mêlent les résumés des voisines |
| GNN amélioré | les 12 stations | GNN + un vecteur appris par station (seule option retenue sur la validation) |
| Ensemble | les 12 stations | 0,75 × GNN amélioré + 0,25 × gradient boosting (poids choisi sur la validation) |
| **Final** | les 12 stations | le même ensemble réentraîné sur train + validation : **modèle par défaut** |

**Protocole sans fuite.** Normalisation et imputation ajustées sur le train seul. Hyperparamètres,
options du GNN, poids de l'ensemble et seuil des agents choisis sur la **validation**. Le **test** ne
sert qu'à l'évaluation finale. Entraînement : AdamW, arrêt précoce sur la F1 de validation
(patience 5), gradient borné à 1. Chaque option du GNN a été essayée avec deux graines.

## 5. Système multi-agent

![Architecture du système](figures/architecture.png)

Le système tourne sur **JADE** (Java). Les agents prennent **toutes** les décisions ; l'API Python
(FastAPI) n'est qu'un outil sans état qui calcule des probabilités quand on le lui demande. Les données
de test sont **rejouées heure par heure** comme un flux de capteurs (simulation).

| Agent | Perçoit | But | Décide | Envoie |
| --- | --- | --- | --- | --- |
| **Horloge** | le flux rejoué | faire avancer le temps | rien (outil de simulation) | `mesure-capteur` INFORM aux stations |
| **Station** (× 12) | sa mesure, les mesures de ses voisines, la prévision du service, les propositions des voisines, le modèle choisi, la vérité 6 h plus tard | prévoir sa classe à +6 h avec une confiance honnête, signaler la forte pollution | 1. son capteur est-il fiable ? 2. remplacer ou écarter une valeur fausse ; 3. demander de l'aide ? 4. quelles propositions croire (vote) ; 5. réputation des voisines ; 6. alerte | `mesure-partagee` INFORM, `prevision-locale` REQUEST, `aide-prevision` CFP / PROPOSE / REFUSE / ACCEPT-PROPOSAL, `prevision-finale` INFORM |
| **Coordinateur** | les prévisions finales et la vérité | garder le meilleur modèle, avertir la ville | quel modèle utiliser ; alerte ville | `choix-modele` INFORM, `alerte-ville` INFORM, `heure-terminee` INFORM |
| **ServiceModeles** | les demandes de prévision | répondre vite | rien (regroupe les demandes d'une heure en un appel HTTP) | `prevision-locale` INFORM ou FAILURE |

**Règles de décision d'une station.**

- **Diagnostic du capteur :** défaillant si la valeur est absente, hors de [0, 1000] µg/m³, identique
  depuis 6 heures (au-dessus du plancher de détection), en saut de plus de 200 µg/m³ en une heure, ou
  (en mode collaboratif seulement) supérieure à 3 × la médiane des voisines + 100. Sur le train, ces
  règles se déclenchent à tort sur 0,03 à 0,07 % des heures.
- **Valeur défaillante :** en mode collaboratif, remplacée par la moyenne des voisines pondérée par la
  proximité ; seule, la station ne peut que l'écarter.
- **Demande d'aide (Contract Net) :** si la confiance (probabilité de la classe prévue) est sous
  **0,6** ou si le capteur est défaillant, la station envoie un appel à propositions (CFP) à ses
  voisines. Chacune répond PROPOSE (sa prévision et sa confiance) ou REFUSE (son propre capteur est en
  panne).
- **Vote pondéré :** poids d'une voisine = confiance × proximité × réputation ; poids propre =
  confiance (divisé par 2 si son capteur est défaillant). La station accepte (ACCEPT-PROPOSAL) les
  propositions utilisées.
- **Réputation :** 6 heures plus tard, la vérité arrive ; r ← r + 0,1 × (juste − r), avec juste = 1 si
  la voisine avait proposé la bonne classe.
- **Coordinateur :** garde le modèle individuel qui a eu le plus de bonnes classes sur les 72 dernières
  heures ; il n'en change qu'avec 2 points d'écart et au plus une fois par 24 h (sinon il oscille).
  Alerte ville si au moins 3 stations prévoient « Fortement pollué » ou pire.

Les agents utilisent des modèles **individuels** (persistance, gradient boosting, LSTM, fédéré) : un
agent ne dispose que de ses données et de ce que ses voisines lui envoient. Le modèle central (GNN,
ensemble) sert de référence.

![Négociation Contract Net vue dans le renifleur du tableau de bord](figures/renifleur_contract_net.png)

*Une négociation réelle vue dans le renifleur du tableau de bord : Guanyuan, incertaine, envoie un CFP à
ses 6 voisines ; elles proposent leur prévision ; Guanyuan accepte celles qu'elle a utilisées dans son
vote.*

## 6. Résultats

### 6.1 Modèles (test, 61 259 échantillons)

| Modèle | F1 macro val. | F1 macro test [IC 95 %] | Précision | Rappel | AUC | Exactitude |
| --- | --- | --- | --- | --- | --- | --- |
| Persistance | 0,484 | 0,491 [0,465 ; 0,512] | 0,491 | 0,491 | 0,701 | 0,574 |
| Gradient boosting | 0,516 | 0,508 [0,485 ; 0,526] | 0,497 | 0,528 | 0,869 | 0,589 |
| LSTM | 0,507 | 0,489 [0,463 ; 0,507] | 0,483 | 0,521 | 0,868 | 0,575 |
| LSTM fédéré | 0,514 | 0,491 [0,465 ; 0,511] | 0,483 | 0,524 | 0,867 | 0,575 |
| GNN | 0,528 | 0,505 [0,481 ; 0,525] | 0,499 | 0,532 | 0,879 | 0,593 |
| GNN amélioré | 0,536 | 0,527 [0,502 ; 0,547] | 0,515 | 0,554 | 0,884 | 0,610 |
| Ensemble | 0,544 | 0,532 [0,508 ; 0,553] | 0,520 | 0,559 | 0,886 | 0,615 |
| **Final** | — | **0,535** [0,510 ; 0,555] | 0,522 | 0,565 | 0,885 | 0,613 |

Intervalles : bootstrap sur des jours entiers. F1 par classe, matrices de confusion, courbes ROC et
courbes d'entraînement : voir le notebook (`resultats/figures/`). MAE / RMSE ne s'appliquent pas : les
modèles prédisent une classe (la persistance, qui recopie la concentration, a une MAE de 35 µg/m³).

**Écarts significatifs** (bootstrap apparié sur les jours, 2 000 tirages) :

| Comparaison | Écart de F1 | IC 95 % | Conclusion |
| --- | --- | --- | --- |
| Final − persistance | +0,044 | [+0,027 ; +0,062] | le meilleur modèle bat nettement la référence |
| Gradient boosting − persistance | +0,017 | [−0,003 ; +0,037] | pas significatif |
| GNN − LSTM | +0,016 | [+0,004 ; +0,027] | **le graphe aide** |
| Fédéré − LSTM | +0,002 | [−0,010 ; +0,014] | le fédéré ne coûte rien |
| GNN amélioré − GNN | +0,022 | [+0,010 ; +0,036] | l'identité de station aide |
| Ensemble − GNN amélioré | +0,005 | [+0,002 ; +0,009] | petit gain, significatif |
| Final − ensemble | +0,003 | [−0,008 ; +0,012] | réentraîner n'apporte pas de gain mesurable |

![Matrices de confusion](../resultats/figures/matrices_confusion.png)

Les erreurs se font presque toujours vers une classe voisine (87 à 90 % des prévisions sont justes à une
classe près). Le modèle final reconnaît bien mieux les épisodes « Gravement pollué » que la persistance
(82 % contre 59 %) ; les classes intermédiaires restent difficiles.

### 6.2 Agents : collaboration contre agents seuls

Rejeu complet du test (5 331 heures) par les agents JADE, sur le flux réel puis sur un flux où l'on a
injecté des pannes sur 4 stations (valeurs bloquées, dérive 3x + 150, capteur muet ; environ 5 % des
heures-station). Le seuil de confiance 0,6 a été choisi sur la validation.

| Système | F1 sans pannes | F1 avec pannes | F1 pendant les pannes | Pannes détectées | Fausses alarmes | Messages / h |
| --- | --- | --- | --- | --- | --- | --- |
| Agents seuls | 0,503 | 0,487 | 0,226 | 59 % (dérives : 8 %) | 0,17 % | 49 |
| Agents collaboratifs | 0,507 | 0,506 | **0,476** | **89 %** (dérives : 89 %) | 0,23 % | 110 |
| Modèle central final | 0,535 | 0,525 | 0,391 | — | — | — |

![F1 pendant les pannes](../resultats/figures/sma_pannes.png)

- Sans pannes, la collaboration apporte peu (+0,004) : quand tous les capteurs sont bons, la mesure
  locale suffit presque. Les stations demandent de l'aide pour 44 % des prévisions ; le vote change la
  classe dans 14 % de ces cas et fait passer les classes justes de 41,5 % à 42,5 % parmi eux.
- Pendant les pannes, la collaboration double la F1 (0,48 contre 0,23). Seule, une station ne voit
  presque jamais une **dérive** (la valeur reste plausible) ; en se comparant à ses voisines, elle la
  détecte et la remplace.
- Le modèle central est meilleur quand tout va bien (il voit tout le réseau), mais sans contrôle des
  capteurs il tombe à 0,39 pendant les pannes.
- Coût : 2,2 fois plus de messages et un peu plus de fausses alarmes.

### 6.3 Tableau de bord

![Tableau de bord](figures/tableau_de_bord.png)

Le tableau de bord (Streamlit) lance et arrête le rejeu, montre en direct les prévisions des 12
stations (avec possibilité de comparer à n'importe quel modèle entraîné), le renifleur des messages
(diagramme de séquence et journal filtrable) et l'état, les entrées, les décisions et les raisons de
chaque agent.

## 7. Limites

- **Prévision à 6 h difficile :** F1 macro de 0,535 ; les classes intermédiaires (35 µg/m³ de large)
  sont souvent confondues avec leurs voisines.
- **Pannes simulées :** les types de pannes et leur fréquence sont choisis par nous ; de vraies pannes
  peuvent être plus subtiles. Les règles de détection sont fixes, pas apprises.
- **Un seul jeu de données :** Pékin 2013-2017, 12 stations proches (60 km au plus entre deux stations). Rien ne garantit
  que les seuils (0,6, 3 × médiane) se transposent ailleurs.
- **Test utilisé deux fois :** après la phase 2 puis après les améliorations. Les règles des
  améliorations ont été fixées sur la validation avant de regarder le test, mais les derniers gains
  (+0,003 à +0,03) peuvent être légèrement optimistes.
- **Agents dans un seul processus :** les 15 agents tournent dans un conteneur JADE sur une machine ;
  le fédéré est simulé (pas de vrai réseau entre stations).
- **Modèles centraux hors des agents :** les agents n'utilisent que des modèles individuels ; le GNN,
  meilleur, n'est pas utilisable par une station seule.

## 8. Questions probables et réponses

**Pourquoi est-ce un vrai système multi-agent et pas un programme découpé en morceaux ?**
Chaque station a ses propres perceptions (son capteur, les messages reçus), un but, et prend des
décisions qui changent ce qui se passe : écarter ou remplacer une valeur, demander de l'aide, choisir
quelles voisines croire, ajuster leur réputation, déclencher une alerte. Aucun agent ne connaît l'état
global ; tout passe par des messages FIPA-ACL. Le Coordinateur décide du modèle à partir des
performances qu'il observe. Le comportement global (protection contre les pannes) émerge de ces
décisions locales.

**Pourquoi Contract Net ?**
C'est le protocole standard FIPA pour « demander à d'autres agents une contribution, puis choisir ».
Ici la station n'impose rien : elle appelle, les voisines proposent ou refusent selon leur propre état
(une voisine en panne refuse), et la station choisit selon ses critères (confiance, proximité,
réputation).

**Pourquoi la réputation ?**
Une voisine peut être régulièrement mauvaise (capteur en dérive, zone différente). La réputation,
apprise en comparant ses propositions à la vérité, réduit son poids dans les votes futurs sans règle
écrite à la main.

**La collaboration n'améliore presque rien sans pannes. Alors à quoi sert-elle ?**
À la robustesse. Quand tous les capteurs sont bons, une station a déjà l'essentiel de l'information
dans sa propre mesure. Quand un capteur dérive, une station seule ne peut pas le savoir (8 % des dérives
détectées) ; avec ses voisines, elle en détecte 89 % et garde une prévision correcte (F1 0,48 contre
0,23).

**Pourquoi le modèle central (GNN) est-il meilleur que les agents ?**
Il voit les 12 stations en même temps et a été entraîné à combiner leurs informations. Les agents
n'utilisent que des modèles individuels et un vote simple. En revanche, le modèle central n'a aucun
contrôle de la qualité des capteurs : pendant les pannes, il tombe sous les agents collaboratifs. Les
deux approches sont complémentaires.

**Pourquoi la F1 macro et pas l'exactitude ?**
Les classes sont déséquilibrées. Un modèle qui dirait toujours « Excellent » aurait 41 % d'exactitude
sur le test et serait inutile pour les alertes. La F1 macro donne le même poids à chaque classe.

**Comment avez-vous évité la fuite d'information ?**
Découpage chronologique ; normalisation, imputation et poids des classes calculés sur le train ;
imputation causale (jamais de valeur future) ; fenêtres qui ne franchissent pas la frontière entre
parties ; tous les choix sur la validation ; le test pour l'évaluation finale seulement.

**Pourquoi un GNN ?**
La pollution se déplace d'une station à l'autre. Le GNN reçoit le graphe des stations et apprend à
mêler l'information des voisines. Il a exactement le même encodeur que le LSTM : leur écart (+0,016,
significatif) mesure l'apport du graphe et rien d'autre.

**Qu'apporte l'apprentissage fédéré ?**
Les données de chaque station restent chez elle : seuls les poids du modèle circulent (154 Mo au total).
Le modèle obtenu n'est pas significativement moins bon que le LSTM entraîné sur toutes les données
réunies.

**Pourquoi la persistance est-elle si difficile à battre ?**
La pollution change lentement : le PM2.5 actuel est corrélé à 0,77 avec celui de dans 6 heures. Le LSTM
seul ne la bat pas en F1 ; il faut l'information des voisines (GNN) et l'ensemble pour la battre
nettement. Les modèles appris donnent en plus des probabilités (AUC 0,89 contre 0,70), utiles pour
régler le seuil d'alerte.

**Pourquoi un seuil de confiance de 0,6 ?**
Testé sur la validation (0, 0,45 et 0,6) : 0,6 donne la meilleure F1 moyenne (sans et avec pannes).
Un seuil plus haut ferait demander de l'aide presque tout le temps, pour plus de messages.

**Comment le Coordinateur évite-t-il d'osciller entre deux modèles ?**
Il ne change de modèle que si l'autre fait au moins 2 points de mieux sur 72 heures, et pas plus d'une
fois par 24 heures (hystérésis).

**Les données sont-elles réelles ?**
Oui (mesures officielles de Pékin), mais le flux est un **rejeu** des données de test : il n'y a pas de
capteur réel branché. Les pannes du scénario sont injectées volontairement pour l'expérience.

**Que feriez-vous avec plus de temps ?**
Faire apprendre aux agents leurs règles de détection (au lieu de seuils fixes) ; donner aux agents
l'accès au message du GNN (une station recevant les résumés de ses voisines) ; distribuer réellement
les agents sur plusieurs machines ; tester sur d'autres villes.
