# Tableau de bord

Le tableau de bord (Streamlit) montre le système multi-agent pendant qu'il fonctionne. Il ne
prend aucune décision : il lance le rejeu JADE, puis lit les journaux que les agents écrivent
dans `runtime/live/`.

> **Simulation.** Les données de test (juillet 2016 à février 2017) sont rejouées heure par
> heure comme un flux de capteurs. Il n'y a pas de capteurs réels.

## Démarrer

Depuis la racine du projet, dans deux terminaux :

```bash
scripts/start_api.bat          # ou scripts/start_api.sh : service de modèles sur le port 8000
scripts/start_dashboard.bat    # ou scripts/start_dashboard.sh : http://localhost:8501
```

Dans la barre latérale, choisir les options puis cliquer sur **Démarrer le rejeu**. La
première heure simulée apparaît après 10 à 20 secondes (compilation Maven et création des
agents). Les stations prévoient dès qu'elles ont 24 heures d'historique.

Pré-requis : l'environnement Python du projet (`requirements.txt`), Java 17 et Maven dans le
`PATH`. Si une ancienne version de l'API tourne déjà sur le port 8000, la barre latérale
l'indique : il faut l'arrêter et lancer la nouvelle. Une autre adresse peut être saisie dans la
barre latérale, ou fixée par la variable d'environnement `API_URL`.

## Options du rejeu

| Option | Effet |
| --- | --- |
| Mode des agents | **Collaboratif** : les stations partagent leurs mesures, contrôlent les capteurs voisins et demandent de l'aide quand elles sont incertaines. **Seul** : chaque station est isolée. |
| Données rejouées | Test réel, ou test avec pannes de capteurs injectées (`sma/scenario.py` : valeurs bloquées, dérive, capteur muet sur 4 stations). |
| Modèle des stations | **Automatique** : le Coordinateur choisit le modèle qui a eu le plus de bonnes classes sur les 72 dernières heures. Sinon, un modèle individuel fixé (`--modele NOM --modele-fixe`). |
| Vitesse | Durée réelle d'une heure simulée (0,25 à 2 s). |

Le bouton lance `mvn -q -f agents/pom.xml compile exec:java` avec ces options et
`--sortie runtime/live`. Le bouton **Arrêter le rejeu** arrête ce processus et ses enfants,
et seulement lui.

## Onglets

| Onglet | Contenu | Source |
| --- | --- | --- |
| Temps réel | Heure simulée, modèle utilisé, alerte ville. Pour chaque station : PM2.5 reçu, état du capteur et diagnostic, valeur retenue, classe prévue à +6 h, confiance, aide des voisines. Pour la station choisie : PM2.5 des 72 dernières heures (avec les heures où le capteur est jugé défaillant), et classe prévue 6 h à l'avance contre classe observée. | `etat.json`, `previsions.jsonl` ; classe observée tirée de `data/processed/flux_test.csv` |
| Comparer avec un modèle central | N'importe quel modèle entraîné (GNN, ensemble « final »…) prévoit les 12 stations sur le même flux, pannes comprises. Sa prévision s'ajoute au tableau et au graphique des classes. | `POST /prevoir_central` de l'API |
| Messages des agents | Renifleur : heure, émetteur, récepteur, type (performatif ACL), ontologie, conversation, contenu. Filtres par émetteur, récepteur, type, ontologie et texte. « Figer la liste » arrête la mise à jour ; un clic sur une ligne affiche le contenu complet. | `messages.jsonl` (lecture de la fin du fichier seulement) |
| Agents | Une ligne par agent qui décide : entrée, capteur, modèle, dernière décision, part de classes justes avant et après le vote. Pour l'agent choisi : état détaillé, réputation des voisines ou scores des modèles, dernier vote, décisions récentes avec leur raison. | `etat.json`, `decisions.jsonl` |
| Modèles | Métriques de validation et de test de tous les modèles entraînés ; ★ = modèle par défaut. | `resultats/metriques.json` |

L'affichage se met à jour toutes les 2 secondes (désactivable dans la barre latérale).

## Couleurs

Les classes utilisent les couleurs officielles de la norme HJ 633-2012 (vert, jaune, orange,
rouge, violet, bordeaux), toujours accompagnées du nom de la classe. Dans les graphiques, la
valeur retenue et la classe observée sont en bleu, la prévision de l'agent et les mesures
rejetées en orange, le modèle central en vert d'eau, et les heures où le capteur est jugé
défaillant sont marquées d'une croix rouge.

## Fichiers

- `app.py` : l'interface (barre latérale et quatre onglets).
- `outils.py` : lecture des journaux, démarrage et arrêt du rejeu, appels à l'API.
- `../.streamlit/config.toml` : thème clair.
