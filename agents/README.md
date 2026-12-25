# Système multi-agent (JADE)

Java 17, JADE 4.6, Maven. Les agents prennent **toutes les décisions** ; le service de modèles
Python (`api/`) n'est qu'un outil de calcul.

```bash
uvicorn api.main:app --port 8000                       # 1. service de modèles
mvn -q -f agents/pom.xml compile exec:java "-Dexec.args=--mode collaboratif"   # 2. agents
```

Le rejeu des données de **test** heure par heure est une **simulation** (aucun capteur réel).

## Agents

| Agent | Perçoit | But | Décide |
|---|---|---|---|
| `Horloge` | — | rejouer le flux | envoie à chaque station sa mesure brute de l'heure ; avance quand l'heure est close |
| `StationAgent` ×12 | sa mesure, les mesures partagées par ses voisines, la prévision du service, les propositions des voisines, la vérité 6 h après | meilleure prévision à +6 h pour sa zone, avec une confiance honnête | 1. capteur fiable ? 2. remplacer / écarter une valeur douteuse 3. demander de l'aide si confiance < seuil 4. vote pondéré 5. réputation des voisines 6. alerte |
| `Coordinateur` | prévisions finales, classes prévues par chaque modèle et vérité | utiliser le meilleur modèle du moment, prévenir la ville | choix du modèle (72 h glissantes, marge 2 points, pause 24 h), alerte ville (≥ 3 stations) |
| `ServiceModeles` | demandes de prévision | — | aucune : transmet au service Python (regroupe les demandes d'une heure) |

## Messages (FIPA-ACL)

| Ontologie | Performatif | De → vers | Contenu |
|---|---|---|---|
| `mesure-capteur` | INFORM | Horloge → station | mesure brute de l'heure |
| `mesure-partagee` | INFORM | station → voisines | PM2.5 (null si capteur douteux), fiable |
| `prevision-locale` | REQUEST / INFORM | station ↔ ServiceModeles | 48 h d'historique / probabilités par modèle |
| `aide-prevision` | CFP → PROPOSE ou REFUSE → ACCEPT-PROPOSAL | station ↔ voisines | appel à propositions, prévision locale et confiance, poids retenu |
| `prevision-finale` | INFORM | station → Coordinateur | classe, confiance, aide, état du capteur, observation d'il y a 6 h |
| `choix-modele` | INFORM | Coordinateur → stations | modèle à utiliser et raison |
| `alerte-ville` | INFORM | Coordinateur → stations | début / fin d'épisode |
| `heure-terminee` | INFORM | Coordinateur → Horloge | l'heure est close |

## Règles des stations

- **Capteur défaillant** si : aucune valeur ; hors bornes (0–1000) ; valeur identique ≥ 6 h
  au-dessus du plancher de détection ; saut > 200 µg/m³ en 1 h ; en collaboratif seulement,
  valeur > 3 × médiane des voisines + 100. Taux de fausses alertes mesuré sur le train :
  0,03 % à 0,07 % selon la règle.
- **Remplacement** (collaboratif) : moyenne des voisines fiables pondérée par la proximité.
  Seule, la station écarte la valeur et le service comble avec son propre historique.
- **Vote** : poids = confiance × proximité × réputation (soi : confiance, ×0,5 si capteur douteux).
- **Réputation** : r ← r + 0,1 × (1 si la voisine avait proposé la bonne classe, 0 sinon − r).

## Journaux (`runtime/<mode>/`)

`messages.jsonl` (renifleur), `decisions.jsonl` (décisions et raisons), `previsions.jsonl`,
`etat.json` (supervision), `resume.json` (compteurs). Option `--rapide` : seuls les compteurs.

Options de `Lanceur` : `--flux`, `--mode seul|collaboratif`, `--seuil`, `--vitesse-ms`
(0 = au plus vite), `--modele`, `--modele-fixe` (le Coordinateur ne change jamais de modèle), `--sortie`, `--heures`, `--rapide`, `--gui`, `--api`, `--port`.
