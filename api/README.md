# Service de modèles (FastAPI)

Outil appelé par les agents JADE (via l'agent `ServiceModeles`). Il **ne prend aucune
décision** : il transforme des mesures brutes en probabilités des 6 classes HJ 633-2012 à +6 h.

```bash
uvicorn api.main:app --port 8000        # depuis la racine du dépôt
# documentation interactive : http://localhost:8000/docs
```

| Route | Rôle |
|---|---|
| `GET /sante` | modèles chargés, modèle par défaut, modèles individuels |
| `GET /modeles` | description de chaque modèle |
| `POST /prevoir_station` | prévision d'**une** station à partir de **ses** mesures (modèles individuels : persistance, gradient boosting, LSTM, fédéré) |
| `POST /prevoir_stations` | plusieurs stations en un appel, chacune traitée **comme si elle était seule** (même résultat qu'un appel par station, plus rapide) |
| `POST /prevoir_central` | toutes les stations par un modèle central (GNN, ensemble `final`) |

Requête `POST /prevoir_station` :

```json
{"station": "Dongsi",
 "historique": [{"timestamp": "2016-08-01 10:00:00", "PM2.5": 93.0, "PM10": 110.0,
                 "SO2": 2.0, "NO2": 40.0, "CO": 900.0, "O3": 145.0, "TEMP": 25.9,
                 "PRES": 1000.6, "DEWP": 23.4, "RAIN": 0.0, "WSPM": 3.9, "wd": "NW"}, "..."]}
```

`historique` : au moins 24 mesures horaires (48 conseillées), valeur manquante = `null`.
Le prétraitement en ligne est **le même code** que hors ligne (`preprocessing/pretraitement.py`,
paramètres ajustés sur le train) : `tests/test_api.py` vérifie que le résultat est identique.

Réponse : `probas` (6 probabilités par modèle), `classes` (classe prévue par modèle),
`pm25_actuel`, `heure`, `horizon_h`.
