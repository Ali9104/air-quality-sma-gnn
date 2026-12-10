# API de prédiction PM2.5 (FastAPI)

Service consommé par le `PredictionAgent` JADE. Il charge les poids de `models/` et prédit le PM2.5 à t+1.

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000     # depuis la racine du dépôt
# documentation interactive : http://localhost:8000/docs
```

| Variable | Défaut | Rôle |
|---|---|---|
| `AIRQ_CONFIG` | `3st` | Jeu de modèles : `3st` (stations JADE) ou `12st` |
| `AIRQ_MODEL` | `gcn_skip` | Modèle utilisé si la requête n'en précise pas (`mlp`, `gcn`, `gcn_skip`) |

## Format JSON proposé (à valider avec Ali)

Les champs reprennent le `prediction-request` JADE (`cycle;station,pm25,pm10,temperature,humidity;...`).

**`POST /predict`** — requête

```json
{
  "cycle": 1,
  "stations": [
    {"name": "Aotizhongxin", "pm25": 45.0, "pm10": 65.0, "temperature": 22.0, "humidity": 55.0},
    {"name": "Changping",    "pm25": 50.0, "pm10": 70.0, "temperature": 23.0, "humidity": 60.0},
    {"name": "Dingling",     "pm25": 40.0, "pm10": 60.0, "temperature": 21.0, "humidity": 50.0}
  ]
}
```

Réponse `200`

```json
{
  "cycle": 1,
  "model": "gcn_skip",
  "horizon_hours": 1,
  "unit": "ug/m3",
  "predictions": [
    {"station": "Aotizhongxin", "pm25_next_hour": 45.25},
    {"station": "Changping",    "pm25_next_hour": 50.06},
    {"station": "Dingling",     "pm25_next_hour": 40.17}
  ]
}
```

- `cycle` (optionnel) est renvoyé tel quel pour associer la réponse au cycle JADE.
- `model` (optionnel) : `mlp`, `gcn` ou `gcn_skip`.

**`GET /health`** → `{"status":"ok","model_loaded":true,"config":"3st","default_model":"gcn_skip","available_models":[...],"stations":[...],"features":["pm25","pm10","temperature","humidity"]}`.
`status` vaut `degraded` (et `model_loaded: false`) si les poids sont introuvables ; `/predict` répond alors `503`.

## Conventions convenues (à confirmer)

| Sujet | Choix |
|---|---|
| **Ordre des stations** | Aotizhongxin, Changping, Dingling. Les stations sont identifiées **par leur nom** : l'ordre reçu est sans importance, la réponse suit toujours l'ordre canonique. Les 3 stations sont obligatoires, sans doublon. |
| **Ordre des features** | PM2.5, PM10, température, humidité relative (= colonnes de la matrice 3 × 4 du `PredictionAgent`) |
| **Unités** | PM2.5 et PM10 en µg/m³, température en °C, humidité en % — **valeurs brutes** |
| **Normalisation** | Faite **par l'API** (z-score du train, `data/processed/normalization.json`). Le `PredictionAgent` n'a **pas** à normaliser. |
| **Sortie** | PM2.5 à t+1 en µg/m³, brut, borné à 0 |
| **Validation** | PM ∈ [0, 1000], température ∈ [−60, 60], humidité ∈ [0, 100], pas de NaN/Infini : sinon `422` |

## Codes d'erreur

| Code | Cause |
|---|---|
| `422` | Valeur invalide ou manquante, station manquante/inconnue/dupliquée, modèle inconnu |
| `503` | Modèles non chargés |

## Exemples

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d @api/examples/predict_request.json
```

Côté Java : convertir le message `cycle;station,pm25,pm10,temperature,humidity;...` en JSON ci-dessus,
poster sur `/predict` (timeout conseillé 5 s) et ignorer le cycle si l'API répond autre chose que `200`.

## Tests

```bash
python -m pytest tests/test_api.py -q
```
