# Pretraitement des donnees et graphe des stations

## Execution (depuis la racine du depot)
    pip install -r requirements.txt
    python preprocessing/preprocess.py
    python preprocessing/build_graph.py

Placer d'abord les 12 fichiers PRSA_Data_*.csv dans data/raw/
(source : https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data).

## Fichiers produits (data/processed/)
| Fichier | Contenu |
|---|---|
| air_quality_clean.csv | timestamp, station, PM2.5, PM10, TEMP, HUM (valeurs reelles), imputed, complete |
| train.csv / validation.csv / test.csv | features normalisees + target_PM2.5 (t+1, ug/m3) |
| normalization.json | moyenne et ecart-type calcules sur le train seul |
| adjacency_matrix.csv | matrice 12 x 12 (0/1), non orientee |
| stations.json | ordre des stations, coordonnees, voisins, distances |

## Choix
- Valeurs manquantes : derniere valeur connue, 3 heures maximum (aucune information future).
  Les trous plus longs restent vides (complete = 0).
- La cible est toujours une mesure reelle, jamais une valeur remplie.
- Train/validation/test : 70 / 15 / 15 % chronologique. Seules les heures ou les 12 stations
  sont completes sont gardees : verifier que les timestamps sont consecutifs avant de creer des fenetres.
- HUM : formule de Magnus a partir de TEMP et DEWP.
- Graphe : 3 plus proches voisines (distance de Haversine), puis symetrisation.
- Coordonnees : Tsokov et al., tableau 1 (elles ne sont pas dans le dataset UCI).
