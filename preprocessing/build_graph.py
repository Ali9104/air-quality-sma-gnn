"""Graphe des stations (K plus proches voisines, aretes ponderees).
Usage (apres preprocess.py) : python preprocessing/build_graph.py --k 3
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd

from preprocess import OUT, STATIONS, require

log = logging.getLogger("build_graph")

# (latitude, longitude). Deux publications donnent ces memes valeurs :
# https://pdfs.semanticscholar.org/90aa/2a5d7fb784191707cc9db4e03cf756921b2d.pdf
# https://pmc.ncbi.nlm.nih.gov/articles/PMC9510312/
COORDS = {
    "Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220), "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655), "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352),
}


def haversine(a, b):
    lat1, lon1, lat2, lon2 = np.radians([*a, *b])
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def knn(dist, k):
    adj = np.zeros(dist.shape, dtype=int)
    for i in range(len(dist)):
        adj[i, [j for j in np.argsort(dist[i]) if j != i][:k]] = 1
    return np.maximum(adj, adj.T)


def is_connected(adj):
    seen, todo = {0}, [0]
    while todo:
        for j in np.flatnonzero(adj[todo.pop()]):
            if j not in seen:
                seen.add(j)
                todo.append(j)
    return len(seen) == len(adj)


def train_correlation():
    """Correlation du PM2.5 entre stations, sur la periode train seulement."""
    clean = pd.read_csv(OUT / "air_quality_clean.csv", parse_dates=["timestamp"])
    require(set(clean["station"]) == set(STATIONS), "Stations du dataset differentes")
    train_end = pd.read_csv(OUT / "train.csv", parse_dates=["timestamp"])["timestamp"].max()
    wide = clean[clean["timestamp"] <= train_end].pivot(
        index="timestamp", columns="station", values="PM2.5")
    return wide[STATIONS].corr().to_numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    k = parser.parse_args().k
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    require(set(COORDS) == set(STATIONS), "COORDS ne correspond pas aux 12 stations")
    require(1 <= k < len(STATIONS), "K doit etre entre 1 et 11")

    dist = np.array([[haversine(COORDS[a], COORDS[b]) for b in STATIONS] for a in STATIONS])
    corr = train_correlation()

    comparison = []
    for candidate in range(1, 7):
        a = knn(dist, candidate)
        comparison.append({
            "k": candidate, "edges": int(a.sum() // 2), "connected": is_connected(a),
            "mean_distance_km": round(float(dist[a == 1].mean()), 2),
            "mean_pm25_correlation": round(float(np.nanmean(corr[a == 1])), 3)})
    log.info("Comparaison des K :\n%s", pd.DataFrame(comparison).to_string(index=False))

    adj = knn(dist, k)
    require(is_connected(adj), f"Graphe non connexe avec K={k} : aucun fichier ecrit")

    # Poids gaussien : proche de 1 si les stations sont proches
    sigma = dist[np.triu_indices_from(dist, 1)].std()
    weights = np.where(adj == 1, np.exp(-((dist / sigma) ** 2)), 0.0)

    require(np.array_equal(adj, adj.T) and not adj.diagonal().any(), "Matrice invalide")
    require(np.allclose(weights, weights.T), "Poids non symetriques")

    for name, matrix in [("adjacency_matrix", adj), ("adjacency_weighted", weights)]:
        pd.DataFrame(matrix, index=STATIONS, columns=STATIONS).to_csv(OUT / f"{name}.csv")

    info = {"order": STATIONS, "k": k, "sigma_km": round(float(sigma), 3),
            "k_comparison": comparison,
            "stations": [{
                "index": i, "name": n,
                "latitude": COORDS[n][0], "longitude": COORDS[n][1],
                "neighbors": [{"name": STATIONS[j],
                               "distance_km": round(float(dist[i, j]), 2),
                               "weight": round(float(weights[i, j]), 4)}
                              for j in np.flatnonzero(adj[i])]}
                for i, n in enumerate(STATIONS)]}
    (OUT / "stations.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info("Graphe ecrit : K=%d, %d aretes", k, adj.sum() // 2)


if __name__ == "__main__":
    main()