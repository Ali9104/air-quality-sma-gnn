"""Sonde du taux d'apprentissage, sur la VALIDATION uniquement.

Usage : python -m gnn.tune --config 3st

Le jeu de test n'est jamais charge ici : tous les choix de conception
(taux d'apprentissage, variante gcn_skip) sont faits sur la validation afin
que l'evaluation finale sur le test reste non biaisee.
"""
import argparse
import json
import logging

import numpy as np

from gnn import config as cfg
from gnn.data import load_all, load_edge_index
from gnn.train import train_one

GRID = (1e-3, 1e-2)
SEEDS = (0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=cfg.CONFIGS, default="3st")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    stations, splits = load_all(args.config)
    splits = {k: v for k, v in splits.items() if k != "test"}  # test exclu volontairement
    edge_index = load_edge_index(stations)

    results = {}
    for kind in cfg.MODEL_KINDS:
        for lr in GRID:
            maes, epochs = [], []
            for seed in SEEDS:
                _, best, _ = train_one(kind, seed, splits, edge_index, len(stations), lr=lr)
                maes.append(best["val_mae"])
                epochs.append(best["epoch"])
            results[f"{kind}@lr={lr:g}"] = {
                "val_mae_per_seed": [round(m, 3) for m in maes],
                "val_mae_mean": round(float(np.mean(maes)), 3),
                "best_epochs": epochs}
            print(f"{kind:9s} lr={lr:<6g} MAE validation moyenne = {np.mean(maes):6.2f}  "
                  f"(epoques : {epochs})", flush=True)

    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    (cfg.RESULTS / f"lr_probe_{args.config}.json").write_text(
        json.dumps({"config": args.config, "grid": list(GRID), "seeds": list(SEEDS),
                    "split_used": ["train", "validation"], "results": results}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
