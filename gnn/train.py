"""Entrainement des modeles MLP et GCN.

Usage (depuis la racine du depot) :
    python -m gnn.train --config 3st            # modele deploye (3 stations JADE)
    python -m gnn.train --config 12st           # experience complementaire (12 stations)

Pour chaque modele et chaque graine :
  - perte : MSE masquee sur le PM2.5 a t+1 standardise (seuls les points valides) ;
  - optimiseur Adam, arret anticipe sur la MAE de validation (en ug/m3) ;
  - poids sauvegardes dans models/runs/<config>/<modele>_seed<k>.pt.
Le meilleur modele (MAE de validation) de chaque type est copie dans
models/<modele>_<config>.pt : c'est lui que charge l'API.
"""
import argparse
import copy
import json
import logging
import random
import shutil
import time

import numpy as np
import torch

from gnn import config as cfg
from gnn.data import feature_scaling, load_all, load_edge_index, target_scaling
from gnn.metrics import mae
from gnn.models import build_model, count_parameters

log = logging.getLogger("train")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def masked_mse(pred, target, mask):
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(model, split, batch_size=1024):
    """PM2.5 predit a t+1, en ug/m3, pour tout un split : tableau (T, N)."""
    t_mean, t_std = target_scaling()
    model.eval()
    out = [model(split.X[i:i + batch_size]) for i in range(0, len(split), batch_size)]
    return (torch.cat(out) * t_std + t_mean).numpy()


def train_one(kind, seed, splits, edge_index, num_nodes, lr=None):
    set_seed(seed)
    t_mean, t_std = target_scaling()
    model = build_model(kind, edge_index, num_nodes, cfg.HIDDEN, cfg.DROPOUT)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr or cfg.LEARNING_RATE,
                                 weight_decay=cfg.WEIGHT_DECAY)
    train, val = splits["train"], splits["validation"]
    y_train = (train.y - t_mean) / t_std
    mask_train = train.mask.float()

    history = {"train_loss": [], "val_mae": []}
    best = {"val_mae": float("inf"), "state": None, "epoch": 0}
    generator = torch.Generator().manual_seed(seed)

    for epoch in range(1, cfg.MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train), generator=generator)
        total, count = 0.0, 0.0
        for i in range(0, len(train), cfg.BATCH_SIZE):
            idx = order[i:i + cfg.BATCH_SIZE]
            optimizer.zero_grad()
            pred = model(train.X[idx])
            loss = masked_mse(pred, y_train[idx], mask_train[idx])
            loss.backward()
            optimizer.step()
            n = mask_train[idx].sum().item()
            total, count = total + loss.item() * n, count + n
        val_mae = mae(val.y.numpy(), predict(model, val), val.mask.numpy())
        history["train_loss"].append(total / count)
        history["val_mae"].append(val_mae)

        if val_mae < best["val_mae"] - 1e-4:
            best = {"val_mae": val_mae, "state": copy.deepcopy(model.state_dict()),
                    "epoch": epoch}
        elif epoch - best["epoch"] >= cfg.PATIENCE:
            break

    model.load_state_dict(best["state"])
    log.info("%s seed %d : meilleure epoque %d/%d, MAE validation %.2f ug/m3",
             kind, seed, best["epoch"], epoch, best["val_mae"])
    return model, best, history


def save_checkpoint(path, model, kind, config, stations, edge_index, seed, best):
    f_mean, f_std = feature_scaling()
    t_mean, t_std = target_scaling()
    torch.save({
        "state_dict": model.state_dict(),
        "kind": kind, "config": config, "stations": stations,
        "features": cfg.FEATURES,
        "feature_mean": f_mean.tolist(), "feature_std": f_std.tolist(),
        "target_mean": t_mean, "target_std": t_std,
        "edge_index": edge_index, "hidden": cfg.HIDDEN, "dropout": cfg.DROPOUT,
        "seed": seed, "best_epoch": best["epoch"], "val_mae": best["val_mae"],
    }, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=cfg.CONFIGS, default="3st")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    stations, splits = load_all(args.config)
    edge_index = load_edge_index(stations)
    log.info("Configuration %s : %d stations, %d aretes orientees", args.config,
             len(stations), edge_index.shape[1])
    for name, split in splits.items():
        log.info("%s : %d heures, %d points valides", name, len(split),
                 int(split.mask.sum()))

    run_dir = cfg.RUNS / args.config
    run_dir.mkdir(parents=True, exist_ok=True)
    histories, summary = {}, {}
    for kind in cfg.MODEL_KINDS:
        runs = []
        for seed in args.seeds:
            start = time.time()
            model, best, history = train_one(kind, seed, splits, edge_index, len(stations))
            save_checkpoint(run_dir / f"{kind}_seed{seed}.pt", model, kind, args.config,
                            stations, edge_index, seed, best)
            histories[f"{kind}_seed{seed}"] = history
            runs.append({"seed": seed, "val_mae": best["val_mae"],
                         "best_epoch": best["epoch"], "seconds": round(time.time() - start, 1)})
        champion = min(runs, key=lambda r: r["val_mae"])
        shutil.copy(run_dir / f"{kind}_seed{champion['seed']}.pt",
                    cfg.MODELS / f"{kind}_{args.config}.pt")
        summary[kind] = {"parameters": count_parameters(model), "runs": runs,
                         "deployed_seed": champion["seed"]}
        log.info("%s : modele deploye = graine %d (MAE validation %.2f)", kind,
                 champion["seed"], champion["val_mae"])

    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    (cfg.RESULTS / f"training_{args.config}.json").write_text(
        json.dumps({"config": args.config, "stations": stations,
                    "hyperparameters": {"hidden": cfg.HIDDEN, "dropout": cfg.DROPOUT,
                                        "lr": cfg.LEARNING_RATE,
                                        "weight_decay": cfg.WEIGHT_DECAY,
                                        "batch_size": cfg.BATCH_SIZE,
                                        "max_epochs": cfg.MAX_EPOCHS,
                                        "patience": cfg.PATIENCE},
                    "summary": summary, "history": histories}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
