"""Evaluation sur le jeu de TEST (jamais utilise pour entrainer ni pour choisir).

Usage : python -m gnn.evaluate --config 3st

Sorties :
  docs/results/metrics_<config>.json / .md   metriques et intervalles de confiance
  docs/figures/*_<config>.png                graphiques d'entrainement et de comparaison

Methode : les modeles et la persistance (PM2.5(t+1) prevu = PM2.5(t)) sont evalues
sur exactement les memes points de test (masque `valid`). MAE, RMSE et R2 sont
calcules en ug/m3 sur l'ensemble des points valides. La variabilite due a la graine
est donnee par la moyenne et l'ecart-type sur 5 graines ; la difference entre
modeles est accompagnee d'un intervalle de confiance bootstrap par blocs de jours.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gnn import config as cfg  # noqa: E402
from gnn.data import load_all, target_scaling  # noqa: E402
from gnn.inference import load_model  # noqa: E402
from gnn.metrics import all_metrics  # noqa: E402
from gnn.train import predict  # noqa: E402

LABELS = {"persistence": "Persistance", "mlp": "MLP (individuel)",
          "gcn": "GCN simple", "gcn_skip": "GCN + skip"}
# Palette Okabe-Ito : distinguable en cas de daltonisme.
COLORS = {"persistence": "#7F7F7F", "mlp": "#0072B2", "gcn": "#D55E00", "gcn_skip": "#009E73",
          "obs": "#222222"}
BOOTSTRAP = 2000


def style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 160, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4})


def persistence(split):
    mean, std = target_scaling()
    return split.X[:, :, 0].numpy() * std + mean


def block_bootstrap(errors_a, errors_b, mask, days, rng):
    """IC 95 % de MAE(a) - MAE(b) et RMSE(a) - RMSE(b), par reechantillonnage de jours."""
    labels, inverse = np.unique(days, return_inverse=True)
    m = mask.astype(float)
    cnt = np.bincount(inverse, (m).sum(1), len(labels))
    out = {}
    for name, fn in (("MAE", np.abs), ("RMSE", np.square)):
        sa = np.bincount(inverse, (fn(errors_a) * m).sum(1), len(labels))
        sb = np.bincount(inverse, (fn(errors_b) * m).sum(1), len(labels))
        diffs = []
        for _ in range(BOOTSTRAP):
            idx = rng.integers(0, len(labels), len(labels))
            n = cnt[idx].sum()
            a, b = sa[idx].sum() / n, sb[idx].sum() / n
            diffs.append(a - b if name == "MAE" else np.sqrt(a) - np.sqrt(b))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out[name] = {"mean_diff": float(np.mean(diffs)), "ci95": [float(lo), float(hi)]}
    return out


def evaluate(config):
    stations, splits = load_all(config)
    test = splits["test"]
    y, mask = test.y.numpy(), test.mask.numpy()
    kinds = [k for k in cfg.MODEL_KINDS if (cfg.RUNS / config / f"{k}_seed{cfg.SEEDS[0]}.pt").exists()]

    seed_preds = {k: {} for k in kinds}
    for kind in kinds:
        for path in sorted((cfg.RUNS / config).glob(f"{kind}_seed*.pt")):
            model, meta = load_model(path)
            seed_preds[kind][meta["seed"]] = predict(model, test)

    deployed = {k: predict(load_model(cfg.MODELS / f"{k}_{config}.pt")[0], test) for k in kinds}
    deployed["persistence"] = persistence(test)

    result = {"config": config, "stations": stations, "test_hours": len(test),
              "test_points": int(mask.sum()),
              "period": [str(test.times[0]), str(test.times[-1])], "models": {}}
    result["models"]["persistence"] = {"deployed": all_metrics(y, deployed["persistence"], mask)}
    for kind in kinds:
        per_seed = {s: all_metrics(y, p, mask) for s, p in seed_preds[kind].items()}
        agg = {m: {"mean": float(np.mean([v[m] for v in per_seed.values()])),
                   "std": float(np.std([v[m] for v in per_seed.values()], ddof=1))}
               for m in ("MAE", "RMSE", "R2")}
        result["models"][kind] = {"per_seed": {str(s): v for s, v in per_seed.items()},
                                  "mean_std": agg,
                                  "deployed": all_metrics(y, deployed[kind], mask)}

    result["per_station"] = {
        name: {"n": int(mask[:, i].sum()),
               **{k: all_metrics(y[:, i], p[:, i], mask[:, i]) for k, p in deployed.items()}}
        for i, name in enumerate(stations)}

    days = test.times.astype("datetime64[D]")
    rng = np.random.default_rng(0)
    pairs = [("mlp", "persistence"), ("gcn", "mlp"), ("gcn_skip", "mlp"), ("gcn_skip", "gcn")]
    result["paired_differences"] = {}
    for a, b in pairs:
        if a in deployed and b in deployed:
            result["paired_differences"][f"{a} - {b}"] = block_bootstrap(
                deployed[a] - y, deployed[b] - y, mask, days, rng)

    return stations, test, y, mask, kinds, seed_preds, deployed, result


def table_markdown(result):
    lines = [f"Test : {result['test_points']} points valides, {result['period'][0][:10]} -> "
             f"{result['period'][1][:10]}  ({len(result['stations'])} stations)", "",
             "| Modele | MAE (ug/m3) | RMSE (ug/m3) | R2 |", "|---|---|---|---|"]
    p = result["models"]["persistence"]["deployed"]
    lines.append(f"| {LABELS['persistence']} | {p['MAE']:.2f} | {p['RMSE']:.2f} | {p['R2']:.3f} |")
    for kind, r in result["models"].items():
        if kind == "persistence":
            continue
        a = r["mean_std"]
        lines.append(f"| {LABELS[kind]} | {a['MAE']['mean']:.2f} ± {a['MAE']['std']:.2f} | "
                     f"{a['RMSE']['mean']:.2f} ± {a['RMSE']['std']:.2f} | "
                     f"{a['R2']['mean']:.3f} ± {a['R2']['std']:.3f} |")
    lines += ["", "Moyenne ± ecart-type sur 5 graines (persistance : deterministe).", "",
              "Differences entre modeles deployes (IC 95 % bootstrap par jours ; "
              "negatif = le premier est meilleur) :", "",
              "| Comparaison | Δ MAE (ug/m3) | IC 95 % | Δ RMSE (ug/m3) | IC 95 % |", "|---|---|---|---|---|"]
    for name, d in result["paired_differences"].items():
        lines.append(f"| {name} | {d['MAE']['mean_diff']:+.2f} | [{d['MAE']['ci95'][0]:+.2f}, "
                     f"{d['MAE']['ci95'][1]:+.2f}] | {d['RMSE']['mean_diff']:+.2f} | "
                     f"[{d['RMSE']['ci95'][0]:+.2f}, {d['RMSE']['ci95'][1]:+.2f}] |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- figures
def fig_training(config, kinds):
    hist = json.load(open(cfg.RESULTS / f"training_{config}.json", encoding="utf-8"))
    deployed = {k: hist["summary"][k]["deployed_seed"] for k in kinds}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title, ylabel in (
            (axes[0], "train_loss", "Perte d'entrainement", "MSE (PM2.5 standardise)"),
            (axes[1], "val_mae", "Erreur de validation", "MAE (ug/m3)")):
        for kind in kinds:
            for seed in cfg.SEEDS:
                h = hist["history"].get(f"{kind}_seed{seed}")
                if h is None:
                    continue
                strong = seed == deployed[kind]
                ax.plot(range(1, len(h[key]) + 1), h[key], color=COLORS[kind],
                        alpha=1.0 if strong else 0.25, lw=1.8 if strong else 0.9,
                        label=LABELS[kind] if strong else None)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel("Epoque")
        ax.set_ylabel(ylabel)
    axes[0].legend()
    fig.suptitle(f"Entrainement ({config}) : trait epais = graine deployee, traits clairs = autres graines",
                 fontsize=9.5, y=1.0, x=0.01, ha="left", color="#555")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / f"training_curves_{config}.png", bbox_inches="tight")
    plt.close(fig)


def fig_comparison(config, result, kinds):
    order = ["persistence"] + kinds
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, metric, ylabel in zip(axes, ("MAE", "RMSE", "R2"),
                                  ("MAE (ug/m3)", "RMSE (ug/m3)", "R2")):
        vals, errs = [], []
        for k in order:
            r = result["models"][k]
            if k == "persistence":
                vals.append(r["deployed"][metric]); errs.append(0)
            else:
                vals.append(r["mean_std"][metric]["mean"]); errs.append(r["mean_std"][metric]["std"])
        x = np.arange(len(order))
        ax.bar(x, vals, yerr=errs, color=[COLORS[k] for k in order], width=0.62,
               error_kw={"lw": 1, "capsize": 3, "ecolor": "#333"})
        for xi, v in zip(x, vals):
            ax.text(xi, v, f"{v:.3f}" if metric == "R2" else f"{v:.1f}", ha="center",
                    va="bottom", fontsize=8.5, color="#333")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[k].replace(" (", "\n(") for k in order], fontsize=8)
        ax.set_title(metric, loc="left", fontsize=10.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        if metric == "R2":
            lo = min(vals) - 0.03
            ax.set_ylim(max(lo, 0), 1.0)
            ax.set_title("R2 (axe tronque)", loc="left", fontsize=10.5)
    fig.suptitle(f"Comparaison sur le jeu de test ({config}) - moyenne ± ecart-type sur 5 graines",
                 fontsize=9.5, y=1.0, x=0.01, ha="left", color="#555")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / f"metrics_comparison_{config}.png", bbox_inches="tight")
    plt.close(fig)


def fig_per_station(config, result, kinds):
    names = result["stations"]
    order = ["persistence"] + kinds
    x = np.arange(len(names))
    w = 0.8 / len(order)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(names) + 3), 3.8))
    for j, k in enumerate(order):
        ax.bar(x + (j - (len(order) - 1) / 2) * w,
               [result["per_station"][n][k]["MAE"] for n in names], width=w * 0.92,
               color=COLORS[k], label=LABELS[k])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30 if len(names) > 3 else 0, ha="right" if len(names) > 3 else "center")
    ax.set_ylabel("MAE test (ug/m3)")
    ax.set_title(f"Erreur par station ({config}, modeles deployes)", loc="left", fontsize=10.5)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(order), loc="upper center", bbox_to_anchor=(0.5, -0.22 if len(names) > 3 else -0.1))
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / f"per_station_mae_{config}.png", bbox_inches="tight")
    plt.close(fig)


def fig_scatter(config, y, mask, deployed, kinds):
    ks = ["persistence"] + kinds
    fig, axes = plt.subplots(1, len(ks), figsize=(3.3 * len(ks), 3.6), sharex=True, sharey=True)
    top = float(np.percentile(y[mask], 99.9))
    for ax, k in zip(axes, ks):
        ax.hexbin(y[mask], deployed[k][mask], gridsize=45, bins="log", mincnt=1,
                  cmap="Blues", extent=(0, top, 0, top))
        ax.plot([0, top], [0, top], color="#222", lw=0.9, ls="--")
        ax.set_title(LABELS[k], loc="left", fontsize=10)
        ax.set_xlabel("PM2.5 observe a t+1 (ug/m3)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("PM2.5 predit (ug/m3)")
    fig.suptitle(f"Predit vs observe, jeu de test ({config}) - densite (echelle log), pointille = y = x",
                 fontsize=9.5, y=1.0, x=0.01, ha="left", color="#555")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES / f"pred_vs_obs_{config}.png", bbox_inches="tight")
    plt.close(fig)


def fig_timeseries(config, stations, test, y, mask, deployed, kinds):
    """Fenetre de 7 jours centree sur l'heure la plus polluee du test (1re station)."""
    pick = [s for s in ("Aotizhongxin", "Changping", "Dingling") if s in stations]
    centre = int(np.nanargmax(np.where(mask[:, 0], y[:, 0], -1)))
    lo = max(0, centre - 84)
    hi = min(len(test), lo + 168)
    t = pd.to_datetime(test.times[lo:hi]) + pd.Timedelta(hours=1)
    fig, axes = plt.subplots(len(pick), 1, figsize=(10, 2.6 * len(pick)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, pick):
        i = stations.index(name)
        obs = np.where(mask[lo:hi, i], y[lo:hi, i], np.nan)
        ax.plot(t, obs, color=COLORS["obs"], lw=1.8, label="Observe")
        for k in ["persistence"] + kinds:
            ax.plot(t, deployed[k][lo:hi, i], color=COLORS[k], lw=1.0,
                    ls=":" if k == "persistence" else "-", label=LABELS[k])
        ax.set_ylabel("PM2.5 (ug/m3)")
        ax.set_title(name, loc="left", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"Predictions a t+1 sur 7 jours de test ({config}) - episode le plus pollue",
                 fontsize=9.5, y=1.0, x=0.01, ha="left", color="#555")
    fig.tight_layout()
    fig.legend(handles, labels, ncol=5, fontsize=8, loc="lower center",
               bbox_to_anchor=(0.5, -0.04))
    fig.savefig(cfg.FIGURES / f"timeseries_{config}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", choices=cfg.CONFIGS, default="3st")
    args = parser.parse_args()
    style()
    cfg.FIGURES.mkdir(parents=True, exist_ok=True)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)

    stations, test, y, mask, kinds, _, deployed, result = evaluate(args.config)
    (cfg.RESULTS / f"metrics_{args.config}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = table_markdown(result)
    (cfg.RESULTS / f"metrics_{args.config}.md").write_text(md, encoding="utf-8")
    print(md)

    fig_training(args.config, kinds)
    fig_comparison(args.config, result, kinds)
    fig_per_station(args.config, result, kinds)
    fig_scatter(args.config, y, mask, deployed, kinds)
    fig_timeseries(args.config, stations, test, y, mask, deployed, kinds)


if __name__ == "__main__":
    main()
