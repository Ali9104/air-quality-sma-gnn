"""Pretraitement Beijing Multi-Site Air Quality.
Usage (racine du depot) : python preprocessing/preprocess.py
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

# Ordre officiel des stations, reutilise par build_graph.py
STATIONS = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan",
            "Gucheng", "Huairou", "Nongzhanguan", "Shunyi", "Tiantan",
            "Wanliu", "Wanshouxigong"]
FEATURES = ["PM2.5", "PM10", "TEMP", "HUM"]  # ordre des agents JADE
SOURCE = ["PM2.5", "PM10", "TEMP", "DEWP"]
BOUNDS = {"PM2.5": (0, 1000), "PM10": (0, 1000), "TEMP": (-40, 50), "DEWP": (-50, 35)}
MAX_GAP = 3
log = logging.getLogger("preprocess")


def require(condition, message):
    if not condition:
        log.error(message)
        raise SystemExit(1)


def load():
    files = sorted(RAW.rglob("PRSA_Data_*.csv"))
    require(len(files) == 12, f"12 CSV attendus dans {RAW}, trouves : {len(files)}")
    frames = []
    for f in files:
        try:
            frame = pd.read_csv(f)
        except Exception:
            log.exception("Lecture impossible : %s", f)
            raise
        missing = {"year", "month", "day", "hour", "station", *SOURCE} - set(frame.columns)
        require(not missing, f"{f.name} : colonnes absentes {missing}")
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    found = set(df["station"].dropna().unique())
    require(found == set(STATIONS),
            f"Stations incorrectes. Absentes : {set(STATIONS) - found} | "
            f"inconnues : {found - set(STATIONS)}")
    return df


def clean(df, report):
    df["timestamp"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    report["raw_rows"] = len(df)
    df = df.drop_duplicates(["station", "timestamp"])
    report["duplicates_removed"] = report["raw_rows"] - len(df)

    hours = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    grid = pd.MultiIndex.from_product([hours, STATIONS], names=["timestamp", "station"])
    df = df.set_index(["timestamp", "station"])[SOURCE].reindex(grid)
    missing_raw = df.isna().sum()

    # Valeurs physiquement impossibles -> manquantes (les vrais pics restent)
    outliers = {}
    for col, (low, high) in BOUNDS.items():
        bad = df[col].notna() & ~df[col].between(low, high)
        outliers[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    bad = df["DEWP"] > df["TEMP"] + 0.5
    outliers["DEWP_above_TEMP"] = int(bad.sum())
    df.loc[bad, "DEWP"] = np.nan

    measured = df["PM2.5"].copy()  # pour la cible : jamais de valeur remplie
    before = df.isna()
    df = df.groupby(level="station").ffill(limit=MAX_GAP)  # passe uniquement
    flags = before & df.notna()
    remaining = df.isna()

    report["variables"] = {
        c: {"missing_raw": int(missing_raw[c]), "imputed": int(flags[c].sum()),
            "still_missing": int(remaining[c].sum())} for c in SOURCE}
    report["outliers_removed"] = outliers
    report["missing_by_station"] = remaining.groupby(level="station").sum().to_dict("index")
    report["pm25_above_500_kept"] = int((df["PM2.5"] > 500).sum())

    for col in SOURCE:
        df[f"imputed_{col}"] = flags[col].astype(int)
    t, td = df["TEMP"], df["DEWP"]
    rh = 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))
    df["HUM"] = rh.clip(0, 100).round(2)
    df["complete"] = df[FEATURES].notna().all(axis=1).astype(int)
    return df, measured


def make_dataset(df, measured, report):
    data = df[FEATURES].copy()
    data["target_PM2.5"] = measured.groupby(level="station").shift(-1)
    # valid = 1 : entrees completes ET cible mesuree
    data["valid"] = data.notna().all(axis=1).astype(int)

    times = data.index.get_level_values("timestamp")
    hours = times.unique()
    n = len(hours)
    cuts = [0, int(n * 0.70), int(n * 0.85), n]
    splits = {}
    for i, name in enumerate(["train", "validation", "test"]):
        block = hours[cuts[i]:cuts[i + 1]][:-1]  # cible dans le meme bloc
        part = data[times.isin(block)]
        # On ne supprime que les heures sans AUCUNE station exploitable
        usable = part.groupby(level="timestamp")["valid"].transform("max") == 1
        splits[name] = part[usable].copy()
        report[name] = {
            "hours_kept": len(splits[name]) // len(STATIONS),
            "hours_removed": int((~usable).sum()) // len(STATIONS),
            "valid_rows": int(splits[name]["valid"].sum()),
            "masked_rows": int((splits[name]["valid"] == 0).sum())}

    train = splits["train"][splits["train"]["valid"] == 1]
    require(len(train) > 0, "Aucune ligne exploitable dans le train")
    mean = train[FEATURES].mean()
    std = train[FEATURES].std(ddof=0)
    for col in std[std < 1e-8].index:
        log.warning("Ecart-type nul pour %s : remplace par 1", col)
        std[col] = 1.0

    for name, part in splits.items():
        # 0 apres normalisation = moyenne du train ; ignore grace a valid
        part[FEATURES] = ((part[FEATURES] - mean) / std).fillna(0.0)
        part["target_PM2.5"] = part["target_PM2.5"].fillna(0.0)
        splits[name] = part

    params = {"method": "z-score", "fitted_on": "train", "features": FEATURES,
              "stations": STATIONS, "mean": mean.to_dict(), "std": std.to_dict(),
              "target": "PM2.5 a t+1 en ug/m3, non normalisee",
              "mask_column": "valid"}
    return splits, params


def validate(clean_df, splits):
    """Controle des sorties avant ecriture (contrat JADE et GNN)."""
    ok = clean_df[clean_df["complete"] == 1]
    require(np.isfinite(ok[FEATURES].to_numpy()).all(), "JADE : valeur non finie")
    require((ok[["PM2.5", "PM10"]] >= 0).all().all(), "JADE : PM negatif")
    require(ok["HUM"].between(0, 100).all(), "JADE : humidite hors 0-100")
    previous_end = None
    for name, part in splits.items():
        require(len(part) > 0, f"{name} vide")
        require(len(part) % len(STATIONS) == 0, f"{name} : heure incomplete")
        order = part.index.get_level_values("station").to_numpy().reshape(-1, len(STATIONS))
        require((order == np.array(STATIONS)).all(), f"{name} : ordre des stations")
        require(np.isfinite(part.to_numpy(dtype=float)).all(), f"{name} : NaN ou infini")
        times = part.index.get_level_values("timestamp")
        require(previous_end is None or times.min() > previous_end, f"{name} : chevauchement")
        previous_end = times.max()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(OUT / "preprocess.log", mode="w", encoding="utf-8")])
    report = {}
    df, measured = clean(load(), report)
    splits, params = make_dataset(df, measured, report)
    validate(df, splits)

    columns = FEATURES + [f"imputed_{c}" for c in SOURCE] + ["complete"]
    df[columns].to_csv(OUT / "air_quality_clean.csv")
    for name, part in splits.items():
        part.to_csv(OUT / f"{name}.csv")
        log.info("%s : %s", name, report[name])
    for filename, content in [("normalization.json", params), ("quality_report.json", report)]:
        (OUT / filename).write_text(json.dumps(content, indent=2), encoding="utf-8")
    log.info("Termine. Observations brutes : %d", report["raw_rows"])


if __name__ == "__main__":
    main()