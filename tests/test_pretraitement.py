"""Tests des règles du prétraitement (preprocessing/pretraitement.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))

import pretraitement as pp  # noqa: E402


def grille(heures=48, valeur=50.0):
    """Petite grille synthétique (heures x 12 stations) au format de aligner()."""
    temps = pd.date_range("2016-01-01", periods=heures, freq="h")
    index = pd.MultiIndex.from_product([temps, pp.STATIONS], names=["timestamp", "station"])
    df = pd.DataFrame({c: valeur for c in pp.MESURES}, index=index)
    df["TEMP"], df["DEWP"], df["PRES"], df["RAIN"], df["WSPM"] = 5.0, -5.0, 1015.0, 0.0, 2.0
    rng = np.random.default_rng(0)
    for col in pp.POLLUANTS:  # valeurs variables : pas de faux « capteur bloqué »
        df[col] = valeur + rng.normal(0, 5, len(df)).round(1)
    df["wd"] = "N"
    return df


def test_classes_hj633_seuils_inclus():
    assert pp.classe([0, 35, 35.1, 75, 115, 150, 250, 251]).tolist() == [0, 0, 1, 1, 2, 3, 4, 5]
    assert np.isnan(pp.classe([np.nan])[0])


def test_valeur_hors_bornes_devient_manquante():
    df = grille()
    df.iloc[0, df.columns.get_loc("O3")] = 1050.0
    propre = pp.nettoyer(df, planchers={c: 0.0 for c in pp.BLOCAGE_VARIABLES})
    assert np.isnan(propre.iloc[0]["O3"])


def test_capteur_bloque_24h_detecte_mais_pas_23h():
    df = grille(heures=60)
    station = df.index.get_level_values("station")
    bloque = df.index[station == "Dongsi"][:24]
    presque = df.index[station == "Tiantan"][:23]
    df.loc[bloque, "PM2.5"] = 80.0
    df.loc[presque, "PM2.5"] = 80.0
    propre = pp.nettoyer(df, planchers={c: 10.0 for c in pp.BLOCAGE_VARIABLES})
    assert propre.loc[bloque, "PM2.5"].isna().all()
    assert propre.loc[presque, "PM2.5"].notna().all()


def test_imputation_sans_valeur_future():
    df = grille()
    station = df.index.get_level_values("station")
    lignes = df.index[station == "Dongsi"]
    df.loc[lignes[10:20], "PM2.5"] = np.nan     # trou de 10 h
    df.loc[lignes[20], "PM2.5"] = 999.0          # valeur future très différente
    df.loc[df.index[station != "Dongsi"], "PM2.5"] = 40.0
    params = pp.ajuster(df)
    _, pm25 = pp.transformer(df, params)
    comble = pm25.loc[lignes[10:20]]
    assert (comble.iloc[:3] == df.loc[lignes[9], "PM2.5"]).all()   # report 3 h
    assert (comble.iloc[3:] == 40.0).all()                          # puis voisines, même heure
    assert not (comble == 999.0).any()


def test_parties_chronologiques_sans_chevauchement():
    parts = pp.bornes_decoupage(35064)
    precedent = -1
    for debut, fin in parts.values():
        idx = pp.indices_echantillons(debut, fin)
        assert idx.min() - (pp.FENETRE - 1) >= debut          # fenêtre dans la partie
        assert idx.max() + pp.HORIZON < fin                   # cible dans la partie
        assert idx.min() > precedent
        precedent = idx.max() + pp.HORIZON


def test_transformation_en_ligne_identique_au_hors_ligne():
    """L'API transforme une fenêtre récente : le résultat doit égaler le calcul sur tout l'historique."""
    df = grille(heures=72)
    params = pp.ajuster(df)
    complet, _ = pp.transformer(df, params)
    heures = df.index.get_level_values("timestamp").unique()
    recent = df[df.index.get_level_values("timestamp") >= heures[-pp.FENETRE]]
    partiel, _ = pp.transformer(recent, params)
    np.testing.assert_allclose(partiel.to_numpy(), complet.loc[recent.index].to_numpy(), rtol=1e-5)


@pytest.mark.skipif(not (pp.OUT / "meta.json").exists(), reason="pretraitement.py non exécuté")
def test_normalisation_ajustee_sur_le_train_seul():
    arrays, meta = pp.charger_donnees()
    debut, fin = meta["decoupage"]["train"]["heures"]
    pm25 = arrays["X"][debut:fin, :, meta["features"].index("PM2.5")]
    assert abs(pm25.mean()) < 0.05 and abs(pm25.std() - 1) < 0.05
    test = arrays["X"][slice(*meta["decoupage"]["test"]["heures"]), :, 0]
    assert abs(test.mean()) > 0.01  # le test n'a pas servi à centrer les données
