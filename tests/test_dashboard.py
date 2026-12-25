"""Tests du tableau de bord : lecture des journaux et rendu sans erreur."""
import json
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "dashboard"))

import outils  # noqa: E402


def test_lire_fin_renvoie_les_dernieres_lignes(tmp_path):
    f = tmp_path / "messages.jsonl"
    f.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(20000)), encoding="utf-8")
    assert [m["i"] for m in outils.lire_fin(f, 5)] == [19995, 19996, 19997, 19998, 19999]
    assert len(outils.lire_fin(f, 3000)) == 3000


def test_lire_fin_ignore_une_ligne_en_cours_d_ecriture(tmp_path):
    f = tmp_path / "messages.jsonl"
    f.write_text('{"i": 1}\n{"i": 2}\n{"i": 3, "cont', encoding="utf-8")
    assert [m["i"] for m in outils.lire_fin(f, 10)] == [1, 2]


def test_lire_fin_fichier_absent(tmp_path):
    assert outils.lire_fin(tmp_path / "absent.jsonl", 10) == []


def test_tableau_de_bord_sans_api(monkeypatch):
    """Sans API, l'application s'affiche et explique comment la lancer."""
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")      # port fermé
    at = testing.AppTest.from_file(str(RACINE / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any("API injoignable" in e.value for e in at.error)
    assert any("Simulation" in i.value for i in at.info)
