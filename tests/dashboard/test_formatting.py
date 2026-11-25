"""Tests de la mise en forme des informations client."""
import math

from credit_scoring.dashboard.formatting import (
    INFO_FIELDS,
    MISSING,
    format_number,
    format_value,
    info_rows,
    percent,
)


def test_nombres_avec_espaces():
    assert format_number(135000.0) == "135 000"
    assert format_number(41.6, "ans") == "42 ans"


def test_valeurs_manquantes():
    assert format_number(None) == MISSING
    assert format_number(math.nan) == MISSING
    assert format_value("profession", None) == MISSING


def test_traductions():
    assert format_value("situation_familiale", "Married") == "Marié(e)"
    assert format_value("profession", "Managers") == "Cadre"
    assert format_value("profession", "Valeur inconnue") == "Valeur inconnue"


def test_pourcentage():
    assert percent(0.494) == "49 %"


def test_tableau_complet():
    rows = info_rows({"genre": "Femme", "age": 41.4, "revenu_annuel": 135000.0})
    assert len(rows) == len(INFO_FIELDS)
    as_dict = {r["Information"]: r["Valeur"] for r in rows}
    assert as_dict["Âge"] == "41 ans"
    assert as_dict["Revenu annuel"] == "135 000"
    assert as_dict["Profession"] == MISSING
