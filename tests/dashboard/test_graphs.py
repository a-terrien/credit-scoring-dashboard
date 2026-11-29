"""Tests of the dashboard graphs (figures + accessible text descriptions)."""
import pandas as pd
import plotly.graph_objects as go
import pytest

from credit_scoring.dashboard.graphs import (
    build_distribution,
    build_factors,
    build_gauge,
    build_importance,
    build_scatter,
)

# Two fake factors: one decreasing and one increasing the risk
FACTORS = [
    {"feature": "EXT_SOURCE_2", "label": "Score externe n°2", "value": 0.7, "contribution": -0.4,
     "effect": "diminue le risque"},
    {"feature": "CODE_GENDER", "label": "Genre", "value": 1.0, "contribution": 0.2,
     "effect": "augmente le risque"},
]


@pytest.fixture
def clients():
    """Four fake clients, two granted and two refused."""
    return pd.DataFrame({
        "client_id": [1, 2, 3, 4],
        "probability": [0.1, 0.3, 0.6, 0.8],
        "decision": ["accordé", "accordé", "refusé", "refusé"],
        "revenu_annuel": [100000, 150000, 200000, 250000],
    })


@pytest.mark.parametrize("proba, decision, mot", [(0.11, "accordé", "inférieure"), (0.7, "refusé", "supérieure")])
def test_jauge(proba, decision, mot):
    """The gauge shows the probability and its description states the decision."""
    fig, description = build_gauge(proba, 0.49, decision)
    assert isinstance(fig, go.Figure)
    assert fig.data[0].value == pytest.approx(proba * 100)
    assert mot in description and decision in description


def test_facteurs_pas_seulement_la_couleur():
    """WCAG 1.4.1: arrow in the label and hatched pattern in addition to colour."""
    fig, description = build_factors(FACTORS)
    bar = fig.data[0]
    assert list(bar.y) == ["↑ Genre", "↓ Score externe n°2"]  # most important on top
    assert list(bar.marker.pattern.shape) == ["/", ""]
    assert "Genre" in description and "Score externe n°2" in description


def test_distribution(clients):
    """The histogram description gives the client's value and percentile."""
    client = {"client_id": 2, "probability": 0.3, "revenu_annuel": 150000}
    fig, description = build_distribution(clients, client, "revenu_annuel", "Revenu annuel", "Clients")
    assert isinstance(fig, go.Figure)
    assert "Revenu annuel du client : 150 000" in description
    assert "25 %" in description  # 1 client out of 4 has a lower income


def test_distribution_valeur_manquante(clients):
    """A missing client value is stated in the description."""
    _, description = build_distribution(clients, {"revenu_annuel": None}, "revenu_annuel", "Revenu annuel", "Clients")
    assert "non renseignée" in description


def test_nuage_symboles_differents(clients):
    """The decision is encoded by colour AND by symbol (circle / cross)."""
    client = {"client_id": 3, "probability": 0.6, "revenu_annuel": 200000}
    fig, description = build_scatter(clients, client, "revenu_annuel", "Revenu annuel", 0.49)
    symbols = {trace.name: trace.marker.symbol for trace in fig.data}
    assert symbols["Crédit accordé"] != symbols["Crédit refusé"]
    assert symbols["Ce client"] == "star"
    assert "2 clients sont au-dessus du seuil" in description


def test_importance_globale():
    """Global importance bars carry the direction arrow."""
    importance = [{"feature": "EXT_SOURCE_2", "label": "Score externe n°2", "importance": 0.43,
                   "effect": "une valeur élevée diminue le risque"}]
    fig, description = build_importance(importance)
    assert list(fig.data[0].y) == ["↓ Score externe n°2"]
    assert "Score externe n°2" in description
