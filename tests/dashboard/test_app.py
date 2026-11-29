"""Tests of the Dash application: page, accessibility and calls to the API.

Callbacks are triggered through Dash's Flask server (as the browser would do).
When needed the API is replaced by a fake answer (monkeypatch), so that the
dashboard is tested on its own.
"""
import pytest
import requests

from credit_scoring.dashboard import app as dashboard


@pytest.fixture
def flask_client():
    """Flask test client of the Dash server."""
    return dashboard.app.server.test_client()


def call_callback(flask_client, outputs, inputs, state=()):
    """Trigger a Dash callback by posting the same JSON request as the browser would."""
    deps = flask_client.get("/_dash-dependencies").get_json()
    first = outputs[0]
    key = next(d["output"] for d in deps if first in d["output"])
    body = {
        "output": key,
        "outputs": [{"id": o.split(".")[0], "property": o.split(".")[1]} for o in outputs],
        "inputs": [{"id": i, "property": p, "value": v} for i, p, v in inputs],
        "state": [{"id": i, "property": p, "value": v} for i, p, v in state],
        "changedPropIds": [f"{inputs[0][0]}.{inputs[0][1]}"],
    }
    response = flask_client.post("/_dash-update-component", json=body)
    assert response.status_code == 200, response.data[:500]
    return response.get_json()["response"]


def test_page_accessible(flask_client):
    """WCAG 2.4.2 (page title) and declared page language (3.1.1)."""
    html = flask_client.get("/").get_data(as_text=True)
    assert "<title>Prêt à dépenser – Comprendre une décision de crédit</title>" in html
    assert '<html lang="fr">' in html


def test_feuille_de_style(flask_client):
    """The stylesheet is served and uses relative sizes and a visible focus."""
    css = flask_client.get("/assets/style.css").get_data(as_text=True)
    assert "rem" in css and "outline" in css  # relative sizes + visible focus


def test_api_indisponible_affiche_une_alerte(flask_client, monkeypatch):
    """If the API is down, the page shows an alert instead of crashing."""
    def api_down(*_args, **_kwargs):
        raise requests.ConnectionError("API arrêtée")

    monkeypatch.setattr(dashboard, "api_get", api_down)
    response = call_callback(flask_client, ["clients-store.data", "model-store.data", "alerte.children"],
                             [("init", "n_intervals", 1)])
    assert "ne répond pas" in response["alerte"]["children"]
    assert response["clients-store"]["data"] == []


def test_filtre_des_clients(flask_client):
    """The decision filter updates the drop-down and the client count."""
    clients = [{"client_id": 1, "probability": 0.1, "decision": "accordé"},
               {"client_id": 2, "probability": 0.7, "decision": "refusé"}]
    response = call_callback(flask_client, ["client-dd.options", "client-dd.value", "client-count.children"],
                             [("clients-store", "data", clients), ("decision-filter", "value", "refusé")],
                             [("client-dd", "value", None)])
    assert response["client-dd"]["value"] == 2
    assert response["client-count"]["children"] == "1 client(s) affiché(s)."


def test_fiche_client_complete(flask_client, api_client, client_ids):
    """With a real record returned by the API: gauge, decision card, factors, table."""
    client = api_client.get(f"/api/client/{client_ids['refusé']}").json()
    outputs = ["gauge.figure", "gauge-desc.children", "decision-card.children", "decision-card.className",
               "factors.figure", "factors-desc.children", "info-table.data"]
    response = call_callback(flask_client, outputs, [("client-store", "data", client)])
    assert response["decision-card"]["className"] == "decision refuse"
    assert "le crédit est refusé" in response["gauge-desc"]["children"]
    assert len(response["info-table"]["data"]) == 15


@pytest.mark.parametrize("group", ["tous", "similaires"])
def test_comparaison(flask_client, api_client, client_ids, group):
    """The comparison works with all clients and with the 50 similar clients."""
    client = api_client.get(f"/api/client/{client_ids['accordé']}").json()
    clients = api_client.get("/api/clients").json()
    outputs = ["distribution.figure", "distribution-desc.children", "scatter.figure", "scatter-desc.children"]
    response = call_callback(flask_client, outputs,
                             [("client-store", "data", client), ("compare-var", "value", "age"),
                              ("compare-group", "value", group)],
                             [("clients-store", "data", clients)])
    attendu = "50 clients" if group == "similaires" else "1000 clients"
    assert attendu in response["distribution-desc"]["children"]
