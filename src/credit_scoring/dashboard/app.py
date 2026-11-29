""""Prêt à dépenser" dashboard: understand and explain a credit decision.

Intended for client relationship managers. The dashboard holds no model: it calls
the scoring API (``API_BASE_URL`` environment variable) for every number it shows.
All on-screen texts are in French, the language of the users.

User journey (one section of the page each):
1. pick a client (search by identifier, filter on the decision);
2. read the decision and the default probability (gauge + explanatory sentence);
3. understand why (factors that increase / decrease the risk);
4. look at the client's information;
5. compare the client with all clients or with similar clients;
6. understand how the model works overall.

Run locally (from 02_LOCAL_PROJECT, with the API running):
    python -m credit_scoring.dashboard.app
"""
from __future__ import annotations

import os

import dash
import pandas as pd
import plotly.graph_objects as go
import requests
from dash import Input, Output, State, dash_table, dcc, html

from credit_scoring.dashboard.formatting import COMPARABLE, info_rows, percent
from credit_scoring.dashboard.graphs import (
    build_distribution,
    build_factors,
    build_gauge,
    build_importance,
    build_scatter,
)
from credit_scoring.dashboard.graphs._theme import ICONS, base_layout

# Configuration (overridable with environment variables on Render)
TITLE = "Prêt à dépenser – Comprendre une décision de crédit"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api")
API_TIMEOUT = float(os.getenv("API_TIMEOUT", "30"))  # seconds; the free Render API may be waking up
API_ERROR = ("L'API de scoring ne répond pas ({}). Vérifiez qu'elle est démarrée "
             "puis rechargez la page.")


# ----------------------------------------------------------------------------- API
def api_get(path: str, **params):
    """GET ``API_BASE_URL + path`` and return the decoded JSON (raises on HTTP errors)."""
    response = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=API_TIMEOUT)
    response.raise_for_status()
    return response.json()


def empty_figure(message: str = "Sélectionnez un client") -> go.Figure:
    """Blank placeholder figure with a centred message (before a client is chosen)."""
    fig = go.Figure()
    fig.update_layout(**base_layout(
        height=250, xaxis=dict(visible=False), yaxis=dict(visible=False),
        annotations=[dict(text=message, showarrow=False, font=dict(size=16))],
    ))
    return fig


# ----------------------------------------------------------------------------- layout
def graph_figure(graph_id: str, caption_id: str, title: str) -> html.Figure:
    """Graph plus a text caption describing it (accessible text alternative, WCAG 1.1.1)."""
    return html.Figure([
        dcc.Graph(id=graph_id, figure=empty_figure(), config={"displaylogo": False, "responsive": True}),
        html.Figcaption(id=caption_id, children=""),
    ], **{"aria-label": title})


def build_layout() -> html.Div:
    """Static structure of the page: a header, six numbered sections and a footer.

    The ``dcc.Store`` components keep the API answers in the browser so that each
    one is fetched only once; ``dcc.Interval`` triggers the first load right after
    the page is displayed.
    """
    return html.Div([
        dcc.Store(id="clients-store"),
        dcc.Store(id="model-store"),
        dcc.Store(id="client-store"),
        dcc.Interval(id="init", interval=300, n_intervals=0, max_intervals=1),

        html.Header([
            html.H1("Comprendre une décision de crédit"),
            html.P("Cet outil aide les chargés de relation client à expliquer, de façon transparente, "
                   "la décision d'octroi d'un crédit et à situer un client par rapport aux autres.",
                   className="intro"),
        ]),
        html.Div(id="alerte", className="alerte", role="alert"),  # error message, read by screen readers

        html.Main([
            html.Section([
                html.H2("1. Choisir un client"),
                html.Div(className="grille-2", children=[
                    html.Div(className="controle", children=[
                        html.Label("Identifiant du client", htmlFor="client-dd"),
                        dcc.Dropdown(id="client-dd", options=[], value=None, clearable=False, searchable=True,
                                     placeholder="Chargement des clients…"),
                        html.P("Tapez un identifiant pour le rechercher.", className="aide"),
                    ]),
                    html.Fieldset(className="controle", children=[
                        html.Legend("Afficher les clients", className="label"),
                        dcc.RadioItems(id="decision-filter", className="radio", value="tous", options=[
                            {"label": "Tous", "value": "tous"},
                            {"label": f"{ICONS['accordé']} Crédit accordé", "value": "accordé"},
                            {"label": f"{ICONS['refusé']} Crédit refusé", "value": "refusé"},
                        ]),
                        html.P(id="client-count", className="aide", **{"aria-live": "polite"}),
                    ]),
                ]),
            ]),

            html.Section([
                html.H2("2. Décision"),
                html.Div(className="grille-2", children=[
                    graph_figure("gauge", "gauge-desc", "Jauge de la probabilité de défaut"),
                    html.Div(id="decision-card", className="decision", **{"aria-live": "polite"}),
                ]),
            ]),

            html.Section([
                html.H2("3. Pourquoi cette décision ?"),
                html.P("Chaque barre indique l'influence d'une information sur le risque de ce client, "
                       "par rapport à un client moyen. Les barres orange hachurées (↑) augmentent le risque, "
                       "les barres bleues pleines (↓) le diminuent.", className="aide"),
                graph_figure("factors", "factors-desc", "Facteurs explicatifs de la décision"),
            ]),

            html.Section([
                html.H2("4. Informations du client"),
                dash_table.DataTable(
                    id="info-table", columns=[{"name": "Information", "id": "Information"},
                                              {"name": "Valeur", "id": "Valeur"}],
                    data=[], style_as_list_view=True,
                    style_cell={"fontFamily": "Arial, sans-serif", "fontSize": "1rem", "padding": "0.5rem",
                                "textAlign": "left", "color": "#1a1a1a"},
                    style_header={"fontWeight": "bold", "backgroundColor": "#eef1f5"},
                    style_data_conditional=[{"if": {"column_id": "Information"}, "fontWeight": "bold"}],
                ),
            ]),

            html.Section([
                html.H2("5. Comparer le client"),
                html.Div(className="grille-2", children=[
                    html.Div(className="controle", children=[
                        html.Label("Information à comparer", htmlFor="compare-var"),
                        dcc.Dropdown(id="compare-var", value="revenu_annuel", clearable=False,
                                     options=[{"label": v, "value": k} for k, v in COMPARABLE.items()]),
                    ]),
                    html.Fieldset(className="controle", children=[
                        html.Legend("Comparer avec", className="label"),
                        dcc.RadioItems(id="compare-group", className="radio", value="tous", options=[
                            {"label": "Tous les clients", "value": "tous"},
                            {"label": "Les 50 clients les plus similaires", "value": "similaires"},
                        ]),
                        html.P("Clients similaires : âge, revenu, montant et type de crédit les plus proches.",
                               className="aide"),
                    ]),
                ]),
                graph_figure("distribution", "distribution-desc", "Position du client dans le groupe"),
                html.H3("Probabilité de défaut des clients du groupe", style={"marginTop": "1.5rem"}),
                graph_figure("scatter", "scatter-desc", "Nuage de points des clients du groupe"),
            ]),

            html.Section([
                html.H2("6. Comment fonctionne le modèle ?"),
                html.Div(id="model-text"),
                graph_figure("importance", "importance-desc", "Importance globale des variables"),
            ]),
        ]),
        html.Footer(html.P("Prêt à dépenser – outil interne d'aide à la décision. "
                           "Les prédictions sont fournies par l'API de scoring.")),
    ])


# ----------------------------------------------------------------------------- application
def create_dash_app() -> dash.Dash:
    """Create the Dash application: page title, language, layout and callbacks."""
    app = dash.Dash(__name__, title=TITLE)
    # Declare the page language for screen readers (WCAG 3.1.1)
    app.index_string = app.index_string.replace("<html>", '<html lang="fr">')
    app.layout = build_layout()
    register_callbacks(app)
    return app


def register_callbacks(app: dash.Dash) -> None:
    """Wire the interactivity: each callback recomputes some outputs when its inputs change.

    Flow: page load -> client list + model card -> selected client -> client sections
    (decision, factors, information) and comparison graphs.
    """
    @app.callback(
        Output("clients-store", "data"), Output("model-store", "data"), Output("alerte", "children"),
        Input("init", "n_intervals"),
    )
    def load_data(_n):
        """Initial load, after the page is displayed so that start-up is not blocked by the API."""
        try:
            return api_get("/clients"), api_get("/model"), ""
        except requests.RequestException as exc:
            return [], None, API_ERROR.format(type(exc).__name__)

    @app.callback(
        Output("client-dd", "options"), Output("client-dd", "value"), Output("client-count", "children"),
        Input("clients-store", "data"), Input("decision-filter", "value"), State("client-dd", "value"),
    )
    def update_client_list(clients, decision, current):
        """Fill the client drop-down according to the decision filter; keep the current client if possible."""
        clients = clients or []
        if decision != "tous":
            clients = [c for c in clients if c["decision"] == decision]
        options = [{"label": f"{c['client_id']} – {ICONS[c['decision']]} {c['decision']} "
                             f"({percent(c['probability'])})", "value": c["client_id"]} for c in clients]
        ids = [o["value"] for o in options]
        value = current if current in ids else (ids[0] if ids else None)
        return options, value, f"{len(options)} client(s) affiché(s)."

    @app.callback(
        Output("client-store", "data"), Output("alerte", "children", allow_duplicate=True),
        Input("client-dd", "value"), prevent_initial_call=True,
    )
    def load_client(client_id):
        """Fetch the full record of the selected client from the API."""
        if client_id is None:
            return None, ""
        try:
            return api_get(f"/client/{client_id}", n_factors=10), ""
        except requests.RequestException as exc:
            return None, API_ERROR.format(type(exc).__name__)

    @app.callback(
        Output("gauge", "figure"), Output("gauge-desc", "children"), Output("decision-card", "children"),
        Output("decision-card", "className"), Output("factors", "figure"), Output("factors-desc", "children"),
        Output("info-table", "data"),
        Input("client-store", "data"),
    )
    def show_client(client):
        """Sections 2 to 4: gauge, decision card, explanatory factors and information table."""
        if not client:
            return empty_figure(), "", "", "decision", empty_figure(), "", []
        decision, proba, threshold = client["decision"], client["probability"], client["threshold"]
        gauge, gauge_desc = build_gauge(proba, threshold, decision)
        factors, factors_desc = build_factors(client["factors"])
        if decision == "accordé":
            explication = (f"Le risque de défaut estimé ({percent(proba)}) est inférieur au seuil de "
                           f"{percent(threshold)} fixé par Prêt à dépenser : le crédit peut être accordé.")
        else:
            explication = (f"Le risque de défaut estimé ({percent(proba)}) atteint ou dépasse le seuil de "
                           f"{percent(threshold)} fixé par Prêt à dépenser : le crédit est refusé.")
        card = [
            html.P(f"{ICONS[decision]} Crédit {decision}", className="verdict"),
            html.P(explication),
            html.P("Le seuil tient compte du fait qu'accorder un crédit à un client qui ne rembourse pas "
                   "coûte environ 10 fois plus cher que refuser un bon client.", className="aide"),
        ]
        # CSS class of the card: coloured border + icon
        css = "decision accorde" if decision == "accordé" else "decision refuse"
        return gauge, gauge_desc, card, css, factors, factors_desc, info_rows(client)

    @app.callback(
        Output("distribution", "figure"), Output("distribution-desc", "children"),
        Output("scatter", "figure"), Output("scatter-desc", "children"),
        Input("client-store", "data"), Input("compare-var", "value"), Input("compare-group", "value"),
        State("clients-store", "data"),
    )
    def show_comparison(client, variable, group, clients):
        """Section 5: position of the client among all clients or among the 50 most similar ones."""
        if not client or not clients:
            return empty_figure(), "", empty_figure(), ""
        df = pd.DataFrame(clients)
        if group == "similaires":
            df = df[df["client_id"].isin(client["similar_clients"])]
            group_name = "Clients similaires"
        else:
            group_name = "Clients"
        label = COMPARABLE[variable]
        dist, dist_desc = build_distribution(df, client, variable, label, group_name)
        # x axis of the scatter plot (the y axis is always the probability)
        x_var = "revenu_annuel" if variable == "probability" else variable
        scatter, scatter_desc = build_scatter(df, client, x_var, COMPARABLE[x_var], client["threshold"])
        return dist, dist_desc, scatter, scatter_desc

    @app.callback(
        Output("model-text", "children"), Output("importance", "figure"), Output("importance-desc", "children"),
        Input("model-store", "data"),
    )
    def show_model(model):
        """Section 6: how the model works (metrics in plain words + global importance)."""
        if not model:
            return "", empty_figure("Modèle indisponible"), ""
        m = model["test_metrics"]
        text = [
            html.P(f"Modèle : {model['model_name']}. Il estime la probabilité qu'un client ne rembourse pas "
                   f"son crédit à partir de {model['n_features']} informations (dossier, historique de crédits, "
                   f"remboursements passés…)."),
            html.Ul(className="metriques", children=[
                html.Li(f"Seuil de décision : {percent(model['threshold'])}"),
                html.Li(f"AUC (qualité de classement) : {m.get('auc', float('nan')):.2f}"),
                html.Li(f"Coût métier moyen par client : {m.get('business_cost', float('nan')):.2f}"),
            ]),
            html.P("Le graphique montre les informations qui pèsent le plus, pour tous les clients. "
                   "↑ (orange hachuré) : plus la valeur est élevée, plus le risque augmente ; "
                   "↓ (bleu plein) : plus la valeur est élevée, plus le risque diminue.",
                   className="aide"),
        ]
        fig, desc = build_importance(model["global_importance"])
        return text, fig, desc


# Entry points: Gunicorn in production (``credit_scoring.dashboard.app:server``) and local run
app = create_dash_app()
server = app.server

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "8050")), debug=True)
