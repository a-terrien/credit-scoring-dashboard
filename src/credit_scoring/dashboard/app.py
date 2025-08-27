from __future__ import annotations
import os
import requests
import pandas as pd
import dash
from dash import html, dcc, Input, Output, State, dash_table

from credit_scoring.dashboard.graphs import (
    build_gauge,
    build_bar_facteurs,
    build_scatter,
)

# -------------------------------------------------
# Config
# -------------------------------------------------
TITLE = "Outil de scoring crédit – Démo"

# Sur Render, définis API_BASE_URL = https://<ton-api>.onrender.com/api
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api")
API_TIMEOUT = float(os.getenv("API_TIMEOUT", "20"))  # seconds


# -------------------------------------------------
# Appels API
# -------------------------------------------------
def fetch_clients_df(risque: str = "tous") -> pd.DataFrame:
    """Récupère la liste des clients sous forme de DataFrame."""
    resp = requests.get(f"{API_BASE_URL}/clients", timeout=API_TIMEOUT)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())

    if risque != "tous":

        def niveau(s: int) -> str:
            if s >= 750:
                return "faible"
            if s >= 650:
                return "moyen"
            return "eleve"

        df = df[df["Score"].apply(lambda s: niveau(s) == risque)]
    return df


def fetch_client(cid: str) -> dict:
    """Récupère le détail d’un client."""
    resp = requests.get(f"{API_BASE_URL}/client/{cid}", timeout=API_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# -------------------------------------------------
# Dash app
# -------------------------------------------------
def create_dash_app() -> dash.Dash:
    app = dash.Dash(__name__, title=TITLE)

    # Layout initial (pas d’appel API au moment de l’import
    # — évite les timeouts au cold start)
    app.layout = html.Div(
        [
            html.H1(TITLE, style={"fontSize": "28px"}),
            # Déclenche un bootstrap une fois après le rendu de la page
            dcc.Interval(id="init", interval=300,
                         n_intervals=0, max_intervals=1),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1fr",
                    "gap": "12px",
                    "alignItems": "end",
                    "marginBottom": "16px",
                },
                children=[
                    html.Div(
                        [
                            html.Label("Client", htmlFor="client-dd"),
                            dcc.Dropdown(
                                id="client-dd",
                                options=[],
                                value=None,
                                clearable=False,
                                placeholder="Chargement des clients…",
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label("Filtrer par risque",
                                       htmlFor="risque-radio"),
                            dcc.RadioItems(
                                id="risque-radio",
                                options=[
                                    {"label": "Tous",
                                     "value": "tous"},
                                    {"label": "Risque faible",
                                     "value": "faible"},
                                    {"label": "Risque moyen",
                                     "value": "moyen"},
                                    {"label": "Risque élevé",
                                     "value": "eleve"},
                                ],
                                value="tous",
                                inline=True,
                            ),
                        ]
                    ),
                ],
            ),
            html.Div(
                style={
                    "display": "grid",
                    "gridTemplateColumns": "1fr 1fr",
                    "gap": "16px",
                },
                children=[
                    html.Div(
                        [
                            html.H2("Score crédit (jauge)"),
                            dcc.Graph(
                                id="gauge",
                                config={"displaylogo": False,
                                        "responsive": True},
                                style={"height": "380px"},
                            ),
                            html.Div(id="gauge-desc", role="note"),
                        ]
                    ),
                    html.Div(
                        [
                            html.H2("Facteurs"),
                            dcc.Graph(
                                id="bar-facteurs",
                                config={"displaylogo": False,
                                        "responsive": True},
                                style={"height": "380px"},
                            ),
                            html.Div(id="facteurs-desc", role="note"),
                        ]
                    ),
                ],
            ),
            html.H2("Comparaison des clients"),
            dcc.Graph(
                id="scatter-comparaison",
                config={"displaylogo": False, "responsive": True},
                style={"height": "360px"},
            ),
            html.H2("Détails du client sélectionné"),
            dash_table.DataTable(id="table-client", page_size=5),
        ]
    )

    # -------- Bootstrap : peupler le dropdown une fois la page montée --------
    @app.callback(
        Output("client-dd", "options"),
        Output("client-dd", "value"),
        Input("init", "n_intervals"),
        State("risque-radio", "value"),
        prevent_initial_call=True,
    )
    def bootstrap(_n, filtre_risque):
        try:
            df = fetch_clients_df(filtre_risque)
        except Exception:
            # API encore froide / indispo → laisser vide
            return [], None

        options = [
            {"label": f"{r['Client']} ({r['ID']})", "value": r["ID"]}
            for r in df.to_dict("records")
        ]
        value = options[0]["value"] if options else None
        return options, value

    # -------- Callback principal : graphiques + tableau --------
    @app.callback(
        Output("gauge", "figure"),
        Output("bar-facteurs", "figure"),
        Output("scatter-comparaison", "figure"),
        Output("table-client", "data"),
        Output("table-client", "columns"),
        Output("gauge-desc", "children"),
        Output("facteurs-desc", "children"),
        Input("client-dd", "value"),
        Input("risque-radio", "value"),
    )
    def update_dashboard(client_id, filtre_risque):
        if client_id is None:
            return {}, {}, {}, [], [], "", ""

        try:
            current = fetch_client(client_id)
            dff = fetch_clients_df(filtre_risque)
        except Exception:
            return {}, {}, {}, [], [], "API indisponible", "API indisponible"

        # Graphiques
        gauge = build_gauge(current["score"])
        bar = build_bar_facteurs(current["features"])
        scatter = build_scatter(dff, client_id)

        # Tableau (ligne du client sélectionné)
        row = dff[dff["ID"] == client_id]
        columns = [{"name": col, "id": col} for col in row.columns]
        data = row.to_dict("records")

        # Descriptions textuelles (accessibilité)
        niv = (
            "faible"
            if current["score"] >= 750
            else ("moyen" if current["score"] >= 650 else "élevé")
        )
        desc_gauge = (
            f"Score de crédit : {current['score']} (risque {niv}). "
            "Zones : 300-650 élevé, 650-750 moyen, 750-900 faible."
        )
        feats = current["features"]
        top_pos = sorted(
            [(k, v) for k, v in feats.items() if v > 0], key=lambda x: -x[1]
        )[:2]
        top_neg = sorted(
            [(k, v) for k, v in feats.items() if v < 0], key=lambda x: x[1]
        )[:2]
        desc_facteurs = (
            "Principaux facteurs favorables : "
            + ", ".join([f"{k} ({v:+} pts)" for k, v in top_pos])
            + ". "
            "Principaux facteurs défavorables : "
            + ", ".join([f"{k} ({v:+} pts)" for k, v in top_neg])
            + "."
        )

        return gauge, bar, scatter, data, columns, desc_gauge, desc_facteurs

    return app


# Entrées pour Gunicorn / exécution locale
app = create_dash_app()
server = app.server

if __name__ == "__main__":
    app.run_server(host="0.0.0.0", port=8050, debug=True)
