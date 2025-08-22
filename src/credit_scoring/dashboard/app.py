from __future__ import annotations
import os
import requests
import pandas as pd
import dash
from dash import html, dcc, Input, Output, dash_table

from credit_scoring.dashboard.graphs import (
    build_gauge,
    build_bar_facteurs,
    build_scatter,
)

TITLE = "Outil de scoring crédit – Démo"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000/api")


def fetch_clients_df(risque: str = "tous") -> pd.DataFrame:
    resp = requests.get(f"{API_BASE_URL}/clients", timeout=5)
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
    resp = requests.get(f"{API_BASE_URL}/client/{cid}", timeout=5)
    resp.raise_for_status()
    return resp.json()


def create_dash_app() -> dash.Dash:
    app = dash.Dash(__name__, title=TITLE)

    # options dropdown au chargement
    base_df = fetch_clients_df()
    options = [{"label": f"{r['Client']} ({r['ID']})", "value": r["ID"]}
               for r in base_df.to_dict("records")]
    default_value = options[0]["value"] if options else None

    app.layout = html.Div(children=[
        html.H1(TITLE, id="page-title", style={"fontSize": "28px"}),

        html.Div(style={
            "display": "grid",
            "gridTemplateColumns": "1fr 1fr",
            "gap": "12px",
            "alignItems": "end",
            "marginBottom": "16px",
        }, children=[
            html.Div([
                html.Label("Client", htmlFor="client-dd"),
                dcc.Dropdown(id="client-dd", options=options,
                             value=default_value, clearable=False),
            ]),
            html.Div([
                html.Label("Filtrer par risque", htmlFor="risque-radio"),
                dcc.RadioItems(
                    id="risque-radio",
                    options=[
                        {"label": "Tous", "value": "tous"},
                        {"label": "Risque faible", "value": "faible"},
                        {"label": "Risque moyen", "value": "moyen"},
                        {"label": "Risque élevé", "value": "eleve"},
                    ],
                    value="tous",
                    inline=True,
                ),
            ]),
        ]),

        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"}, children=[
            html.Div([
                html.H2("Score crédit (jauge)"),
                dcc.Graph(id="gauge", config={"displaylogo": False, "responsive": True}, 
                          style={"height": "380px"}, **{"aria-label": "Jauge du score de crédit", "role": "img"}),
                html.Div(id="gauge-desc", role="note", **{"aria-live": "polite"}),
            ]),
            html.Div([
                html.H2("Facteurs"),
                dcc.Graph(id="bar-facteurs", config={"displaylogo": False, "responsive": True},
                          style={"height": "380px"}, **{"aria-label": "Barres des facteurs qui influencent le score", "role": "img"}),
                html.Div(id="facteurs-desc", role="note", **{"aria-live": "polite"}),
            ]),
        ]),

        html.H2("Comparaison des clients"),
        dcc.Graph(id="scatter-comparaison",config={"displaylogo": False, "responsive": True},
                  style={"height": "360px"}, **{"aria-label": "Nuage de points — comparaison des clients", "role": "img"}),

        html.H2("Détails du client sélectionné"),
        dash_table.DataTable(id="table-client", page_size=5),
    ])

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
        current = fetch_client(client_id)
        gauge = build_gauge(current["score"])
        bar = build_bar_facteurs(current["features"])
        dff = fetch_clients_df(filtre_risque)
        scatter = build_scatter(dff, client_id)
        row = dff[dff["ID"] == client_id]
        columns = [{"name": col, "id": col} for col in row.columns]
        data = row.to_dict("records")
        niv = "faible" if current["score"] >= 750 else ("moyen" if current["score"] >= 650 else "élevé")
        desc_gauge = f"Score de crédit : {current['score']} (risque {niv}). Zones : 300-650 élevé, 650-750 moyen, 750-900 faible."
        feats = current["features"]
        top_pos = sorted([(k, v) for k, v in feats.items() if v > 0], key=lambda x: -x[1])[:2]
        top_neg = sorted([(k, v) for k, v in feats.items() if v < 0], key=lambda x: x[1])[:2]
        desc_facteurs = ("Principaux facteurs favorables : " + ", ".join([f"{k} ({v:+} pts)" for k, v in top_pos]) + ". "
                         "Principaux facteurs défavorables : " + ", ".join([f"{k} ({v:+} pts)" for k, v in top_neg]) + ".")
        return gauge, bar, scatter, data, columns, desc_gauge, desc_facteurs

    return app


# Instanciation pour Gunicorn
app = create_dash_app()
server = app.server  # important pour `gunicorn credit_scoring.dashboard.app:server`

# Exécution locale directe (optionnel)
if __name__ == "__main__":
    app.run_server(host="0.0.0.0", port=8050, debug=True)
