"""Compare a client with all clients or with similar clients (histogram and scatter plot)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ._theme import COLORS, SYMBOLS, base_layout


def _fmt(variable: str, value: float) -> str:
    """Format a value with the unit suited to the variable (%, years, amount)."""
    if variable == "probability":
        return f"{value * 100:.0f} %"
    if variable in ("age", "anciennete_emploi"):
        return f"{value:.0f} ans"
    return f"{value:,.0f}".replace(",", " ")


def build_distribution(clients: pd.DataFrame, client: dict, variable: str, label: str,
                       group_name: str) -> tuple[go.Figure, str]:
    """Histogram of the variable in the group, with the client's position (dashed line + text).

    The text description gives the client's percentile and the group median.
    """
    values = clients[variable].dropna()
    if variable == "probability":
        values = values * 100  # shown in %
    fig = go.Figure(go.Histogram(
        x=values, nbinsx=30, marker=dict(color=COLORS["groupe"], line=dict(color="#ffffff", width=1)),
        hovertemplate="%{x}<br>%{y} clients<extra></extra>", name=group_name,
    ))
    client_value = client.get(variable)
    description = f"Valeur du client non renseignée pour « {label} »."
    if client_value is not None and len(values):
        shown = client_value * 100 if variable == "probability" else client_value
        rank = (values < shown).mean()  # share of the group below the client
        fig.add_vline(x=shown, line=dict(color=COLORS["client"], width=3, dash="dash"))
        fig.add_annotation(x=shown, y=1, yref="paper", text=f"▼ Ce client : {_fmt(variable, client_value)}",
                           showarrow=False, yanchor="bottom", font=dict(size=15, color=COLORS["client"]))
        median = values.median() / (100 if variable == "probability" else 1)
        name = label.split(" (")[0]  # label without its unit
        description = (
            f"{name} du client : {_fmt(variable, client_value)}. "
            f"C'est plus que {rank * 100:.0f} % des {group_name.lower()} ({len(values)} clients), "
            f"dont la médiane est de {_fmt(variable, median)}."
        )
    fig.update_layout(**base_layout(
        height=340, bargap=0.05, showlegend=False,
        xaxis=dict(title=label + (" (%)" if variable == "probability" else ""), gridcolor=COLORS["grille"]),
        yaxis=dict(title="Nombre de clients", gridcolor=COLORS["grille"]),
        margin=dict(l=20, r=20, t=50, b=50),
    ))
    return fig, description


def build_scatter(clients: pd.DataFrame, client: dict, variable: str, label: str,
                  threshold: float) -> tuple[go.Figure, str]:
    """Scatter plot variable x default probability; the decision is encoded by colour AND symbol."""
    fig = go.Figure()
    for decision in ("accordé", "refusé"):
        sub = clients[clients["decision"] == decision]
        fig.add_trace(go.Scatter(
            x=sub[variable], y=sub["probability"] * 100, mode="markers", name=f"Crédit {decision}",
            marker=dict(symbol=SYMBOLS[decision], size=8, opacity=0.55,
                        color=COLORS["accorde"] if decision == "accordé" else COLORS["refuse"]),
            customdata=sub["client_id"],
            hovertemplate=f"Client %{{customdata}}<br>{label} : %{{x}}<br>Probabilité : %{{y:.0f}} %<extra></extra>",
        ))
    # Horizontal line = decision threshold
    fig.add_hline(y=threshold * 100, line=dict(color=COLORS["client"], width=2, dash="dot"),
                  annotation_text=f"Seuil de décision ({threshold * 100:.0f} %)", annotation_position="top left")
    if client.get(variable) is not None:  # the selected client, as a big star on top
        fig.add_trace(go.Scatter(
            x=[client[variable]], y=[client["probability"] * 100], mode="markers+text", name="Ce client",
            marker=dict(symbol="star", size=22, color=COLORS["client"], line=dict(color="#ffffff", width=2)),
            text=["Ce client"], textposition="top center", textfont=dict(size=15),
            hovertemplate=f"Ce client<br>{label} : %{{x}}<br>Probabilité : %{{y:.0f}} %<extra></extra>",
        ))
    fig.update_layout(**base_layout(
        height=420,
        xaxis=dict(title=label, gridcolor=COLORS["grille"]),
        yaxis=dict(title="Probabilité de défaut (%)", range=[0, 100], gridcolor=COLORS["grille"]),
        legend=dict(orientation="h", y=-0.22),
        margin=dict(l=20, r=20, t=30, b=90),
    ))
    n_ref = int((clients["decision"] == "refusé").sum())
    description = (
        f"Nuage de points de {len(clients)} clients : {label.lower()} en abscisse, probabilité de défaut "
        f"en ordonnée. {n_ref} clients sont au-dessus du seuil de {threshold * 100:.0f} % (crédit refusé, croix), "
        f"les autres en dessous (crédit accordé, ronds). Le client sélectionné est représenté par une étoile."
    )
    return fig, description
