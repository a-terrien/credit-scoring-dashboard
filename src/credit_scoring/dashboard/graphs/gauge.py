"""Gauge of the default probability, with the decision threshold."""
from __future__ import annotations

import plotly.graph_objects as go

from ._theme import COLORS, ICONS, base_layout, decision_color


def build_gauge(probability: float, threshold: float, decision: str) -> tuple[go.Figure, str]:
    """Return the gauge and its text description (accessible alternative).

    Below the threshold the background is blue, above it is orange; a black line
    marks the threshold itself.
    """
    pct, seuil = probability * 100, threshold * 100  # displayed in %
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number=dict(suffix=" %", valueformat=".0f", font=dict(size=44, color=decision_color(decision))),
        title=dict(text=f"{ICONS[decision]} Crédit {decision}", font=dict(size=22, color=decision_color(decision))),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix=" %", tickwidth=1, tickcolor=COLORS["neutre"]),
            bar=dict(color=decision_color(decision), thickness=0.3),
            steps=[
                dict(range=[0, seuil], color="#dce8f5"),
                dict(range=[seuil, 100], color="#f6e1d3"),
            ],
            threshold=dict(line=dict(color=COLORS["client"], width=4), thickness=0.9, value=seuil),
        ),
    ))
    fig.update_layout(**base_layout(height=320, margin=dict(l=45, r=55, t=70, b=10)))

    comparaison = "inférieure" if decision == "accordé" else "supérieure ou égale"
    description = (
        f"Probabilité de défaut estimée : {pct:.0f} %. Elle est {comparaison} au seuil de décision "
        f"de {seuil:.0f} % : le crédit est {decision}."
    )
    return fig, description
