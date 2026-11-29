"""Explanatory factors of one decision (local feature importance, SHAP)."""
from __future__ import annotations

import plotly.graph_objects as go

from ._theme import COLORS, base_layout


def _short(label: str, width: int = 55) -> str:
    """Truncate long labels so that the bars keep enough room."""
    return label if len(label) <= width else label[: width - 1] + "…"


def build_factors(factors: list[dict]) -> tuple[go.Figure, str]:
    """Horizontal bars: ↑ increases the risk (orange, hatched), ↓ decreases it (blue, solid)."""
    # Plotly draws the first bar at the bottom: sort ascending so the largest is on top
    factors = sorted(factors, key=lambda f: abs(f["contribution"]))
    up = [f["contribution"] > 0 for f in factors]
    fig = go.Figure(go.Bar(
        x=[f["contribution"] for f in factors],
        y=[("↑ " if u else "↓ ") + _short(f["label"]) for f, u in zip(factors, up)],
        orientation="h",
        marker=dict(
            color=[COLORS["refuse"] if u else COLORS["accorde"] for u in up],
            pattern=dict(shape=["/" if u else "" for u in up], fgcolor="#ffffff"),
        ),
        customdata=[[f["label"], f["value"]] for f in factors],
        hovertemplate="%{customdata[0]}<br>Valeur : %{customdata[1]}<br>Contribution : %{x:+.2f}<extra></extra>",
    ))
    fig.update_layout(**base_layout(
        height=60 + 42 * len(factors),
        xaxis=dict(title="Contribution au risque (par rapport à un client moyen)", zeroline=True,
                   zerolinecolor=COLORS["client"], zerolinewidth=2, gridcolor=COLORS["grille"]),
        yaxis=dict(automargin=True),
        margin=dict(l=20, r=30, t=20, b=60),
        showlegend=False,
    ))

    # Text alternative: the three main factors in each direction
    hausse = [f["label"] for f in reversed(factors) if f["contribution"] > 0][:3]
    baisse = [f["label"] for f in reversed(factors) if f["contribution"] < 0][:3]
    description = (
        "Principaux éléments qui augmentent le risque : " + (", ".join(hausse) or "aucun") + ". "
        "Principaux éléments qui diminuent le risque : " + (", ".join(baisse) or "aucun") + "."
    )
    return fig, description
