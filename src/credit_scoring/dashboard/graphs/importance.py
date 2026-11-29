"""Global feature importance of the model (mean |SHAP value| over the clients)."""
from __future__ import annotations

import plotly.graph_objects as go

from ._theme import COLORS, base_layout


def build_importance(global_importance: list[dict], n: int = 10) -> tuple[go.Figure, str]:
    """Horizontal bars of the ``n`` most influential features, with the direction of their effect."""
    # Ascending order so that the most important feature is drawn on top
    items = sorted(global_importance[:n], key=lambda g: g["importance"])
    up = ["augmente" in g["effect"] for g in items]  # True: a high value increases the risk
    fig = go.Figure(go.Bar(
        x=[g["importance"] for g in items],
        y=[("↑ " if u else "↓ ") + g["label"] for g, u in zip(items, up)],
        orientation="h",
        marker=dict(color=[COLORS["refuse"] if u else COLORS["accorde"] for u in up],
                    pattern=dict(shape=["/" if u else "" for u in up], fgcolor="#ffffff")),
        hovertemplate="%{y}<br>Impact moyen : %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(**base_layout(
        height=60 + 40 * len(items), showlegend=False,
        xaxis=dict(title="Impact moyen sur le score (moyenne des |valeurs SHAP|)", gridcolor=COLORS["grille"]),
        yaxis=dict(automargin=True), margin=dict(l=20, r=30, t=20, b=50),
    ))
    top = ", ".join(g["label"] for g in global_importance[:3])
    description = (
        f"Les {len(items)} variables les plus influentes du modèle. Les trois principales : {top}. "
        "↑ : une valeur élevée augmente le risque ; ↓ : une valeur élevée le diminue."
    )
    return fig, description
