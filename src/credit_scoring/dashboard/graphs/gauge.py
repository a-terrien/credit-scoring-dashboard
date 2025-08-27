from __future__ import annotations
import plotly.graph_objects as go
from ._theme import COL_SAFE


def build_gauge(score: int):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font": {"size": 32}},
            gauge={
                "axis": {
                    "range": [300, 900],
                    "tickwidth": 1,
                    "tickcolor": COL_SAFE["gris"],
                },
                "bar": {"color": COL_SAFE["gris"]},
                "steps": [
                    {"range": [300, 650], "color": COL_SAFE["eleve"]},
                    {"range": [650, 750], "color": COL_SAFE["moyen"]},
                    {"range": [750, 900], "color": COL_SAFE["faible"]},
                ],
                "threshold": {
                    "line": {"color": COL_SAFE["gris"], "width": 4},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        margin=dict(l=30, r=30, t=20, b=20),
        paper_bgcolor=COL_SAFE["fond"],
        font=dict(size=16),
    )
    fig.add_annotation(
        x=0.18,
        y=0.15,
        text="Élevé",
        showarrow=False,
        font={"size": 14, "color": COL_SAFE["eleve"]},
    )
    fig.add_annotation(
        x=0.50,
        y=0.15,
        text="Moyen",
        showarrow=False,
        font={"size": 14, "color": COL_SAFE["moyen"]},
    )
    fig.add_annotation(
        x=0.82,
        y=0.15,
        text="Faible",
        showarrow=False,
        font={"size": 14, "color": COL_SAFE["faible"]},
    )
    return fig
