from __future__ import annotations
import pandas as pd
import plotly.express as px
from ._theme import COL_SAFE


def build_bar_facteurs(features: dict):
    series = pd.Series(features).sort_values()
    fig = px.bar(
        series,
        orientation="h",
        labels={"value": "Impact (points)", "index": "Facteur"},
        text=series.apply(lambda v: f"{v:+}"),
    )
    fig.update_traces(textposition="outside", cliponaxis=False, 
                      marker_color="#124191")
    fig.update_layout(
        margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=COL_SAFE["fond"],
        font=dict(size=16),
        xaxis_title="Impact (points)",
        yaxis_title="Facteur",
    )
    return fig
