from __future__ import annotations
import plotly.express as px
from ._theme import COL_SAFE, niveau_risque


def build_scatter(df_in, selected_id: str):
    dff = df_in.copy()
    dff["Niveau de risque"] = dff["Score"].apply(
        lambda s: {
            "faible": "Risque faible",
            "moyen": "Risque moyen",
            "eleve": "Risque élevé",
        }[niveau_risque(s)]
    )
    fig = px.scatter(
        dff,
        x="Score",
        y="Probabilité de défaut",
        hover_data=[
            "Client",
            "ID",
            "Revenu",
            "Âge",
            "Utilisation du crédit",
            "Retards 30j",
        ],
        symbol="Niveau de risque",
        size_max=12,
    )
    sel = dff[dff["ID"] == selected_id]
    if not sel.empty:
        s = sel.iloc[0]
        fig.add_scatter(
            x=[s["Score"]],
            y=[s["Probabilité de défaut"]],
            mode="markers+text",
            text=["Sélectionné"],
            textposition="top center",
        )
    fig.update_layout(
        margin=dict(l=30, r=10, t=10, b=30),
        paper_bgcolor=COL_SAFE["fond"],
        font=dict(size=16),
    )
    fig.update_yaxes(rangemode="tozero")
    return fig
