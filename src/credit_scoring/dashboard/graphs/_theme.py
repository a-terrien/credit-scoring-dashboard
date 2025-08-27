from __future__ import annotations

COL_SAFE = {
    "faible": "#0b8043",
    "moyen": "#C76803",
    "eleve": "#c5221f",
    "gris": "#111111",
    "fond": "#ffffff",
}


def niveau_risque(score: int) -> str:
    if score >= 750:
        return "faible"
    if score >= 650:
        return "moyen"
    return "eleve"
