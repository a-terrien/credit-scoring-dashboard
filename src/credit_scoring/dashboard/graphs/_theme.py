"""Thème graphique accessible (WCAG 2.1).

- 1.4.1 Utilisation de la couleur : l'information n'est jamais portée par la couleur seule
  (symboles, motifs, flèches et textes accompagnent chaque couleur).
- 1.4.3 Contraste : toutes les couleurs ont un contraste ≥ 4,5:1 sur fond blanc.
- Palette adaptée aux daltoniens (bleu / orange brûlé plutôt que vert / rouge).
"""
from __future__ import annotations

COLORS = {
    "accorde": "#1f5fa8",   # bleu  – contraste 6,4:1
    "refuse": "#a6400a",    # orange brûlé – contraste 6,2:1
    "client": "#111111",    # noir – mise en évidence du client
    "groupe": "#6b3fa0",    # violet – clients similaires, contraste 7,0:1
    "neutre": "#595959",    # gris foncé – contraste 7,0:1
    "texte": "#1a1a1a",
    "fond": "#ffffff",
    "grille": "#d9d9d9",
}

# Symboles associés aux décisions (en plus de la couleur)
SYMBOLS = {"accordé": "circle", "refusé": "x"}
ICONS = {"accordé": "✔", "refusé": "✖"}

FONT = dict(family="Arial, Helvetica, sans-serif", size=15, color=COLORS["texte"])


def base_layout(**kwargs) -> dict:
    """Mise en page commune à tous les graphiques (texte lisible, fond blanc)."""
    layout = dict(
        font=FONT,
        paper_bgcolor=COLORS["fond"],
        plot_bgcolor=COLORS["fond"],
        margin=dict(l=20, r=20, t=50, b=40),
        hoverlabel=dict(font_size=15),
    )
    layout.update(kwargs)
    return layout


def decision_color(decision: str) -> str:
    return COLORS["refuse"] if decision == "refusé" else COLORS["accorde"]
