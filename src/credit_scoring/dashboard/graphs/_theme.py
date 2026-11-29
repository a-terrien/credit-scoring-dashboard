"""Accessible graphic theme (WCAG 2.1).

- 1.4.1 Use of colour: information is never carried by colour alone
  (symbols, patterns, arrows and texts go with every colour).
- 1.4.3 Contrast: every colour has a contrast ratio >= 4.5:1 on a white background.
- Colour-blind friendly palette (blue / burnt orange rather than green / red).
"""
from __future__ import annotations

COLORS = {
    "accorde": "#1f5fa8",   # blue – contrast 6.4:1 (loan granted)
    "refuse": "#a6400a",    # burnt orange – contrast 6.2:1 (loan refused)
    "client": "#111111",    # black – highlights the selected client
    "groupe": "#6b3fa0",    # purple – comparison group, contrast 7.0:1
    "neutre": "#595959",    # dark grey – contrast 7.0:1
    "texte": "#1a1a1a",
    "fond": "#ffffff",
    "grille": "#d9d9d9",
}

# Marker symbols and text icons for each decision (in addition to colour)
SYMBOLS = {"accordé": "circle", "refusé": "x"}
ICONS = {"accordé": "✔", "refusé": "✖"}

FONT = dict(family="Arial, Helvetica, sans-serif", size=15, color=COLORS["texte"])


def base_layout(**kwargs) -> dict:
    """Layout shared by every graph (readable font, white background); ``kwargs`` override it."""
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
    """Colour associated with a decision."""
    return COLORS["refuse"] if decision == "refusé" else COLORS["accorde"]
