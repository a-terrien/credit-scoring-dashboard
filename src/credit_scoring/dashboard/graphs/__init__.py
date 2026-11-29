"""Plotly figures of the dashboard; each builder returns ``(figure, text description)``."""
from .comparison import build_distribution, build_scatter
from .factors import build_factors
from .gauge import build_gauge
from .importance import build_importance

__all__ = ["build_distribution", "build_factors", "build_gauge", "build_importance", "build_scatter"]
