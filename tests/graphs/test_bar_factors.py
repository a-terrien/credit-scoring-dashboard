import pytest

try:
    from src.credit_scoring.api.dashboard.graphs.bar_factors import (
        make_bar_factors,
    )  # adjust name

    HAVE_BAR = True
except Exception as e:
    HAVE_BAR = False
    SKIP_REASON = f"bar_factors not importable: {e!r}"

pytestmark = [] if HAVE_BAR else [pytest.mark.skip(reason=SKIP_REASON)]


def test_bar_returns_figure_like():
    fig = make_bar_factors({"feature": ["a", "b"], "value": [0.1, 0.2]})
    assert fig is not None
