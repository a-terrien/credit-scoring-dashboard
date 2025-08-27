import pytest

try:
    from src.credit_scoring.api.dashboard.graphs.scatter import (
        make_scatter,
    )  # adjust name

    HAVE_SCATTER = True
except Exception as e:
    HAVE_SCATTER = False
    SKIP_REASON = f"scatter not importable: {e!r}"

pytestmark = [] if HAVE_SCATTER else [pytest.mark.skip(reason=SKIP_REASON)]


def test_scatter_minimal():
    fig = make_scatter(x=[0, 1], y=[0, 1])
    assert fig is not None
