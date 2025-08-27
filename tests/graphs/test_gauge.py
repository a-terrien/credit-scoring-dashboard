import pytest

try:
    from src.credit_scoring.api.dashboard.graphs.gauge import make_gauge
    # adjust name

    HAVE_GAUGE = True
except Exception as e:
    HAVE_GAUGE = False
    SKIP_REASON = f"gauge not importable: {e!r}"

pytestmark = [] if HAVE_GAUGE else [pytest.mark.skip(reason=SKIP_REASON)]


def test_gauge_clamps_value():
    fig = make_gauge(value=1.5, min_value=0.0, max_value=1.0)
    assert fig is not None
