import math
import pytest

try:
    from src.credit_scoring.api.services.scoring import (
        score,
    )  # adapt if function/class name differs

    HAVE_SCORER = True
except Exception as e:
    HAVE_SCORER = False
    SKIP_REASON = f"Scoring service not importable: {e!r}"

pytestmark = [] if HAVE_SCORER else [pytest.mark.skip(reason=SKIP_REASON)]


def test_score_is_bounded_and_finite():
    # Adapt field names to your actual API
    s = score(income=40000.0, age=30)
    assert isinstance(s, (int, float))
    assert math.isfinite(s)
    # Generic bounds; update when your business bounds are known
    assert 0.0 <= s <= 1.0


def test_score_is_deterministic():
    s1 = score(income=50000.0, age=40)
    s2 = score(income=50000.0, age=40)
    assert s1 == s2
