import pytest

try:
    from src.credit_scoring.api.data.sample_data import (
        load_sample_data,
    )  # adjust callable name

    HAVE_SAMPLE = True
except Exception as e:
    HAVE_SAMPLE = False
    SKIP_REASON = f"sample_data not importable: {e!r}"

pytestmark = [] if HAVE_SAMPLE else [pytest.mark.skip(reason=SKIP_REASON)]


def test_sample_data_minimal_schema():
    df = load_sample_data()
    # This is intentionally loose until we finalize exact schema
    required = {"age", "income"}
    assert required.issubset(
        set(df.columns)
    ), f"Missing columns: {required - set(df.columns)}"
    assert len(df) >= 1, "Sample dataset should not be empty"
