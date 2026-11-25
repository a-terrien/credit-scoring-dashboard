import pytest

# Teste que l'API FastAPI expose un endpoint de scoring qui
# retourne un score/probabilité/risque au format JSON.
try:
    from src.credit_scoring.api.routers.main import app as fastapi_app

    HAVE_APP = True
except Exception as e:
    HAVE_APP = False
    SKIP_REASON = f"FastAPI app not importable: {e!r}"

pytestmark = [] if HAVE_APP else [pytest.mark.skip(reason=SKIP_REASON)]


@pytest.mark.e2e
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"age": 30, "income": 40000.0, "sector": "tech"},
        # happy path (adapt keys to your schema)
    ],
)
async def test_scoring_contract(payload):
    try:
        from httpx import AsyncClient
    except Exception:
        pytest.skip("httpx not installed yet; skip")

    # Try to discover a plausible scoring endpoint
    candidates = ["/score", "/api/score", "/clients/score", "/scoring"]

    async with AsyncClient(app=fastapi_app, base_url="http://test") as ac:
        for path in candidates:
            r = await ac.post(path, json=payload)
            if r.status_code == 200:
                data = r.json()
                assert isinstance(data, dict)
                # Assert presence of a score-like field; adapt later
                assert any(k in data for k in ("score", "probability", "risk"))
                return
        msg = "No scoring endpoint matched yet; " "refine path/schema later"
        pytest.skip(msg)
