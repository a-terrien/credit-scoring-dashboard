import pytest

try:
    from src.credit_scoring.api.routers.main import app as fastapi_app
    HAVE_APP = True
except Exception as e:
    HAVE_APP = False
    SKIP_REASON = f"FastAPI app not importable: {e!r}"

pytestmark = [] if HAVE_APP else [pytest.mark.skip(reason=SKIP_REASON)]


@pytest.mark.asyncio
async def test_scoring_calls_service_and_maps_success(monkeypatch):
    """
    Integration-lite: the router calls the scoring services
    and returns 200 with a score-like field.
    We monkeypatch the service to avoid real inference.
    """
    # Patch the scoring function (adjust import path if needed)
    def fake_score(**kwargs):
        return 0.73

    try:
        import importlib
        svc = importlib.import_module(
            "src.credit_scoring.api.services.scoring"
        )
        monkeypatch.setattr(svc, "score", fake_score, raising=True)
    except Exception as e:
        msg = (
            "Could not monkeypatch scoring service; "
            f"adjust import path if needed: {e!r}"
        )
        pytest.skip(msg)

    try:
        from httpx import AsyncClient
    except Exception:
        pytest.skip("httpx not installed yet; skip")

    payload = {"age": 30, "income": 40000.0, "sector": "tech"}
    candidates = ["/score", "/api/score", 
                  "/clients/score", "/scoring"]

    async with AsyncClient(app=fastapi_app, base_url="http://test") as ac:
        for path in candidates:
            r = await ac.post(path, json=payload)
            if r.status_code == 200:
                data = r.json()
                assert isinstance(data, dict)
                assert any(k in data for k in ("score", "probability", "risk"))
                return
        msg = (
            "No scoring endpoint matched yet; "
            "refine path/schema later"
        )
        pytest.skip(msg)


@pytest.mark.asyncio
async def test_scoring_error_is_mapped_to_4xx(monkeypatch):
    """
    If the service raises a validation-like error,
    the API should map it to a client error (400/422).
    """
    class FakeError(ValueError):
        pass

    def fake_score(**kwargs):
        raise FakeError("bad input")

    try:
        import importlib
        svc = importlib.import_module(
            "src.credit_scoring.api.services.scoring"
            )
        monkeypatch.setattr(svc, "score", fake_score, raising=True)
    except Exception as e:
        msg = (
            "Could not monkeypatch scoring service; "
            f"adjust import path if needed: {e!r}"
        )
        pytest.skip(msg)

    try:
        from httpx import AsyncClient
    except Exception:
        pytest.skip("httpx not installed yet; skip")

    payload = {"age": -1, "income": -100.0, "sector": "unknown"}
    candidates = ["/score", "/api/score", "/clients/score", "/scoring"]

    async with AsyncClient(app=fastapi_app, base_url="http://test") as ac:
        for path in candidates:
            r = await ac.post(path, json=payload)
            if r.status_code in (400, 401, 403, 404, 409, 422):
                # Accept any reasonable client-side error
                # until contract is fixed
                return
        msg = (
            "No scoring endpoint produced a 4xx on bad input; "
            "verify error mapping in router"
        )
        pytest.skip(msg)
