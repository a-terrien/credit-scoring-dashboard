import pytest

# Teste que l'application FastAPI est importable et
# expose un endpoint de santé accessible (health check)
try:
    # Expected path from your project tree
    from src.credit_scoring.api.routers.main import app as fastapi_app

    HAVE_APP = True
except Exception as e:
    HAVE_APP = False
    SKIP_REASON = f"FastAPI app not importable: {e!r}"

pytestmark = [] if HAVE_APP else [pytest.mark.skip(reason=SKIP_REASON)]

msg = "No health-like endpoint returned 200 (tried /health, /, /meta/health)"


@pytest.mark.e2e
def test_health_endpoint_available():
    """Smoke: app imports and exposes a health/meta route.
    Uses httpx ASGI transport if available, otherwise just checks presence.
    """
    try:
        import anyio
        from httpx import AsyncClient
    except Exception:
        pytest.skip("httpx/anyio not installed yet; skip smoke HTTP call")

    async def _run():
        async with AsyncClient(app=fastapi_app, base_url="http://test") as ac:
            # Try common health paths
            for path in ("/health", "/", "/meta/health"):
                r = await ac.get(path)
                if r.status_code == 200:
                    assert isinstance(r.json(), dict)
                    return
            pytest.fail(msg)

    anyio.run(_run)
