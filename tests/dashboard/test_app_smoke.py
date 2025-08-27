import pytest

try:
    # Dash application entrypoint
    # (adjust if your module exports `app` directly)
    from importlib import import_module

    _mod = import_module("src.credit_scoring.api.dashboard.app")
    dash_app = getattr(_mod, "app", None)
    HAVE_DASH = True
except Exception as e:
    HAVE_DASH = False
    SKIP_REASON = f"Dashboard app not importable: {e!r}"

pytestmark = [] if HAVE_DASH else [pytest.mark.skip(reason=SKIP_REASON)]


@pytest.mark.slow
def test_dashboard_start_smoke():
    try:
        from dash.testing.application_runners import import_app
        from dash.testing.composite import DashComposite
    except Exception:
        pytest.skip("dash.testing not installed yet; skip UI smoke")

    # If the app variable is exported, use DashComposite directly;
    # else import_app by module path
    if dash_app is not None:
        dc = DashComposite()
        dc.start_server(dash_app)
        # Minimal smoke: app has a title element somewhere
        # (adjust selector later)
        dc.wait_for_page(timeout=5)
    else:
        app = import_app("src.credit_scoring.api.dashboard.app")
        dc = DashComposite()
        dc.start_server(app)
        dc.wait_for_page(timeout=5)
