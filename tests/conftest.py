"""Shared pytest configuration and fixtures.

The tests use the real model artifacts (``artifacts/`` folder): they therefore
check the actual behaviour of the API and of the dashboard.
"""
import os
import sys

import pytest

# Make the package importable even when it is not installed (local run or CI)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


@pytest.fixture(scope="session")
def service():
    """Scoring service loaded once for the whole test session (loading the model is slow)."""
    from credit_scoring.services.model import get_service

    return get_service()


@pytest.fixture(scope="session")
def api_client(service):
    """In-process HTTP client for the FastAPI app (no network server needed)."""
    from fastapi.testclient import TestClient

    from credit_scoring.api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def client_ids(service):
    """One granted and one refused client of the sample, used as examples."""
    proba = service.clients_proba
    accorde = int(proba[proba < service.threshold].index[0])
    refuse = int(proba[proba >= service.threshold].index[0])
    return {"accordé": accorde, "refusé": refuse}
