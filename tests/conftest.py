"""Configuration commune des tests.

Les tests utilisent les vrais artefacts du modèle (dossier ``artifacts/``) :
ils vérifient donc le comportement réel de l'API et du dashboard.
"""
import os
import sys

import pytest

# Rendre le paquet importable même sans installation (exécution locale ou CI)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


@pytest.fixture(scope="session")
def service():
    """Service de scoring chargé une seule fois pour toute la session de tests."""
    from credit_scoring.services.model import get_service

    return get_service()


@pytest.fixture(scope="session")
def api_client(service):
    """Client HTTP de test pour l'API FastAPI (sans serveur réseau)."""
    from fastapi.testclient import TestClient

    from credit_scoring.api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def client_ids(service):
    """Un client accordé et un client refusé de l'échantillon."""
    proba = service.clients_proba
    accorde = int(proba[proba < service.threshold].index[0])
    refuse = int(proba[proba >= service.threshold].index[0])
    return {"accordé": accorde, "refusé": refuse}
