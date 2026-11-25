"""Endpoints techniques : santé de l'API et informations sur le modèle."""
from fastapi import APIRouter, Depends

from credit_scoring.api.schemas import ModelInfo
from credit_scoring.services.model import ScoringService, get_service

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health(service: ScoringService = Depends(get_service)):
    """Vérifie que l'API répond et que le modèle est chargé."""
    return {"status": "ok", "model": service.metadata["model_name"], "n_clients": len(service.client_ids())}


@router.get("/model", response_model=ModelInfo)
def model_info(service: ScoringService = Depends(get_service)):
    """Modèle utilisé, seuil métier, métriques de test et importance globale des variables."""
    return service.model_info()
