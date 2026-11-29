"""Technical endpoints: API health check and model information."""
from fastapi import APIRouter, Depends

from credit_scoring.api.schemas import ModelInfo
from credit_scoring.services.model import ScoringService, get_service

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health", description="Vérifie que l'API répond et que le modèle est chargé.")
def health(service: ScoringService = Depends(get_service)):
    """Health check (used by Render and by the CI): the API answers and the model is loaded."""
    return {"status": "ok", "model": service.metadata["model_name"], "n_clients": len(service.client_ids())}


@router.get("/model", response_model=ModelInfo,
            description="Modèle utilisé, seuil métier, métriques de test et importance globale des variables.")
def model_info(service: ScoringService = Depends(get_service)):
    """Return the model card (name, threshold, costs, test metrics, global importance)."""
    return service.model_info()
