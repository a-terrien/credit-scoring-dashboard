"""Endpoint de prédiction à partir des variables d'un client."""
from fastapi import APIRouter, Depends, HTTPException

from credit_scoring.api.schemas import PredictRequest, PredictResponse
from credit_scoring.services.model import ScoringService, get_service

router = APIRouter(prefix="/api", tags=["prédiction"])


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, service: ScoringService = Depends(get_service)):
    """Probabilité de défaut, décision et facteurs explicatifs pour un client.

    Les variables non fournies sont considérées comme manquantes (imputées par le modèle).
    Une variable inconnue du modèle renvoie une erreur 422.
    """
    try:
        return service.predict(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
