"""Endpoints de consultation des clients de l'échantillon."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from credit_scoring.api.schemas import ClientDetail, ClientSummary
from credit_scoring.services.model import ScoringService, get_service

router = APIRouter(prefix="/api", tags=["clients"])


@router.get("/clients", response_model=list[ClientSummary])
def list_clients(
    decision: Literal["accordé", "refusé"] | None = Query(None, description="Filtrer par décision"),
    service: ScoringService = Depends(get_service),
):
    """Liste des clients avec leur probabilité de défaut, la décision et leurs informations."""
    return service.list_clients(decision)


@router.get("/client/{client_id}", response_model=ClientDetail)
def get_client(
    client_id: int,
    n_factors: int = Query(10, ge=1, le=50, description="Nombre de facteurs explicatifs renvoyés"),
    service: ScoringService = Depends(get_service),
):
    """Fiche d'un client : score, décision, facteurs explicatifs et clients similaires."""
    if not service.has_client(client_id):
        raise HTTPException(status_code=404, detail=f"Client {client_id} introuvable")
    return service.client_detail(client_id, n_factors)
