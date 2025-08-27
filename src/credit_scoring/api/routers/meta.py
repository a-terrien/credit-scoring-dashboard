from fastapi import APIRouter, Query
from credit_scoring.services.scoring import summary_stats

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/summary")
async def get_summary(
    niveau: str = Query("tous", enum=["tous", "faible", "moyen", "eleve"]),
):
    return summary_stats(niveau)
