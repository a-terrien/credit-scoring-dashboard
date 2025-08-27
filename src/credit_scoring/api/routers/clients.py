from fastapi import APIRouter, HTTPException, Query
from credit_scoring.services.scoring import get_clients_df, get_client_by_id
from credit_scoring.services.scoring import niveau_risque

router = APIRouter(prefix="/api", tags=["clients"])


@router.get("/clients")
async def list_clients(
    niveau: str = Query("tous", enum=["tous", "faible", "moyen", "eleve"])
):
    df = get_clients_df()
    if niveau != "tous":
        df = df[df["Score"].apply(lambda s: niveau_risque(s) == niveau)]
    return df.to_dict("records")


@router.get("/client/{cid}")
async def get_client(cid: str):
    client = get_client_by_id(cid)
    if client is None:
        raise HTTPException(status_code=404, detail="Client not found")
    return client
