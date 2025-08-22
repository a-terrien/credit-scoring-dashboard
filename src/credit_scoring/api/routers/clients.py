from fastapi import APIRouter, HTTPException
from credit_scoring.services.scoring import get_clients_df, get_client_by_id

router = APIRouter(prefix="/api", tags=["clients"])

@router.get("/clients")
async def list_clients():
    return get_clients_df().to_dict("records")

@router.get("/client/{cid}")
async def get_client(cid: str):
    c = get_client_by_id(cid)
    if not c:
        raise HTTPException(404, "Client non trouvé")
    return c
