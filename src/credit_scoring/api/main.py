"""Point d'entrée de l'API de scoring crédit « Prêt à dépenser ».

Lancement local (depuis 02_LOCAL_PROJECT) :
    poetry run uvicorn credit_scoring.api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from credit_scoring.api.routers import clients, meta, predict
from credit_scoring.services.model import get_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()  # charge le modèle et les clients au démarrage
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="API de scoring crédit – Prêt à dépenser",
        description="Probabilité de défaut, décision d'octroi et explication des décisions.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/", include_in_schema=False)
    def root():
        """L'adresse nue de l'API renvoie vers sa documentation interactive."""
        return RedirectResponse(url="/docs")

    app.include_router(meta.router)
    app.include_router(clients.router)
    app.include_router(predict.router)
    return app


app = create_app()
