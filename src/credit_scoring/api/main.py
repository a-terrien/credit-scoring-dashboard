"""Entry point of the "Prêt à dépenser" credit scoring API (FastAPI).

Run locally (from 02_LOCAL_PROJECT):
    poetry run uvicorn credit_scoring.api.main:app --reload
Interactive documentation: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from credit_scoring.api.routers import clients, meta, predict
from credit_scoring.services.model import get_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup hook: load the model and the clients before the first request."""
    get_service()
    yield


def create_app() -> FastAPI:
    """Build the FastAPI application and register the three routers."""
    app = FastAPI(
        title="API de scoring crédit – Prêt à dépenser",
        description="Probabilité de défaut, décision d'octroi et explication des décisions.",
        version="1.0.0",
        lifespan=lifespan,
    )
    # Allow the dashboard (another domain on Render) to call the API from a browser
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/", include_in_schema=False)
    def root():
        """The bare API address redirects to its interactive documentation."""
        return RedirectResponse(url="/docs")

    app.include_router(meta.router)
    app.include_router(clients.router)
    app.include_router(predict.router)
    return app


# Object used by uvicorn ("credit_scoring.api.main:app")
app = create_app()
