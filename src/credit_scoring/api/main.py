from fastapi import FastAPI
from .routers import clients, meta

def create_app() -> FastAPI:
    app = FastAPI(title="Credit Scoring API")
    app.include_router(meta.router)
    app.include_router(clients.router)
    return app

app = create_app()
