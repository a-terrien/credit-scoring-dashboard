from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import clients, meta


def create_app() -> FastAPI:
    app = FastAPI(title="Credit Scoring API")
    app.include_router(meta.router)
    app.include_router(clients.router)
    return app


app = create_app()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
