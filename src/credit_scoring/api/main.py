from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routers import clients, meta

def create_app() -> FastAPI:
    app = FastAPI(title="Credit Scoring API")
    app.include_router(meta.router)
    app.include_router(clients.router)

    @app.get("/")
    def root():
        return {"message": "Credit Scoring API – see /docs and /api/health"}

    return app

# instancie une seule fois
app = create_app()

# CORS (ouvre aux origines nécessaires)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # en prod, "https://scoring-score-dashboard.onrender.com"
    allow_methods=["*"],
    allow_headers=["*"],
)
