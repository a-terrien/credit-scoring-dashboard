"""Schémas Pydantic des requêtes et réponses de l'API (documentés dans /docs)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Factor(BaseModel):
    feature: str = Field(description="Nom technique de la variable")
    label: str = Field(description="Libellé lisible")
    value: float | None = Field(description="Valeur de la variable pour ce client")
    contribution: float = Field(description="Contribution au risque (> 0 : augmente le risque)")
    effect: str


class ClientSummary(BaseModel):
    client_id: int
    probability: float = Field(description="Probabilité de défaut (0 à 1)")
    decision: str = Field(description="« accordé » ou « refusé » selon le seuil métier")
    genre: str | None = None
    age: float | None = None
    anciennete_emploi: float | None = None
    type_contrat: str | None = None
    nb_enfants: float | None = None
    revenu_annuel: float | None = None
    montant_credit: float | None = None
    annuite: float | None = None
    prix_bien: float | None = None
    education: str | None = None
    situation_familiale: str | None = None
    logement: str | None = None
    profession: str | None = None
    voiture: str | None = None
    proprietaire: str | None = None


class ClientDetail(ClientSummary):
    threshold: float
    factors: list[Factor]
    similar_clients: list[int] = Field(description="Identifiants des 50 clients les plus similaires")


class PredictRequest(BaseModel):
    features: dict[str, float | None] = Field(
        description="Variables du modèle (nom → valeur). Les variables absentes sont imputées.",
        examples=[{"EXT_SOURCE_2": 0.6, "EXT_SOURCE_3": 0.5, "AMT_CREDIT": 450000}],
    )


class PredictResponse(BaseModel):
    probability: float
    decision: str
    threshold: float
    factors: list[Factor]


class GlobalFactor(BaseModel):
    feature: str
    label: str
    importance: float
    effect: str


class ModelInfo(BaseModel):
    model_name: str
    best_params: dict
    threshold: float
    fn_cost: float
    fp_cost: float
    n_features: int
    test_metrics: dict
    created_at: str | None
    explanation_method: str
    global_importance: list[GlobalFactor]
