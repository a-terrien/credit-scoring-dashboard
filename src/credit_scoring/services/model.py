"""Service de scoring : chargement du modèle, prédictions et explications.

Les artefacts sont produits par le notebook ``09_models.ipynb`` dans le dossier
``artifacts/`` (modifiable via la variable d'environnement ``CREDIT_ARTIFACTS_DIR``) :

- ``model.joblib`` : pipeline scikit-learn (imputation, standardisation, régression logistique) ;
- ``model_metadata.json`` : seuil de décision, coûts métier, liste des variables, métriques ;
- ``clients_features.parquet`` : variables du modèle pour l'échantillon de clients ;
- ``clients_info.parquet`` : informations lisibles sur ces mêmes clients.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from credit_scoring.services.labels import feature_label

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / "artifacts"
N_SIMILAR = 50  # taille du groupe de clients similaires
SIMILARITY_COLUMNS = ["age", "revenu_annuel", "montant_credit", "type_contrat"]


def _clean(value):
    """Convertit les valeurs numpy/NaN en types JSON (None pour les manquants)."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    return value


class ScoringService:
    """Charge les artefacts une seule fois et répond aux demandes de l'API."""

    def __init__(self, artifacts_dir: str | Path | None = None):
        self.artifacts_dir = Path(artifacts_dir or os.getenv("CREDIT_ARTIFACTS_DIR", DEFAULT_ARTIFACTS_DIR))
        self.model = joblib.load(self.artifacts_dir / "model.joblib")
        with open(self.artifacts_dir / "model_metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.features: list[str] = self.metadata["features"]
        self.threshold: float = float(self.metadata["threshold"])

        self.clients_features = pd.read_parquet(self.artifacts_dir / "clients_features.parquet")
        self.clients_info = pd.read_parquet(self.artifacts_dir / "clients_info.parquet")
        self.clients_features = self.clients_features.reindex(columns=self.features)

        # Probabilités pré-calculées pour l'échantillon de clients
        self.clients_proba = pd.Series(
            self.model.predict_proba(self.clients_features)[:, 1], index=self.clients_features.index
        )
        self._fit_neighbors()

    # ------------------------------------------------------------------ prédiction
    def decision(self, proba: float) -> str:
        """Crédit refusé si la probabilité de défaut atteint le seuil métier."""
        return "refusé" if proba >= self.threshold else "accordé"

    def _to_frame(self, features: dict[str, float | None]) -> pd.DataFrame:
        unknown = sorted(set(features) - set(self.features))
        if unknown:
            raise ValueError(f"Variables inconnues : {', '.join(unknown[:10])}")
        row = {name: features.get(name, np.nan) for name in self.features}
        return pd.DataFrame([row], columns=self.features).astype(float)

    def predict(self, features: dict[str, float | None], n_factors: int = 10) -> dict:
        """Prédit la probabilité de défaut d'un client décrit par ses variables.

        Les variables absentes sont considérées comme manquantes et imputées par le pipeline.
        """
        X = self._to_frame(features)
        proba = float(self.model.predict_proba(X)[0, 1])
        return {
            "probability": proba,
            "decision": self.decision(proba),
            "threshold": self.threshold,
            "factors": self.local_factors(X, n_factors),
        }

    # ------------------------------------------------------------------ explications
    def local_factors(self, X: pd.DataFrame, n: int = 10) -> list[dict]:
        """Contributions des variables à la décision pour un client.

        Pour une régression logistique, contribution = coefficient × valeur standardisée.
        Une contribution positive augmente le risque par rapport à un client moyen.
        """
        imputer = self.model.named_steps["imputer"]
        scaler = self.model.named_steps["scaler"]
        coef = self.model.named_steps["model"].coef_[0]
        z = scaler.transform(imputer.transform(X))[0]
        contributions = coef * z
        order = np.argsort(-np.abs(contributions))[:n]
        raw = X.iloc[0]
        return [
            {
                "feature": self.features[i],
                "label": feature_label(self.features[i]),
                "value": _clean(raw.iloc[i]),
                "contribution": float(contributions[i]),
                "effect": "augmente le risque" if contributions[i] > 0 else "diminue le risque",
            }
            for i in order
        ]

    def global_importance(self, n: int = 15) -> list[dict]:
        """Importance globale : coefficients de la régression (variables standardisées)."""
        coef = self.model.named_steps["model"].coef_[0]
        order = np.argsort(-np.abs(coef))[:n]
        return [
            {
                "feature": self.features[i],
                "label": feature_label(self.features[i]),
                "coefficient": float(coef[i]),
                "effect": "augmente le risque" if coef[i] > 0 else "diminue le risque",
            }
            for i in order
        ]

    # ------------------------------------------------------------------ clients
    def _fit_neighbors(self) -> None:
        """Prépare la recherche des clients similaires (âge, revenu, crédit, type de contrat)."""
        info = self.clients_info
        sim = pd.DataFrame({
            "age": info["age"],
            "log_revenu": np.log1p(info["revenu_annuel"]),
            "log_credit": np.log1p(info["montant_credit"]),
            "renouvelable": (info["type_contrat"] == "Crédit renouvelable").astype(float),
        })
        sim = sim.fillna(sim.median())
        self._sim_matrix = StandardScaler().fit_transform(sim)
        self._neighbors = NearestNeighbors(n_neighbors=min(N_SIMILAR + 1, len(sim))).fit(self._sim_matrix)

    def client_ids(self) -> list[int]:
        return [int(i) for i in self.clients_info.index]

    def has_client(self, client_id: int) -> bool:
        return client_id in self.clients_info.index

    def similar_clients(self, client_id: int) -> list[int]:
        """Identifiants des clients les plus proches (le client lui-même exclu)."""
        pos = self.clients_info.index.get_loc(client_id)
        _, idx = self._neighbors.kneighbors(self._sim_matrix[[pos]])
        ids = self.clients_info.index[idx[0]]
        return [int(i) for i in ids if i != client_id][:N_SIMILAR]

    def client_summary(self, client_id: int) -> dict:
        proba = float(self.clients_proba.loc[client_id])
        info = {k: _clean(v) for k, v in self.clients_info.loc[client_id].items()}
        return {"client_id": int(client_id), "probability": proba, "decision": self.decision(proba), **info}

    def list_clients(self, decision: str | None = None) -> list[dict]:
        rows = [self.client_summary(cid) for cid in self.clients_info.index]
        if decision:
            rows = [r for r in rows if r["decision"] == decision]
        return rows

    def client_detail(self, client_id: int, n_factors: int = 10) -> dict:
        X = self.clients_features.loc[[client_id]]
        return {
            **self.client_summary(client_id),
            "threshold": self.threshold,
            "factors": self.local_factors(X, n_factors),
            "similar_clients": self.similar_clients(client_id),
        }

    def model_info(self) -> dict:
        meta = self.metadata
        return {
            "model_name": meta["model_name"],
            "best_params": meta.get("best_params", {}),
            "threshold": self.threshold,
            "fn_cost": meta["fn_cost"],
            "fp_cost": meta["fp_cost"],
            "n_features": len(self.features),
            "test_metrics": meta.get("test_metrics", {}),
            "created_at": meta.get("created_at"),
            "global_importance": self.global_importance(),
        }


@lru_cache(maxsize=1)
def get_service() -> ScoringService:
    """Instance unique du service (chargée au premier appel)."""
    return ScoringService()
