"""Scoring service: loads the model, computes predictions and explains them.

The artifacts are produced by the training pipeline (``credit_scoring.training``,
or the notebook ``09_models.ipynb``) in the ``artifacts/`` folder. The folder can be
changed with the ``CREDIT_ARTIFACTS_DIR`` environment variable:

- ``model.joblib``: scikit-learn pipeline (imputation, optional scaling, estimator);
- ``model_metadata.json``: decision threshold, business costs, feature list, metrics;
- ``clients_features.parquet``: model features for the sample of clients;
- ``clients_info.parquet``: human-readable information about the same clients.

This module is shared by the API (which serves it over HTTP) and the tests.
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

# <project root>/artifacts (this file is src/credit_scoring/services/model.py)
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / "artifacts"
N_SIMILAR = 50  # size of the "similar clients" comparison group
SIMILARITY_COLUMNS = ["age", "revenu_annuel", "montant_credit", "type_contrat"]


def _clean(value):
    """Convert numpy scalars and NaN into JSON-friendly Python values (NaN -> None)."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    return value


class ScoringService:
    """Load the artifacts once and answer every request made by the API.

    Everything that is expensive (loading the model, scoring the client sample,
    building the SHAP explainer and the nearest-neighbour index) is done once,
    in the constructor, so that each API call stays fast.
    """

    def __init__(self, artifacts_dir: str | Path | None = None):
        # Priority: explicit argument > environment variable > default folder
        self.artifacts_dir = Path(artifacts_dir or os.getenv("CREDIT_ARTIFACTS_DIR", DEFAULT_ARTIFACTS_DIR))
        self.model = joblib.load(self.artifacts_dir / "model.joblib")
        with open(self.artifacts_dir / "model_metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.features: list[str] = self.metadata["features"]
        self.threshold: float = float(self.metadata["threshold"])

        self.clients_features = pd.read_parquet(self.artifacts_dir / "clients_features.parquet")
        self.clients_info = pd.read_parquet(self.artifacts_dir / "clients_info.parquet")
        # Make sure the columns are in the exact order the model was trained on
        self.clients_features = self.clients_features.reindex(columns=self.features)

        # Default probabilities pre-computed once for the whole client sample
        self.clients_proba = pd.Series(
            self.model.predict_proba(self.clients_features)[:, 1], index=self.clients_features.index
        )
        self._init_explainer()
        self._fit_neighbors()

    # ------------------------------------------------------------------ prediction
    def decision(self, proba: float) -> str:
        """Business rule: the loan is refused as soon as the default probability reaches the threshold."""
        return "refusé" if proba >= self.threshold else "accordé"

    def _to_frame(self, features: dict[str, float | None]) -> pd.DataFrame:
        """Turn a ``{feature: value}`` dict into a one-row DataFrame in the model's column order.

        Raises ``ValueError`` for unknown feature names (the API turns it into a 422 error).
        Missing features become NaN and are imputed by the pipeline.
        """
        unknown = sorted(set(features) - set(self.features))
        if unknown:
            raise ValueError(f"Variables inconnues : {', '.join(unknown[:10])}")
        row = {name: features.get(name, np.nan) for name in self.features}
        return pd.DataFrame([row], columns=self.features).astype(float)

    def predict(self, features: dict[str, float | None], n_factors: int = 10) -> dict:
        """Predict the default probability of a client described by their features.

        Features that are not provided are treated as missing and imputed by the pipeline.
        Returns the probability, the decision, the threshold and the ``n_factors`` main
        explanatory factors.
        """
        X = self._to_frame(features)
        proba = float(self.model.predict_proba(X)[0, 1])
        return {
            "probability": proba,
            "decision": self.decision(proba),
            "threshold": self.threshold,
            "factors": self.local_factors(X, n_factors),
        }

    # ------------------------------------------------------------------ explanations
    def _init_explainer(self) -> None:
        """Prepare the computation of feature contributions (SHAP values).

        The pipeline is split into a preprocessing part (imputation, optional scaling)
        and a final estimator:

        - linear model (logistic regression): the SHAP value of a feature is exactly
          ``coefficient x (scaled value - mean)``; since scaled features are centred,
          it is simply ``coefficient x scaled value``;
        - tree-based model (HistGradientBoosting, random forest...): ``shap.TreeExplainer``
          computes exact SHAP values from the structure of the trees.

        In both cases contributions are expressed in log-odds: a positive contribution
        increases the default risk compared with the "average" client.
        """
        self._preprocess = self.model[:-1]  # every pipeline step except the estimator
        self._estimator = self.model[-1]
        self._coef = getattr(self._estimator, "coef_", None)  # only linear models have coef_
        self._tree_explainer = None
        if self._coef is None:
            import shap  # lazy import: not needed for a linear model

            self._tree_explainer = shap.TreeExplainer(self._estimator)
        self._global = None  # global importance, computed lazily then cached

    @property
    def base_value(self) -> float:
        """Score (log-odds) of the "average" client: the starting point of the contributions."""
        if self._coef is not None:
            return float(self._estimator.intercept_[0])
        expected = np.atleast_1d(self._tree_explainer.expected_value)
        return float(expected[-1])  # last entry = positive class (default)

    def explain_method(self) -> str:
        """Human-readable name of the explanation method (shown in the dashboard)."""
        if self._coef is not None:
            return "coefficients × valeurs standardisées (SHAP linéaire)"
        return "SHAP (TreeExplainer)"

    def _contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Matrix (clients x features) of SHAP contributions, in log-odds."""
        Z = np.asarray(self._preprocess.transform(X), dtype=float)
        if self._coef is not None:
            return Z * self._coef[0]
        values = self._tree_explainer.shap_values(Z)
        # The output shape depends on the shap version and the model: normalise it
        if isinstance(values, list):  # older versions: one matrix per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # (clients, features, classes)
            values = values[:, :, 1]
        return values

    def local_factors(self, X: pd.DataFrame, n: int = 10) -> list[dict]:
        """The ``n`` features that weigh the most in the decision for one client (local importance).

        Factors are sorted by absolute contribution. A positive contribution increases
        the risk compared with an average client.
        """
        contributions = self._contributions(X)[0]
        order = np.argsort(-np.abs(contributions))[:n]  # largest |contribution| first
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
        """Global importance: mean of |SHAP values| over the client sample.

        The direction tells the effect of a *high* value of the feature: it is given by
        the sign of the correlation between the feature value and its contribution.
        The result is cached because it requires SHAP values for every client.
        """
        if self._global is None:
            shap_values = self._contributions(self.clients_features)
            importance = np.abs(shap_values).mean(axis=0)
            values = self.clients_features.to_numpy(dtype=float)
            direction = np.zeros(len(self.features))
            for j in range(len(self.features)):
                ok = ~np.isnan(values[:, j])  # ignore missing values
                # A correlation needs a few points and some variance on both sides
                if ok.sum() > 2 and values[ok, j].std() > 0 and shap_values[ok, j].std() > 0:
                    direction[j] = np.corrcoef(values[ok, j], shap_values[ok, j])[0, 1]
            self._global = (importance, direction)
        importance, direction = self._global
        order = np.argsort(-importance)[:n]
        return [
            {
                "feature": self.features[i],
                "label": feature_label(self.features[i]),
                "importance": float(importance[i]),
                "effect": "une valeur élevée augmente le risque" if direction[i] > 0
                else "une valeur élevée diminue le risque",
            }
            for i in order
        ]

    # ------------------------------------------------------------------ clients
    def _fit_neighbors(self) -> None:
        """Build the "similar clients" search (age, income, credit amount, contract type).

        Income and credit amount are log-transformed (very skewed), every column is
        standardised so that each criterion weighs the same, and a k-nearest-neighbours
        index is fitted once.
        """
        info = self.clients_info
        sim = pd.DataFrame({
            "age": info["age"],
            "log_revenu": np.log1p(info["revenu_annuel"]),
            "log_credit": np.log1p(info["montant_credit"]),
            "renouvelable": (info["type_contrat"] == "Crédit renouvelable").astype(float),
        })
        sim = sim.fillna(sim.median())
        self._sim_matrix = StandardScaler().fit_transform(sim)
        # +1 because the nearest neighbour of a client is the client itself
        self._neighbors = NearestNeighbors(n_neighbors=min(N_SIMILAR + 1, len(sim))).fit(self._sim_matrix)

    def client_ids(self) -> list[int]:
        """Identifiers (SK_ID_CURR) of every client in the sample."""
        return [int(i) for i in self.clients_info.index]

    def has_client(self, client_id: int) -> bool:
        """True if the client belongs to the sample served by the API."""
        return client_id in self.clients_info.index

    def similar_clients(self, client_id: int) -> list[int]:
        """Identifiers of the closest clients (the client itself excluded)."""
        pos = self.clients_info.index.get_loc(client_id)
        _, idx = self._neighbors.kneighbors(self._sim_matrix[[pos]])
        ids = self.clients_info.index[idx[0]]
        return [int(i) for i in ids if i != client_id][:N_SIMILAR]

    def client_summary(self, client_id: int) -> dict:
        """Probability, decision and descriptive information for one client."""
        proba = float(self.clients_proba.loc[client_id])
        info = {k: _clean(v) for k, v in self.clients_info.loc[client_id].items()}
        return {"client_id": int(client_id), "probability": proba, "decision": self.decision(proba), **info}

    def list_clients(self, decision: str | None = None) -> list[dict]:
        """Summaries of every client, optionally filtered on the decision ("accordé" / "refusé")."""
        rows = [self.client_summary(cid) for cid in self.clients_info.index]
        if decision:
            rows = [r for r in rows if r["decision"] == decision]
        return rows

    def client_detail(self, client_id: int, n_factors: int = 10) -> dict:
        """Full client record: summary + threshold + explanatory factors + similar clients."""
        X = self.clients_features.loc[[client_id]]
        return {
            **self.client_summary(client_id),
            "threshold": self.threshold,
            "factors": self.local_factors(X, n_factors),
            "similar_clients": self.similar_clients(client_id),
        }

    def model_info(self) -> dict:
        """Model card: name, hyperparameters, threshold, costs, test metrics, global importance."""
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
            "explanation_method": self.explain_method(),
            "global_importance": self.global_importance(),
        }


@lru_cache(maxsize=1)
def get_service() -> ScoringService:
    """Single shared instance of the service, created on first use (FastAPI dependency)."""
    return ScoringService()
