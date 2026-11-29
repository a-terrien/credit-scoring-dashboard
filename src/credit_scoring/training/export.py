"""Export the model and a client sample in the format read by the API (``ScoringService``).

The deployed API has no access to the local MLflow database: it reads these files,
copied into its Docker image.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

# Raw columns of application_test.csv used to describe the clients in the dashboard
INFO_COLUMNS = ["SK_ID_CURR", "CODE_GENDER", "NAME_CONTRACT_TYPE", "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT",
                "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
                "OCCUPATION_TYPE", "DAYS_BIRTH", "DAYS_EMPLOYED", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]


def save_model(model, metadata: dict, output_dir: Path) -> None:
    """Write ``model.joblib`` and ``model_metadata.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    metadata = {**metadata, "sklearn_version": sklearn.__version__,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(output_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def client_info(raw: pd.DataFrame) -> pd.DataFrame:
    """Readable information (French labels, years instead of days) from the raw application columns."""
    raw = raw.set_index("SK_ID_CURR")
    return pd.DataFrame({
        "genre": raw["CODE_GENDER"].map({"F": "Femme", "M": "Homme"}),
        "age": (-raw["DAYS_BIRTH"] / 365.25).round(1),
        # 365243 days is the dataset's code for "not employed"
        "anciennete_emploi": (-raw["DAYS_EMPLOYED"].replace(365243, np.nan) / 365.25).round(1),
        "type_contrat": raw["NAME_CONTRACT_TYPE"].map({"Cash loans": "Prêt personnel",
                                                       "Revolving loans": "Crédit renouvelable"}),
        "nb_enfants": raw["CNT_CHILDREN"],
        "revenu_annuel": raw["AMT_INCOME_TOTAL"],
        "montant_credit": raw["AMT_CREDIT"],
        "annuite": raw["AMT_ANNUITY"],
        "prix_bien": raw["AMT_GOODS_PRICE"],
        "education": raw["NAME_EDUCATION_TYPE"],
        "situation_familiale": raw["NAME_FAMILY_STATUS"],
        "logement": raw["NAME_HOUSING_TYPE"],
        "profession": raw["OCCUPATION_TYPE"],
        "voiture": raw["FLAG_OWN_CAR"].map({"Y": "Oui", "N": "Non"}),
        "proprietaire": raw["FLAG_OWN_REALTY"].map({"Y": "Oui", "N": "Non"}),
    })


def save_clients(new_clients: pd.DataFrame, raw_csv: Path, feature_names: list[str], output_dir: Path,
                 n_clients: int, random_state: int) -> int:
    """Write a random sample of new clients (no TARGET): model features + readable information.

    Returns:
        Number of clients exported.
    """
    sample = new_clients.sample(n=min(n_clients, len(new_clients)), random_state=random_state)
    features = (sample.set_index("SK_ID_CURR").reindex(columns=feature_names)
                .replace([np.inf, -np.inf], np.nan).astype("float32"))
    features.to_parquet(output_dir / "clients_features.parquet")

    raw = pd.read_csv(raw_csv, usecols=INFO_COLUMNS)
    raw = raw[raw["SK_ID_CURR"].isin(features.index)]
    client_info(raw).reindex(features.index).to_parquet(output_dir / "clients_info.parquet")
    return len(features)
