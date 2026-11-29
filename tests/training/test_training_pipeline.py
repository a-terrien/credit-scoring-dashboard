"""End-to-end test of the training pipeline on a small synthetic dataset (a few seconds).

The pipeline runs every step (comparison, 1-SE rule, refinement, threshold, MLflow
registry, export) with a temporary MLflow database, then the exported files are
loaded by the API's ScoringService: the pipeline output is exactly what the API needs.
"""
import json

import numpy as np
import pandas as pd
import pytest

from credit_scoring.training.__main__ import parse_args
from credit_scoring.training.config import TrainingConfig
from credit_scoring.training.export import INFO_COLUMNS
from credit_scoring.training.models import DUMMY


def synthetic_tables(n_train=800, n_new=120, seed=0):
    """Fake feature tables (with / without TARGET) and the raw application CSV of the new clients."""
    rng = np.random.default_rng(seed)

    def features(n, start_id):
        df = pd.DataFrame({"SK_ID_CURR": np.arange(start_id, start_id + n),
                           "EXT_SOURCE_2": rng.random(n), "AMT_CREDIT": rng.normal(5e5, 1e5, n),
                           **{f"F{i}": rng.normal(size=n) for i in range(6)}})
        df.loc[rng.random(n) < 0.1, "F0"] = np.nan  # some missing values, imputed by the pipeline
        return df

    train = features(n_train, 100000)
    logit = -2.6 - 3 * (train["EXT_SOURCE_2"] - 0.5) + 0.8 * train["F1"]
    train["TARGET"] = (rng.random(n_train) < 1 / (1 + np.exp(-logit))).astype(int)  # ~ 8-10 % defaults
    new = features(n_new, 200000)
    raw = pd.DataFrame({
        "SK_ID_CURR": new["SK_ID_CURR"], "CODE_GENDER": rng.choice(["F", "M"], n_new),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n_new),
        "CNT_CHILDREN": rng.integers(0, 3, n_new), "AMT_INCOME_TOTAL": rng.normal(2e5, 5e4, n_new),
        "AMT_CREDIT": new["AMT_CREDIT"], "AMT_ANNUITY": rng.normal(2.5e4, 5e3, n_new),
        "AMT_GOODS_PRICE": new["AMT_CREDIT"] * 0.9, "NAME_EDUCATION_TYPE": "Higher education",
        "NAME_FAMILY_STATUS": "Married", "NAME_HOUSING_TYPE": "House / apartment", "OCCUPATION_TYPE": "Managers",
        "DAYS_BIRTH": -rng.integers(20 * 365, 65 * 365, n_new), "DAYS_EMPLOYED": -rng.integers(0, 10 * 365, n_new),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n_new), "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n_new),
    })[INFO_COLUMNS]
    return train, new, raw


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Run the pipeline once (temporary files and MLflow database) and return config + summary."""
    from credit_scoring.training.pipeline import run_training

    tmp = tmp_path_factory.mktemp("training")
    train, new, raw = synthetic_tables()
    train.to_parquet(tmp / "train.parquet")
    new.to_parquet(tmp / "new.parquet")
    raw.to_csv(tmp / "application_test.csv", index=False)
    config = TrainingConfig(
        train_path=tmp / "train.parquet", new_clients_path=tmp / "new.parquet",
        raw_new_clients_csv=tmp / "application_test.csv", output_dir=tmp / "export",
        tracking_uri=f"sqlite:///{tmp / 'mlflow.db'}", artifact_root=tmp / "mlartifacts",
        models=(DUMMY, "Régression logistique"), max_trials=1, tune_fraction=0.5, oof_folds=3, n_clients=100,
    )
    return config, run_training(config)


def test_le_pipeline_bat_le_modele_de_reference(trained):
    """The chosen model is the logistic regression and it beats the dummy baseline."""
    _, result = trained
    assert result["best_name"] == "Régression logistique"
    costs = result["comparison"].set_index("Modèle")["Coût métier (CV)"]
    assert costs["Régression logistique"] < costs[DUMMY]
    assert 0 < result["threshold"] < 1
    assert result["metrics"]["test_auc"] > 0.6


def test_tableau_smote_ponderation_complet(trained):
    """Both imbalance methods are evaluated for the compared algorithm."""
    _, result = trained
    lr = result["imbalance"].query("Modèle == 'Régression logistique'")
    assert set(lr["Méthode"]) == {"SMOTE", "Pondération des classes"}


def test_modele_enregistre_dans_le_registre_mlflow(trained):
    """A new version exists in the registry with the alias "challenger" and its threshold tag."""
    from mlflow import MlflowClient

    config, result = trained
    client = MlflowClient(tracking_uri=config.tracking_uri)
    version = client.get_model_version_by_alias(config.registered_model, "challenger")
    assert str(version.version) == result["version"]
    assert version.tags["seuil"] == f"{result['threshold']:.2f}"


def test_export_lisible_par_l_api(trained):
    """The API service loads the exported files and scores the exported clients."""
    from credit_scoring.services.model import ScoringService

    config, result = trained
    folder = config.resolved_output_dir
    assert {p.name for p in folder.iterdir()} == {"model.joblib", "model_metadata.json",
                                                  "clients_features.parquet", "clients_info.parquet"}
    metadata = json.loads((folder / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata["mlflow"]["alias"] == "challenger" and metadata["fn_cost"] == 10

    service = ScoringService(folder)
    assert len(service.client_ids()) == result["n_clients"] == 100
    assert service.threshold == pytest.approx(result["threshold"])
    assert "sampling" not in service.model.named_steps  # SMOTE removed from the served model
    answer = service.predict({"EXT_SOURCE_2": 0.9})
    assert 0 <= answer["probability"] <= 1 and answer["factors"]


def test_options_de_la_ligne_de_commande():
    """The command line exposes the quick mode and the promotion, both off by default."""
    args = parse_args([])
    assert not args.quick and not args.promote
    args = parse_args(["--quick", "--promote", "--models", "Random Forest", "--max-trials", "2"])
    assert args.quick and args.promote and args.models == ["Random Forest"] and args.max_trials == 2
