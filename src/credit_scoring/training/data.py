"""Load the feature table and split it into training, test and tuning sets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_scoring.training.config import TrainingConfig


@dataclass
class Datasets:
    """The splits used by the pipeline (``X_*`` are features, ``y_*`` the target)."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_tune: pd.DataFrame  # stratified subsample of the training set, for the searches
    y_tune: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(self.X_train.columns)


def load_features(config: TrainingConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Read the training table and return the features X and the target y.

    - infinite values (divisions by zero in the feature engineering) become NaN;
    - the identifier ``SK_ID_CURR`` is removed (it carries no information);
    - columns that are entirely empty are dropped;
    - features are stored as float32 to halve the memory used.
    """
    data = pd.read_parquet(config.train_path).replace([np.inf, -np.inf], np.nan)
    if config.quick:
        data = data.sample(n=min(config.quick_sample, len(data)), random_state=config.random_state)
    y = data["TARGET"].astype(int)
    X = data.drop(columns=["TARGET", "SK_ID_CURR"], errors="ignore")
    X = X.loc[:, X.notna().any()].astype("float32")
    return X, y


def split(X: pd.DataFrame, y: pd.Series, config: TrainingConfig) -> Datasets:
    """80 % training / 20 % test (stratified), plus a tuning subsample of the training set.

    The test set is used only once, at the very end, to evaluate the final model.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, stratify=y, random_state=config.random_state)
    X_tune, _, y_tune, _ = train_test_split(
        X_train, y_train, train_size=config.tune_fraction, stratify=y_train, random_state=config.random_state)
    return Datasets(X_train, X_test, y_train, y_test, X_tune, y_tune)


def leakage_report(datasets: Datasets, new_clients: pd.DataFrame | None, max_corr: float = 0.5) -> dict:
    """Simple data leakage checks.

    - no feature should be too correlated with the target (|corr| > ``max_corr``);
    - every feature must exist for the new clients (known at application time).
    """
    corr = datasets.X_train.corrwith(datasets.y_train.astype("float32")).dropna()
    suspects = sorted(corr[corr.abs() > max_corr].index)
    missing = sorted(set(datasets.feature_names) - set(new_clients.columns)) if new_clients is not None else []
    return {"max_abs_corr": float(corr.abs().max()) if len(corr) else 0.0,
            "suspects": suspects, "missing_for_new_clients": missing}
