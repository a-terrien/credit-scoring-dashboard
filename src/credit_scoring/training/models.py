"""Candidate models, hyperparameter grids, class imbalance handling and model choice.

Every algorithm is compared with the two ways of handling the class imbalance
(about 1 default for 11 good clients):

- SMOTE: synthetic defaults are created, inside the training folds only;
- class weighting: an error on a default weighs more during training, no data is created.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.preprocessing import StandardScaler

from credit_scoring.training.config import TrainingConfig

DUMMY = "Dummy (référence)"

# Hyperparameters refined around the best values, for the best algorithm only
REFINE = {
    "Régression logistique": ["model__C"],
    "Random Forest": ["model__max_depth", "model__min_samples_leaf"],
    "HistGradientBoosting": ["model__learning_rate", "model__max_leaf_nodes"],
}


def make_pipeline(model, random_state: int, scale: bool = False, sampling: bool = True) -> Pipeline:
    """imblearn pipeline: median imputation, optional scaling, optional SMOTE, then the model.

    The imblearn ``Pipeline`` applies SMOTE only when fitting, never when predicting,
    so the validation folds are never evaluated on synthetic clients.
    """
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    if sampling:
        steps.append(("sampling", SMOTE(random_state=random_state)))
    steps.append(("model", model))
    return Pipeline(steps)


def imbalance_methods(random_state: int) -> list[dict]:
    """The two ways of handling the imbalance, as grid fragments."""
    return [
        {"sampling": [SMOTE(random_state=random_state)], "model__class_weight": [None]},
        {"sampling": ["passthrough"], "model__class_weight": ["balanced"]},  # "passthrough" = no SMOTE
    ]


def with_imbalance(grid: dict, n_iter: int, random_state: int) -> list[dict]:
    """Draw ``n_iter`` hyperparameter combinations and test each one with SMOTE AND with weighting.

    Testing the same combinations with both methods makes the comparison fair.
    """
    n_iter = min(n_iter, len(ParameterGrid(grid)))
    sampled = list(ParameterSampler(grid, n_iter=n_iter, random_state=random_state))
    return [{**method, **{k: [v] for k, v in params.items()}}
            for method in imbalance_methods(random_state) for params in sampled]


def build_models(config: TrainingConfig) -> dict[str, dict]:
    """Algorithms to compare: pipeline, hyperparameter grid and number of parallel jobs."""
    rs = config.random_state

    def n(default: int) -> int:  # number of combinations drawn, optionally capped
        return default if config.max_trials is None else min(default, config.max_trials)

    models = {
        DUMMY: dict(  # always predicts the default rate: the baseline to beat
            pipe=make_pipeline(DummyClassifier(strategy="prior"), rs, sampling=False), grid=[{}], n_jobs=1),
        "Régression logistique": dict(
            pipe=make_pipeline(LogisticRegression(max_iter=1000), rs, scale=True),
            grid=with_imbalance({"model__C": [0.0003, 0.001, 0.01, 0.1, 1.0]}, n_iter=n(5), random_state=rs),
            n_jobs=3),
        "Random Forest": dict(
            pipe=make_pipeline(RandomForestClassifier(n_estimators=100 if not config.quick else 30, n_jobs=-1,
                                                      random_state=rs), rs),
            grid=with_imbalance({"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [20, 50, 100],
                                 "model__max_features": ["sqrt"]}, n_iter=n(4), random_state=rs),
            n_jobs=1),
        "HistGradientBoosting": dict(
            pipe=make_pipeline(HistGradientBoostingClassifier(early_stopping=True, random_state=rs), rs),
            grid=with_imbalance({"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31, 63],
                                 "model__l2_regularization": [0.0, 1.0], "model__max_iter": [150, 300]},
                                n_iter=n(4), random_state=rs),
            n_jobs=1),  # HistGradientBoosting already uses every CPU core
    }
    if config.models:
        unknown = set(config.models) - set(models)
        if unknown:
            raise ValueError(f"Modèles inconnus : {sorted(unknown)} (disponibles : {list(models)})")
        models = {name: spec for name, spec in models.items() if name in config.models}
    return models


def imbalance_method(params: dict) -> str:
    """Name of the imbalance method used by a combination of hyperparameters."""
    if "sampling" in params and not isinstance(params.get("sampling"), str):
        return "SMOTE"
    return "Pondération des classes" if params.get("model__class_weight") == "balanced" else "Aucune"


def readable_params(params: dict) -> dict:
    """Readable parameters (no Python objects) for logs and MLflow."""
    out = {"desequilibre": imbalance_method(params)}
    out.update({k.replace("model__", ""): v for k, v in params.items() if k not in ("sampling", "model__class_weight")})
    return out


def choose_best(res: pd.DataFrame, n_splits: int) -> int:
    """Best trial according to the business cost, with the one-standard-error rule ("1-SE rule").

    Rule of Breiman et al. (1984, CART), also in Hastie, Tibshirani and Friedman (2009,
    The Elements of Statistical Learning, section 7.10): keep the simplest solution whose
    cross-validation error is within one standard error of the best one,
    SE = s / sqrt(K), where s is the standard deviation of the K fold scores.

    Here the simplest solution is class weighting (no data created): SMOTE is kept only
    if it beats weighting by more than one standard error. scikit-learn computes the
    standard deviation dividing by K (not K - 1): s = std * sqrt(K / (K - 1)),
    hence SE = std / sqrt(K - 1).

    Args:
        res: ``cv_results_`` of a search as a DataFrame, plus a ``methode`` column.
        n_splits: number of cross-validation folds K.

    Returns:
        Index (row label) of the chosen trial.
    """
    cost = -res["mean_test_cout_metier"]  # scikit-learn stores minus the cost
    best = cost.idxmin()
    simple = res.index[res["methode"] != "SMOTE"]
    if res.loc[best, "methode"] == "SMOTE" and len(simple):
        best_simple = cost[simple].idxmin()
        standard_error = res.loc[best, "std_test_cout_metier"] / np.sqrt(n_splits - 1)
        if cost[best_simple] - cost[best] <= standard_error:
            best = best_simple
    return best


def around(value):
    """Neighbouring values of a hyperparameter, for the refinement search."""
    if isinstance(value, bool) or value is None:
        return [value]
    if isinstance(value, int):
        return sorted({max(2, int(round(value * f))) for f in (0.5, 1, 1.5)})
    if isinstance(value, float):
        return sorted({value * f for f in (0.33, 1, 3)}) if value > 0 else [0.0, 0.1, 0.5]
    return [value]
