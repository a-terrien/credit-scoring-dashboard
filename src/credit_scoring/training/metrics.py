"""Business cost and decision threshold.

A loan granted to a client who defaults (false negative) costs about 10 times more
than a good client who is refused (false positive). The business cost of a set of
decisions is therefore ``(fn_cost x FN + fp_cost x FP) / n``, the average cost per client.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import make_scorer

FN_COST, FP_COST = 10, 1
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)  # candidate thresholds 0.01, 0.02, ..., 0.99


def cost_curve(y_true, proba, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> np.ndarray:
    """Average business cost per client for every threshold of ``THRESHOLDS`` (vectorised).

    A client is refused (predicted "default") when ``proba >= threshold``.
    """
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(proba)[:, None]
    pred = p >= THRESHOLDS[None, :]  # (clients x thresholds) matrix of decisions
    fn = (~pred & y[:, None]).sum(axis=0)
    fp = (pred & ~y[:, None]).sum(axis=0)
    return (fn_cost * fn + fp_cost * fp) / len(y)


def best_threshold(y_true, proba, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> tuple[float, float]:
    """Threshold that minimises the business cost, and that minimum cost."""
    costs = cost_curve(y_true, proba, fn_cost, fp_cost)
    i = int(np.argmin(costs))
    return float(THRESHOLDS[i]), float(costs[i])


def business_cost(y_true, proba) -> float:
    """Business score: cost at the best threshold (the lower, the better)."""
    return best_threshold(y_true, proba)[1]


def decision_cost(y_true, proba, threshold: float, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> float:
    """Business cost of the decisions taken with one given threshold."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(proba) >= threshold
    return float((fn_cost * (~pred & y).sum() + fp_cost * (pred & ~y).sum()) / len(y))


# Metrics computed during cross-validation. The business cost is the one used to choose;
# scikit-learn maximises scores, hence greater_is_better=False (it stores minus the cost).
SCORING = {
    "cout_metier": make_scorer(business_cost, greater_is_better=False, response_method="predict_proba"),
    "auc": "roc_auc",
    "accuracy": "accuracy",
}
