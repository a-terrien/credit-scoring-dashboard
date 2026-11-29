"""Unit tests of the training building blocks: business cost, threshold, 1-SE rule, grids."""
import numpy as np
import pandas as pd
import pytest

from credit_scoring.training.config import PROJECT_ROOT, TrainingConfig
from credit_scoring.training.metrics import THRESHOLDS, best_threshold, cost_curve, decision_cost
from credit_scoring.training.models import (
    DUMMY,
    around,
    build_models,
    choose_best,
    imbalance_method,
    readable_params,
    with_imbalance,
)


def test_cout_metier_compte_10_fois_les_faux_negatifs():
    """One missed default (FN) costs 10, one refused good client (FP) costs 1."""
    y = np.array([1, 0, 0, 0])
    proba = np.array([0.2, 0.9, 0.1, 0.1])  # at 0.5: the default is missed, one good client refused
    assert decision_cost(y, proba, 0.5) == pytest.approx((10 * 1 + 1 * 1) / 4)


def test_courbe_de_cout_coherente_avec_le_cout_par_seuil():
    """The vectorised curve gives the same cost as the decisions taken threshold by threshold."""
    rng = np.random.default_rng(0)
    y, proba = rng.integers(0, 2, 300), rng.random(300)
    curve = cost_curve(y, proba)
    assert len(curve) == len(THRESHOLDS)
    for i in (0, 49, 98):
        assert curve[i] == pytest.approx(decision_cost(y, proba, THRESHOLDS[i]))


def test_seuil_optimal_sur_un_cas_separable():
    """When the classes are perfectly separated, the best threshold gives a zero cost."""
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold, cost = best_threshold(y, proba)
    assert cost == 0
    assert 0.3 < threshold <= 0.8


def cv_results(costs, stds, methods):
    """Minimal ``cv_results_`` table (scikit-learn stores minus the cost)."""
    return pd.DataFrame({"mean_test_cout_metier": -np.array(costs), "std_test_cout_metier": stds,
                         "methode": methods})


def test_regle_1se_garde_la_ponderation_si_l_ecart_est_faible():
    """SMOTE wins by 0.001 with SE = 0.0093 / sqrt(2) = 0.0066: weighting (simpler) is kept."""
    res = cv_results([0.5117, 0.5127], [0.0093, 0.0080], ["SMOTE", "Pondération des classes"])
    assert choose_best(res, n_splits=3) == 1


def test_regle_1se_garde_smote_s_il_gagne_nettement():
    """SMOTE wins by much more than one standard error: it is kept."""
    res = cv_results([0.48, 0.52], [0.005, 0.005], ["SMOTE", "Pondération des classes"])
    assert choose_best(res, n_splits=3) == 0


def test_chaque_combinaison_testee_avec_les_deux_methodes():
    """with_imbalance doubles the drawn combinations: once with SMOTE, once with weighting."""
    grid = with_imbalance({"model__C": [0.01, 0.1, 1.0]}, n_iter=2, random_state=42)
    assert len(grid) == 4
    methods = [imbalance_method({k: v[0] for k, v in g.items()}) for g in grid]
    assert methods.count("SMOTE") == 2 and methods.count("Pondération des classes") == 2


def test_parametres_lisibles():
    """Readable parameters contain no Python object and name the imbalance method."""
    params = {"sampling": "passthrough", "model__class_weight": "balanced", "model__C": 0.1}
    assert readable_params(params) == {"desequilibre": "Pondération des classes", "C": 0.1}


def test_valeurs_voisines_pour_l_affinage():
    """Refinement explores values around the chosen one."""
    assert around(31) == [16, 31, 46]
    assert around(0.1) == pytest.approx([0.033, 0.1, 0.3])
    assert around("sqrt") == ["sqrt"]


def test_selection_des_modeles_et_limite_des_essais():
    """A subset of algorithms can be chosen and the number of trials capped."""
    models = build_models(TrainingConfig(models=(DUMMY, "Régression logistique"), max_trials=1))
    assert list(models) == [DUMMY, "Régression logistique"]
    assert len(models["Régression logistique"]["grid"]) == 2  # 1 combination x 2 methods
    with pytest.raises(ValueError, match="inconnus"):
        build_models(TrainingConfig(models=("XGBoost",)))


def test_sans_promotion_le_modele_de_l_api_n_est_pas_touche():
    """By default the new model is a "challenger" exported outside artifacts/ (read by the API)."""
    config = TrainingConfig()
    assert config.alias == "challenger"
    assert config.resolved_output_dir == PROJECT_ROOT / "artifacts_candidate"
    promoted = TrainingConfig(promote=True)
    assert promoted.alias == "champion"
    assert promoted.resolved_output_dir == PROJECT_ROOT / "artifacts"


def version(n, model="HistGradientBoosting", threshold=0.5, cost=0.493, auc=0.785, **hyper):
    """Minimal description of a registered version, as built by versions.version_info."""
    return {"version": n, "model": model, "hyperparameters": {"desequilibre": "Pondération des classes", **hyper},
            "threshold": threshold, "n_train": "246005", "git_commit": None, "data_fingerprint": None,
            "metrics": {"test_cout_metier": cost, "test_auc": auc, "test_rappel_defauts": 0.69}}


def test_premiere_version():
    """The first version of a model has no predecessor."""
    from credit_scoring.training.versions import diff_versions

    assert diff_versions(None, version(1)) == ["première version enregistrée"]


def test_changements_entre_deux_versions():
    """Changed settings, threshold and metrics are listed (MLflow stores parameters as text)."""
    from credit_scoring.training.versions import diff_versions

    old = version(2, threshold=0.09, cost=0.493, learning_rate="0.05")
    new = version(3, threshold=0.5, cost=0.480, learning_rate="0.1")
    changes = diff_versions(old, new)
    assert "learning_rate : 0.05 → 0.1" in changes
    assert "seuil : 0.090 → 0.500" in changes
    assert any(c.startswith("coût métier test : 0.4930 → 0.4800") and "mieux" in c for c in changes)


def test_reentrainement_a_l_identique():
    """Same settings and results: the comparison says so explicitly."""
    from credit_scoring.training.versions import diff_versions

    assert "aucun changement" in diff_versions(version(1), version(2))[0]
