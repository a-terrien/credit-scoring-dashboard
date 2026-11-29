"""Tests of the scoring service: prediction, decision, explanations, similar clients."""
import math

import numpy as np
import pytest

from credit_scoring.services.model import N_SIMILAR


def test_artefacts_coherents(service):
    """The model, the metadata and the client files describe the same features and clients."""
    assert len(service.features) == service.model.n_features_in_
    assert list(service.clients_features.columns) == service.features
    assert set(service.clients_features.index) == set(service.clients_info.index)
    assert 0 < service.threshold < 1


def test_probabilites_entre_0_et_1(service):
    """Predicted probabilities are valid and actually vary between clients."""
    proba = service.clients_proba
    assert proba.between(0, 1).all()
    assert proba.nunique() > 100  # the model really discriminates between clients


@pytest.mark.parametrize("delta, attendu", [(-0.01, "accordé"), (0.0, "refusé"), (0.01, "refusé")])
def test_decision_selon_le_seuil(service, delta, attendu):
    """The loan is refused as soon as the probability reaches the business threshold."""
    assert service.decision(service.threshold + delta) == attendu


def test_predict_variables_absentes_imputees(service):
    """With no feature at all, missing values are imputed and a valid answer is returned."""
    result = service.predict({})
    assert 0 <= result["probability"] <= 1
    assert result["decision"] in ("accordé", "refusé")
    assert result["threshold"] == service.threshold


def test_predict_variable_inconnue(service):
    """An unknown feature name is rejected."""
    with pytest.raises(ValueError, match="Variables inconnues"):
        service.predict({"VARIABLE_INEXISTANTE": 1.0})


def test_predict_identique_aux_clients(service, client_ids):
    """Sending a client's features gives the same probability as their pre-computed record."""
    cid = client_ids["refusé"]
    row = service.clients_features.loc[cid]
    features = {k: (None if math.isnan(v) else float(v)) for k, v in row.items()}
    assert service.predict(features)["probability"] == pytest.approx(service.clients_proba.loc[cid])


def test_scores_externes_eleves_reduisent_le_risque(service):
    """Business sanity check: good external scores lower the default probability."""
    mauvais = service.predict({"EXT_SOURCE_1": 0.1, "EXT_SOURCE_2": 0.1, "EXT_SOURCE_3": 0.1})
    bons = service.predict({"EXT_SOURCE_1": 0.9, "EXT_SOURCE_2": 0.9, "EXT_SOURCE_3": 0.9})
    assert bons["probability"] < mauvais["probability"]


def test_facteurs_locaux_expliquent_exactement_la_prediction(service, client_ids):
    """SHAP additivity: base value + sum of the contributions = logit of the probability."""
    cid = client_ids["accordé"]
    X = service.clients_features.loc[[cid]]
    factors = service.local_factors(X, n=len(service.features))
    logit = service.base_value + sum(f["contribution"] for f in factors)
    assert 1 / (1 + math.exp(-logit)) == pytest.approx(service.clients_proba.loc[cid], abs=1e-6)


def test_facteurs_tries_par_importance(service, client_ids):
    """Local factors are sorted by |contribution| and their effect matches the sign."""
    factors = service.client_detail(client_ids["accordé"], n_factors=10)["factors"]
    assert len(factors) == 10
    impacts = [abs(f["contribution"]) for f in factors]
    assert impacts == sorted(impacts, reverse=True)
    for f in factors:
        assert f["effect"] == ("augmente le risque" if f["contribution"] > 0 else "diminue le risque")


def test_clients_similaires(service, client_ids):
    """50 distinct similar clients, all in the sample, the client itself excluded."""
    cid = client_ids["accordé"]
    similar = service.similar_clients(cid)
    assert len(similar) == N_SIMILAR
    assert cid not in similar
    assert len(set(similar)) == N_SIMILAR
    assert all(service.has_client(s) for s in similar)


def test_resume_client_sans_nan(service):
    """Missing values are returned as None (valid JSON)."""
    for row in service.list_clients()[:200]:
        for value in row.values():
            assert not (isinstance(value, float) and np.isnan(value))


def test_importance_globale_triee(service):
    """Global importance is sorted, non-negative and consistent with domain knowledge."""
    importance = service.global_importance(n=15)
    poids = [g["importance"] for g in importance]
    assert poids == sorted(poids, reverse=True)
    assert all(p >= 0 for p in poids)
    # the external scores are among the most influential features
    assert any(g["feature"].startswith("EXT_SOURCE") for g in importance[:3])
    ext2 = next(g for g in importance if g["feature"] == "EXT_SOURCE_2")
    assert ext2["effect"] == "une valeur élevée diminue le risque"
