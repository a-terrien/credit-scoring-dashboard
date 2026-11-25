"""Tests du service de scoring : prédiction, décision, explications, clients similaires."""
import math

import numpy as np
import pytest

from credit_scoring.services.model import N_SIMILAR


def test_artefacts_coherents(service):
    assert len(service.features) == service.model.n_features_in_
    assert list(service.clients_features.columns) == service.features
    assert set(service.clients_features.index) == set(service.clients_info.index)
    assert 0 < service.threshold < 1


def test_probabilites_entre_0_et_1(service):
    proba = service.clients_proba
    assert proba.between(0, 1).all()
    assert proba.nunique() > 100  # le modèle discrimine vraiment les clients


@pytest.mark.parametrize("delta, attendu", [(-0.01, "accordé"), (0.0, "refusé"), (0.01, "refusé")])
def test_decision_selon_le_seuil(service, delta, attendu):
    """Crédit refusé dès que la probabilité atteint le seuil métier."""
    assert service.decision(service.threshold + delta) == attendu


def test_predict_variables_absentes_imputees(service):
    result = service.predict({})
    assert 0 <= result["probability"] <= 1
    assert result["decision"] in ("accordé", "refusé")
    assert result["threshold"] == service.threshold


def test_predict_variable_inconnue(service):
    with pytest.raises(ValueError, match="Variables inconnues"):
        service.predict({"VARIABLE_INEXISTANTE": 1.0})


def test_predict_identique_aux_clients(service, client_ids):
    """Envoyer les variables d'un client donne la même probabilité que sa fiche."""
    cid = client_ids["refusé"]
    row = service.clients_features.loc[cid]
    features = {k: (None if math.isnan(v) else float(v)) for k, v in row.items()}
    assert service.predict(features)["probability"] == pytest.approx(service.clients_proba.loc[cid])


def test_scores_externes_eleves_reduisent_le_risque(service):
    """Cohérence métier : de bons scores externes diminuent la probabilité de défaut."""
    mauvais = service.predict({"EXT_SOURCE_1": 0.1, "EXT_SOURCE_2": 0.1, "EXT_SOURCE_3": 0.1})
    bons = service.predict({"EXT_SOURCE_1": 0.9, "EXT_SOURCE_2": 0.9, "EXT_SOURCE_3": 0.9})
    assert bons["probability"] < mauvais["probability"]


def test_facteurs_locaux_expliquent_exactement_la_prediction(service, client_ids):
    """Propriété des valeurs SHAP : valeur de base + somme des contributions = logit de la probabilité."""
    cid = client_ids["accordé"]
    X = service.clients_features.loc[[cid]]
    factors = service.local_factors(X, n=len(service.features))
    logit = service.base_value + sum(f["contribution"] for f in factors)
    assert 1 / (1 + math.exp(-logit)) == pytest.approx(service.clients_proba.loc[cid], abs=1e-6)


def test_facteurs_tries_par_importance(service, client_ids):
    factors = service.client_detail(client_ids["accordé"], n_factors=10)["factors"]
    assert len(factors) == 10
    impacts = [abs(f["contribution"]) for f in factors]
    assert impacts == sorted(impacts, reverse=True)
    for f in factors:
        assert f["effect"] == ("augmente le risque" if f["contribution"] > 0 else "diminue le risque")


def test_clients_similaires(service, client_ids):
    cid = client_ids["accordé"]
    similar = service.similar_clients(cid)
    assert len(similar) == N_SIMILAR
    assert cid not in similar
    assert len(set(similar)) == N_SIMILAR
    assert all(service.has_client(s) for s in similar)


def test_resume_client_sans_nan(service):
    """Les valeurs manquantes sont renvoyées en None (JSON valide)."""
    for row in service.list_clients()[:200]:
        for value in row.values():
            assert not (isinstance(value, float) and np.isnan(value))


def test_importance_globale_triee(service):
    importance = service.global_importance(n=15)
    poids = [g["importance"] for g in importance]
    assert poids == sorted(poids, reverse=True)
    assert all(p >= 0 for p in poids)
    # les scores externes font partie des variables les plus influentes
    assert any(g["feature"].startswith("EXT_SOURCE") for g in importance[:3])
    ext2 = next(g for g in importance if g["feature"] == "EXT_SOURCE_2")
    assert ext2["effect"] == "une valeur élevée diminue le risque"
