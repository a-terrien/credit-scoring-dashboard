"""Tests des endpoints de l'API (client HTTP de test, sans serveur)."""


def test_racine_redirige_vers_la_documentation(api_client):
    response = api_client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


def test_health(api_client):
    response = api_client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["n_clients"] == 1000


def test_model_info(api_client):
    body = api_client.get("/api/model").json()
    assert 0 < body["threshold"] < 1
    assert body["fn_cost"] == 10 and body["fp_cost"] == 1
    assert body["test_metrics"]["auc"] <= 0.82  # au-delà : suspicion d'overfitting
    assert len(body["global_importance"]) == 15


def test_liste_des_clients(api_client):
    clients = api_client.get("/api/clients").json()
    assert len(clients) == 1000
    assert {"client_id", "probability", "decision", "age", "revenu_annuel"} <= set(clients[0])


def test_filtre_par_decision(api_client):
    refuses = api_client.get("/api/clients", params={"decision": "refusé"}).json()
    accordes = api_client.get("/api/clients", params={"decision": "accordé"}).json()
    assert len(refuses) + len(accordes) == 1000
    assert all(c["decision"] == "refusé" for c in refuses)


def test_filtre_invalide(api_client):
    assert api_client.get("/api/clients", params={"decision": "peut-être"}).status_code == 422


def test_fiche_client(api_client, client_ids):
    cid = client_ids["refusé"]
    body = api_client.get(f"/api/client/{cid}", params={"n_factors": 5}).json()
    assert body["client_id"] == cid
    assert body["decision"] == "refusé"
    assert body["probability"] >= body["threshold"]
    assert len(body["factors"]) == 5
    assert len(body["similar_clients"]) == 50


def test_client_inconnu(api_client):
    response = api_client.get("/api/client/1")
    assert response.status_code == 404
    assert "introuvable" in response.json()["detail"]


def test_nombre_de_facteurs_borne(api_client, client_ids):
    response = api_client.get(f"/api/client/{client_ids['accordé']}", params={"n_factors": 0})
    assert response.status_code == 422


def test_predict(api_client):
    response = api_client.post("/api/predict", json={"features": {"EXT_SOURCE_2": 0.2, "AMT_CREDIT": 900000}})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["decision"] in ("accordé", "refusé")
    assert body["factors"]


def test_predict_variable_inconnue(api_client):
    response = api_client.post("/api/predict", json={"features": {"FOO": 1}})
    assert response.status_code == 422
    assert "FOO" in response.json()["detail"]


def test_predict_requete_mal_formee(api_client):
    assert api_client.post("/api/predict", json={"features": {"AMT_CREDIT": "beaucoup"}}).status_code == 422
    assert api_client.post("/api/predict", json={}).status_code == 422


def test_documentation_disponible(api_client):
    assert api_client.get("/docs").status_code == 200
    assert "/api/predict" in api_client.get("/openapi.json").json()["paths"]
