"""GET /entity/{id}: Contract D shape, 404 for unknown, 422 for malformed."""


def _first_entity_id(client, auth_headers):
    return client.get("/alerts", headers=auth_headers).json()[0]["entity_id"]


def test_entity_requires_auth(client):
    resp = client.get("/entity/E001")
    assert resp.status_code == 401


def test_entity_malformed_id_422(client, auth_headers):
    for bad_id in ("abc", "E-1", "E", "e001", "E12a"):
        resp = client.get(f"/entity/{bad_id}", headers=auth_headers)
        assert resp.status_code == 422, f"expected 422 for {bad_id!r}, got {resp.status_code}"


def test_entity_unknown_valid_format_404(client, auth_headers):
    resp = client.get("/entity/E999999", headers=auth_headers)
    assert resp.status_code == 404


def test_entity_shape_matches_contract_d(client, auth_headers):
    entity_id = _first_entity_id(client, auth_headers)
    resp = client.get(f"/entity/{entity_id}", headers=auth_headers)
    assert resp.status_code == 200

    body = resp.json()
    assert set(body.keys()) == {"entity_id", "risk_score", "wallets", "explanation", "shap_top_features"}
    assert body["entity_id"] == entity_id
    assert 0.0 <= body["risk_score"] <= 1.0
    assert isinstance(body["wallets"], list) and len(body["wallets"]) >= 1
    assert isinstance(body["explanation"], str) and body["explanation"]
    assert body["explanation"].endswith(".")

    assert isinstance(body["shap_top_features"], list) and len(body["shap_top_features"]) > 0
    for feat in body["shap_top_features"]:
        assert set(feat.keys()) == {"feature", "impact"}
        assert isinstance(feat["impact"], float)
