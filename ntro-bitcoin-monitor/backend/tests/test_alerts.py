"""GET /alerts: shape matches Contract D exactly, ranked descending,
auth-gated."""


def test_alerts_requires_auth(client):
    resp = client.get("/alerts")
    assert resp.status_code == 401


def test_alerts_rejects_wrong_key(client):
    resp = client.get("/alerts", headers={"Authorization": "Bearer wrong-key"})
    assert resp.status_code == 401


def test_alerts_shape_and_ranking(client, auth_headers):
    resp = client.get("/alerts", headers=auth_headers)
    assert resp.status_code == 200

    body = resp.json()
    assert isinstance(body, list)
    assert len(body) > 0

    for alert in body:
        assert set(alert.keys()) == {"entity_id", "risk_score", "wallet_count", "top_reason"}
        assert isinstance(alert["entity_id"], str)
        assert 0.0 <= alert["risk_score"] <= 1.0
        assert isinstance(alert["wallet_count"], int) and alert["wallet_count"] >= 1
        assert isinstance(alert["top_reason"], str) and alert["top_reason"]

    scores = [a["risk_score"] for a in body]
    assert scores == sorted(scores, reverse=True)
