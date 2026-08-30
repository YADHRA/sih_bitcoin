"""Auth, audit logging, and file-integrity hashing."""

import json

from backend.app.security import AUDIT_LOG_PATH


def test_missing_auth_header_401(client):
    resp = client.get("/alerts")
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_malformed_auth_header_401(client, auth_headers):
    resp = client.get("/alerts", headers={"Authorization": "Basic notbearer"})
    assert resp.status_code == 401


def test_integrity_endpoint_requires_auth(client):
    resp = client.get("/internal/integrity")
    assert resp.status_code == 401


def test_integrity_endpoint_reports_all_three_hashes(client, auth_headers):
    resp = client.get("/internal/integrity", headers=auth_headers)
    assert resp.status_code == 200
    hashes = resp.json()["hashes"]
    assert set(hashes) == {"xgb_model", "isolation_forest_artifact", "features_parquet"}
    for digest in hashes.values():
        assert len(digest) == 64  # sha256 hex digest length
        int(digest, 16)  # valid hex


def test_audit_log_records_every_contract_d_request(client, auth_headers):
    entity_id = client.get("/alerts", headers=auth_headers).json()[0]["entity_id"]
    client.get(f"/entity/{entity_id}", headers=auth_headers)
    client.get(f"/graph/{entity_id}", headers=auth_headers)
    client.get("/entity/E999999", headers=auth_headers)  # 404, still audited

    assert AUDIT_LOG_PATH.exists()
    lines = AUDIT_LOG_PATH.read_text().strip().splitlines()
    entries = [json.loads(line) for line in lines[-4:]]

    paths_and_status = [(e["path"], e["status"]) for e in entries]
    assert ("/alerts", 200) in paths_and_status
    assert (f"/entity/{entity_id}", 200) in paths_and_status
    assert (f"/graph/{entity_id}", 200) in paths_and_status
    assert ("/entity/E999999", 404) in paths_and_status

    for e in entries:
        assert set(e.keys()) == {
            "timestamp", "method", "path", "path_params", "caller", "status", "duration_ms",
        }
        assert e["caller"] != "unauthenticated"
