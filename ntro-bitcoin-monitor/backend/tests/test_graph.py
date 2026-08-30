"""GET /graph/{id}: Contract D shape, 2-hop cap, 404/422 paths."""


def _first_entity_id(client, auth_headers):
    return client.get("/alerts", headers=auth_headers).json()[0]["entity_id"]


def test_graph_requires_auth(client):
    resp = client.get("/graph/E001")
    assert resp.status_code == 401


def test_graph_malformed_id_422(client, auth_headers):
    resp = client.get("/graph/not-an-id", headers=auth_headers)
    assert resp.status_code == 422


def test_graph_unknown_valid_format_404(client, auth_headers):
    resp = client.get("/graph/E999999", headers=auth_headers)
    assert resp.status_code == 404


def test_graph_shape_matches_contract_d(client, auth_headers):
    entity_id = _first_entity_id(client, auth_headers)
    resp = client.get(f"/graph/{entity_id}", headers=auth_headers)
    assert resp.status_code == 200

    body = resp.json()
    assert set(body.keys()) == {"nodes", "edges"}

    for node in body["nodes"]:
        assert set(node.keys()) == {"id", "risk", "label"}
        assert node["risk"] in ("high", "normal")

    node_ids = {n["id"] for n in body["nodes"]}
    for edge in body["edges"]:
        assert set(edge.keys()) == {"source", "target", "amount", "timestamp"}
        # every edge endpoint must be one of the returned nodes - the
        # subgraph must never leak a node outside the 2-hop set.
        assert edge["source"] in node_ids
        assert edge["target"] in node_ids


def test_graph_never_returns_full_dataset(client, auth_headers):
    """A 2-hop neighborhood from a small entity must stay far smaller than
    the full 1494-wallet universe."""
    entity_id = _first_entity_id(client, auth_headers)
    resp = client.get(f"/graph/{entity_id}", headers=auth_headers)
    body = resp.json()
    assert len(body["nodes"]) < 1494
