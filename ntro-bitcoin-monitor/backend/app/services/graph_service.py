"""
GET /graph/{entity_id} support: 2-hop neighborhood extraction from the
in-memory NetworkX MultiDiGraph (never build/return the full graph), plus
node risk classification off the fused score.

Node risk threshold is imported from ml.evaluate so the "high" cutoff
matches the same 0.5 decision threshold the precision/recall numbers in
ml/artifacts/eval_report.json were computed at - one number, one place.
"""

from __future__ import annotations

import networkx as nx

from backend.app.services.scoring import ScoringService
from ml.evaluate import DECISION_THRESHOLD

RISK_THRESHOLD = DECISION_THRESHOLD


def _two_hop_nodes(graph: nx.MultiDiGraph, seed_wallets: list[str], hops: int = 2) -> set[str]:
    nodes = {w for w in seed_wallets if w in graph}
    frontier = set(nodes)
    for _ in range(hops):
        next_frontier: set[str] = set()
        for n in frontier:
            next_frontier.update(graph.predecessors(n))
            next_frontier.update(graph.successors(n))
        next_frontier -= nodes
        nodes.update(next_frontier)
        frontier = next_frontier
    return nodes


def build_subgraph_payload(
    graph: nx.MultiDiGraph,
    scoring: ScoringService,
    seed_wallets: list[str],
) -> dict:
    node_ids = _two_hop_nodes(graph, seed_wallets)
    sub = graph.subgraph(node_ids)

    nodes = []
    for wallet_id in sub.nodes():
        score = scoring.wallet_fused_score(wallet_id)
        risk = "high" if (score is not None and score >= RISK_THRESHOLD) else "normal"
        nodes.append({"id": wallet_id, "risk": risk, "label": f"Wallet {wallet_id}"})

    edges = []
    for u, v, data in sub.edges(data=True):
        ts = data.get("timestamp")
        timestamp = ts.strftime("%Y-%m-%dT%H:%M:%SZ") if ts is not None else None
        edges.append({
            "source": u,
            "target": v,
            "amount": float(data.get("amount", 0.0)),
            "timestamp": timestamp,
        })

    return {"nodes": nodes, "edges": edges}
