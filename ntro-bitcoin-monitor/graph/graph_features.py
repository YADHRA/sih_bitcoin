"""
Graph-derived features per wallet: in_degree, out_degree, dist_to_flagged_node.

Seed-set bootstrap for dist_to_flagged_node: a fixed, reproducible sample of
known-criminal wallets from ground_truth.csv (read-only, seed selection
only -- no other column from that file enters the feature set), then a
single multi_source_dijkstra_path_length call on the undirected graph (not
a per-node/per-seed loop).

Unreachable wallets get -1 (sentinel distinguishing "no path exists" from
"distance 0" or a missing/null value) -- never confuse with a real distance.
"""

import pandas as pd
import networkx as nx

SEED_N = 10
SEED_RANDOM_STATE = 42


def compute_graph_features(G: nx.MultiDiGraph, ground_truth_path) -> pd.DataFrame:
    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())

    gt = pd.read_parquet(ground_truth_path)
    criminal_wallets = gt[gt["label"] == "criminal"]["wallet_id"]
    seeds = criminal_wallets.sample(n=SEED_N, random_state=SEED_RANDOM_STATE).tolist()
    seeds = [w for w in seeds if w in G.nodes()]
    print(f"[graph_features] seed wallets (n={len(seeds)}, random_state={SEED_RANDOM_STATE}): {seeds}")

    G_undirected = G.to_undirected()
    dist = nx.multi_source_dijkstra_path_length(G_undirected, seeds)

    rows = []
    for wallet in G.nodes():
        rows.append(
            {
                "wallet_id": wallet,
                "in_degree": in_degree.get(wallet, 0),
                "out_degree": out_degree.get(wallet, 0),
                "dist_to_flagged_node": dist.get(wallet, -1),
            }
        )
    return pd.DataFrame(rows).set_index("wallet_id")


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graph.build_features import ingest_transactions
    from graph.build_graph import build_tx_graph

    repo_root = Path(__file__).resolve().parent.parent
    df = ingest_transactions(repo_root)
    G = build_tx_graph(df)
    gt_path = repo_root / "data" / "processed" / "ground_truth_DO_NOT_USE_AS_FEATURE.parquet"
    feat = compute_graph_features(G, gt_path)

    n_unreachable = (feat["dist_to_flagged_node"] == -1).sum()
    print(f"unreachable (-1): {n_unreachable} / {len(feat)}")
    print(feat.describe())
