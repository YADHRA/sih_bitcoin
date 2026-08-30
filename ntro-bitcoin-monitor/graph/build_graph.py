"""
Transaction graph: nodes = wallets, edges = one per transaction
(from_wallet -> to_wallet), attrs: amount, timestamp, tx_id.

Real data has 27 repeated (from_wallet, to_wallet) pairs across 3032 rows
(41 extra duplicate edges beyond first occurrence) -- a plain DiGraph would
silently collapse those into one edge. Using MultiDiGraph instead so every
transaction stays its own edge, since each amount/timestamp matters
individually for financial monitoring.
"""

import networkx as nx


def build_tx_graph(df) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    for row in df.itertuples(index=False):
        G.add_edge(
            row.from_wallet,
            row.to_wallet,
            amount=row.amount,
            timestamp=row.timestamp,
            tx_id=row.tx_id,
        )
    return G


if __name__ == "__main__":
    import pandas as pd
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graph.build_features import ingest_transactions

    repo_root = Path(__file__).resolve().parent.parent
    df = ingest_transactions(repo_root)
    G = build_tx_graph(df)
    print(f"nodes={G.number_of_nodes()} edges={G.number_of_edges()} rows={len(df)}")
