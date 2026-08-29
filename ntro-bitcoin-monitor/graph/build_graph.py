"""
Builds the transaction graph as a NetworkX DiGraph.
Nodes: wallets, transactions, IPs. Edges: wallet->transaction (input),
transaction->wallet (output), wallet/transaction->IP (observed_from).
Source: data/processed/unified_dataset.parquet (+ enrichment output).

TODO: implement
"""
