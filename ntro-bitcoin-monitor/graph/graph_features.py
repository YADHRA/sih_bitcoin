"""
Graph-derived features per wallet/entity (substitute for GNN-learned
features): in/out-degree, entity/cluster size, distance to nearest
flagged node, fan-in/fan-out ratio, velocity.

Writes: data/processed/features.parquet
(fixed handoff path -- Person 4 -> Person 5)

TODO: implement
"""
