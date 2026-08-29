"""
Common-input-ownership heuristic: wallets co-spent as inputs in the same
transaction are merged into one entity, via networkx.connected_components.
Output: wallet_id -> entity_id mapping.

TODO: implement
"""
