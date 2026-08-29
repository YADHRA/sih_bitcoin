"""
FastAPI entrypoint.
Mounts routers:
  /alerts               -> ranked, deduplicated entity alert list
  /entity/{entity_id}    -> single entity detail
  /graph/{entity_id}     -> local subgraph (~2 hops) for Cytoscape.js

TODO: implement
"""
