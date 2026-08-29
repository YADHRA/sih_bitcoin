# Judge Q&A cheat sheet
- Where does real IP data for Bitcoin transactions come from?
  -> Bitcoin's blockchain carries no IP data; assumes NTRO-operated network
     sensors/P2P-crawling infrastructure supply the correlation feed -- this
     system is the analysis layer on top, not a claim to generate it.
- Why NetworkX instead of Neo4j?
  -> Deliberate prototype-speed decision for the hackathon timeline; zero
     setup overhead, handles demo-scale data in memory; architecture is
     designed to migrate to Neo4j for production persistence/scale.
- Why no GNN?
  -> XGBoost is a fully trained, evaluated model -- satisfies "working
     model, not rules" on its own. Graph-derived features (degree, cluster
     size, etc.) computed via NetworkX substitute for what a GNN would
     learn automatically.
- What's your actual accuracy?
  -> Report precision/recall/F1 (not just accuracy) on both the regular
     held-out test set (expect ~95%+) AND the adversarial set (expect a
     real drop -- that drop is the credible number, proving generalization).
- Entities vs. identities?
  -> Resolves wallets into hidden actors/entities, not real-world legal
     identities -- no KYC data available. State this proactively.
- Isn't flagging Tor exit nodes penalizing legitimate privacy users?
  -> Tor is one weighted signal in the fused score, shown alongside other
     corroborating factors in the explanation -- never a standalone trigger.
