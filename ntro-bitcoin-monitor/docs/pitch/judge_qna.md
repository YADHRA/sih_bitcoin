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
  -> Lead with the ADVERSARIAL set: ~95% precision / ~95% recall / ~0.95 F1
     against wallets specifically generated to evade detection (evasion
     patterns: structuring, dormant_activation, peeling_chain, etc. - see
     ml/artifacts/eval_report.json's per-pattern-type breakdown for the
     weakest spots, currently structuring at 80% recall and
     dormant_activation at 73%). This is the number that demonstrates
     generalization, not memorization.
     Regular held-out test sits at ~99.5-100% precision/recall -- don't
     lead with it, but if asked: it's genuine, not leakage. We verified
     this directly -- dist_to_flagged_node (a feature computed from a
     ground-truth-derived seed set) was the one plausible leakage
     candidate, so we removed it from both models and re-evaluated;
     regular-test precision/recall did not move. The real explanation is
     that this is template-generated synthetic data, so its criminal vs.
     normal patterns are more cleanly separable than real-world fraud --
     the adversarial set exists precisely to stress-test past that.
- Entities vs. identities?
  -> Resolves wallets into hidden actors/entities, not real-world legal
     identities -- no KYC data available. State this proactively.
- Isn't flagging Tor exit nodes penalizing legitimate privacy users?
  -> Tor is one weighted signal in the fused score, shown alongside other
     corroborating factors in the explanation -- never a standalone trigger.
