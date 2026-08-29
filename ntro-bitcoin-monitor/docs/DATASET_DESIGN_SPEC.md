# Bitcoin Investigation Dataset — Research-Grade Design Spec (v2)

Reviewed as: NTRO/SIH Grand Finale jury pass on the *existing* v1 dataset (9.4/10), upgraded to close the realism, typology-coverage, and explainability gaps. This is a **design document only** — no CSVs are regenerated until this is approved.

---

## 1. Folder Structure

```
synthetic_dataset/
├── blockchain/
│   ├── wallets.csv
│   ├── transactions.csv
│   └── ground_truth.csv              # never fed to ML
├── network/
│   ├── network_logs.csv
│   ├── ip_metadata.csv
│   └── tor_nodes.csv
├── mapping/
│   └── transaction_network_map.csv
├── adversarial/                       # NEW — fully separate, held-out only
│   ├── wallets.csv
│   ├── transactions.csv
│   ├── network_logs.csv
│   └── ground_truth.csv               # never used for training, eval-only
└── processed/                         # preprocessing OUTPUT, not raw input
    ├── wallets.parquet
    ├── transactions.parquet
    ├── network_logs.parquet
    ├── ip_metadata.parquet
    ├── transaction_network_map.parquet
    ├── ground_truth_DO_NOT_USE_AS_FEATURE.parquet
    └── unified_dataset.parquet        # correlated/enriched view, built AT preprocessing time
```

**Key rule preserved:** blockchain and network layers stay physically separate raw files. `unified_dataset.parquet` is a *derived* preprocessing output (joins done via `transaction_network_map`), never a raw input — this is what satisfies "correlation happens later" without contradicting "don't combine into one CSV."

---

## 2. Schemas

### `blockchain/wallets.csv`
| Column | Type | Notes |
|---|---|---|
| `wallet_id` | str, **PK** | bech32-style synthetic address |
| `wallet_type` | enum | `personal`, `merchant`, `exchange`, `mining_pool`, `otc_broker`, `criminal` |
| `created_at` | datetime UTC | first-seen |
| `last_active_at` | datetime UTC | most recent tx involving this wallet |
| `dormancy_days` | int, derived | `last_active - created`, used for dormant-activation typology |
| `typical_script_type` | enum | wallet's preferred script (P2WPKH/P2PKH/P2SH/P2TR) |
| `avg_tx_size_btc` | float | rough behavioral baseline, used to make deviations detectable |

### `blockchain/transactions.csv` (UTXO — unchanged structure, kept from v1)
`txid` (PK), `timestamp`, `input_addresses[]` (FK→wallets), `input_amounts[]`, `output_addresses[]` (FK→wallets), `output_amounts[]`, `fee_btc`, `script_type`, `primary_from_wallet`, `primary_to_wallet`, `primary_amount_btc`.
No typology label anywhere in this file — **zero leakage** into the file the model actually sees.

### `blockchain/ground_truth.csv` — upgraded
| Column | Type | Notes |
|---|---|---|
| `wallet_id` | str, **PK/FK** | → wallets |
| `label` | enum | `normal` / `criminal` |
| `pattern_type` | enum | one of the 8 typologies below, or `none` |
| `cluster_id` | str | groups wallets belonging to one laundering operation |
| `reason` | str | plain-English evidence sentence, e.g. *"Forwarded 96% of received funds within 40 seconds, 3 hops, all via Tor-associated IPs"* |
| `confidence` | float 0–1 | soft label — some synthetic criminal behavior is deliberately borderline (esp. adversarial-adjacent), so binary ground truth would misrepresent real investigative uncertainty |

### `network/network_logs.csv` — upgraded
`log_id` (PK), `txid` (FK→transactions), `timestamp`, `src_ip`, `src_port`, `dst_ip`, `dst_port`, `protocol`, `connection_duration_ms` **(new)**, `node_version` **(new, optional — e.g. `/Satoshi:25.0.0/`, useful as a weak fingerprinting feature)**.

### `network/ip_metadata.csv` — upgraded
`ip_address` (PK), `country`, `asn`, `isp` **(new)**, `hosting_provider` **(new, str or null)**, `is_vpn`, `is_tor_exit`, `is_cloud_provider` **(new — separate signal from generic VPN/hosting)**, `latitude`/`longitude` **(new, optional)**.

### `network/tor_nodes.csv`
Unchanged — subset of `ip_metadata` where `is_tor_exit = true`.

### `mapping/transaction_network_map.csv`
Unchanged — `txid` (FK), `ip_address` (FK), one primary correlation row per tx.

### `adversarial/*` — new, structurally identical to the blockchain/network schemas above, but:
- Generated with the **same 8 typologies**, deliberately mutated to evade the heuristics the model will likely learn (see §5.5).
- Physically separate folder. Never touched during training — used only as a final held-out generalization check.

---

## 3. Relationships (PK/FK map)

```
wallets.wallet_id  ──┬──< transactions.input_addresses[]  (many-to-many via JSON list)
                      └──< transactions.output_addresses[]
transactions.txid  ──< network_logs.txid
transactions.txid  ──< transaction_network_map.txid
network_logs.src_ip / dst_ip ──> ip_metadata.ip_address
transaction_network_map.ip_address ──> ip_metadata.ip_address
wallets.wallet_id  ──< ground_truth.wallet_id (1:1)
tor_nodes.ip_address ⊂ ip_metadata.ip_address
```

---

## 4. Validation Rules

- No orphan `txid` in any direction (tx↔network_logs↔mapping).
- Every input/output address resolves to a known `wallet_id`.
- `sum(input_amounts) == sum(output_amounts) + fee_btc` for every tx (UTXO invariant).
- No duplicate PKs anywhere (`txid`, `wallet_id`, `ip_address`, `log_id`).
- `last_active_at >= created_at` for every wallet; `dormancy_days >= 0`.
- `confidence ∈ [0, 1]`.
- Every `wallet_id` in `ground_truth.csv` exists in `wallets.csv` and vice versa.
- Adversarial files validated with the *same* rule set, independently — they must never share a `wallet_id` or `txid` with the main dataset.

---

## 5. Generation Logic

### 5.1 Normal behavior
Lifecycle-based, not just random pairs: `salary inflow → bills/shopping outflow → savings → occasional merchant/exchange interaction`, with realistic idle gaps (days–weeks) and lognormal amount distribution (small transactions common, large rare — matches real BTC volume skew).

### 5.2 Criminal typologies (8)
| # | Typology | Core mechanic |
|---|---|---|
| 1 | Fan-In | N wallets → 1 collector, tight time window |
| 2 | Fan-Out | 1 wallet → N wallets, tight time window |
| 3 | Peeling chain | Each hop forwards 90–98%, peels off a small remainder |
| 4 | Mixer-like | Many inputs → 1–2 intermediate hop wallets → randomized delayed, decorrelated-amount outputs |
| 5 | Rapid pass-through | Receive → forward within seconds/minutes, 1 hop |
| 6 | Circular | A→B→C→D→A, amount decays only by cumulative fees |
| 7 | Dormant activation | Long inactivity (`dormancy_days` high) → sudden burst of transactions |
| 8 | Structuring/smurfing | One large amount split into many sub-threshold transfers across multiple wallets |

Each typology gets its own `cluster_id` namespace and writes a matching `reason` string into ground truth, generated from the actual parameters used (not templated after the fact) — e.g. peeling chain's reason is built from the real peel percentage and hop count of that specific cluster.

### 5.3 Network layer generation
Typology-linked IP behavior, not uniform random:
- Mixer / rapid pass-through → high Tor/VPN probability.
- Dormant activation → reactivation often from a **new, geographically distant** IP vs. the wallet's historical IPs (a genuine investigative signal).
- Structuring → each sub-transfer gets a distinct `src_ip`/session (device/IP rotation signal).

### 5.4 Ground truth design
As schema above — `reason` + `confidence` turn ground truth into something usable for both accuracy validation *and* qualitative jury demonstration ("here's a labeled example and why it was labeled that way").

### 5.5 Adversarial set design
Same 8 typologies, deliberately weakened signal:
- Long randomized delays before forwarding (defeats speed-based heuristics)
- Only 2 outputs instead of many (defeats fan-out thresholds)
- Amounts sampled from the *normal* wallet distribution (defeats amount-outlier heuristics)
- Normal-looking transaction frequency (defeats burst detection)
Purpose: if the GNN/XGBoost still catches these, that's your strongest jury argument — proof of generalization, not memorized rules.

---

## 6. Why Each File Exists

| File | Reason it exists |
|---|---|
| `wallets.csv` | Node identity + lifecycle metadata — the "who" |
| `transactions.csv` | UTXO ground truth of value movement — the "what/how much" |
| `ground_truth.csv` | Hidden validation oracle — proves accuracy without leaking into training |
| `network_logs.csv` | The network-layer correlation signal the problem statement explicitly requires |
| `ip_metadata.csv` | Enables GeoIP/ASN/Tor enrichment (stage 3) |
| `tor_nodes.csv` | Fast-path lookup, avoids re-deriving Tor status repeatedly |
| `transaction_network_map.csv` | The literal blockchain↔network correlation join key |
| `adversarial/*` | Generalization proof, kept out of training to avoid contaminating the "does it really work" test |
| `processed/unified_dataset.parquet` | Feature-ready joined view for GNN/XGBoost, built *after* raw sources are validated separately |

---

## 7. Downstream Usage Map

| File | Preprocessing | Neo4j | Entity Resolution | GraphSAGE | IsolationForest/XGBoost | Dashboard |
|---|---|---|---|---|---|---|
| wallets.csv | clean/validate | Wallet nodes | wallet attrs | node features | tabular features | entity profile panel |
| transactions.csv | UTXO validate, UTC | Transaction nodes + edges | co-spend heuristic input | edge weights | tabular features | evidence sub-graph |
| ground_truth.csv | held separate | — | — | — | XGBoost training labels only | accuracy metric only |
| network_logs.csv | UTC, validate | IP nodes + edges | IP co-occurrence heuristic | node features | tabular features | evidence sub-graph |
| ip_metadata.csv | join for enrichment | ASN/Country nodes | shared-infra confidence weighting | node features | tabular features | geo panel |
| transaction_network_map.csv | join key | edge builder | — | — | — | — |
| adversarial/* | separate pipeline run | separate graph | — | held-out eval only | held-out eval only | "generalization proof" demo screen |

---

## 8. AI-Readiness (computed at feature-engineering time, not stored raw — avoids redundancy/leakage)
Fan-in/out counts, tx frequency, avg forwarding delay, wallet age, counterparty count, volume stats, temporal behavior, geo diversity, network (IP/ASN) diversity, graph component size, degree, betweenness, clustering coefficient — all derived from the raw tables above during node-feature preparation (stage 6), never pre-baked into the raw CSVs.

## 9. Graph Readiness (Neo4j)
**Nodes:** Wallet, Transaction, IP, ASN, Country
**Edges:** `Wallet→Transaction` (input), `Transaction→Wallet` (output), `IP→Transaction`, `IP→ASN`, `ASN→Country`

---

## 10. Jury Self-Rating (of this design, pre-implementation)

**9.5/10.** This closes the three real gaps in v1: typology coverage (4→8), wallet realism (flat→6 typed roles with lifecycle), and ground truth usefulness (binary label→reasoned, confidence-scored). What's still open, honestly:
- This is a spec, not data yet — actual generation quality depends on faithful implementation of §5.
- `confidence` values need a defensible generation rule (not just random 0.6–0.95) or a skeptical judge will ask how it was derived.
- Adversarial set effectiveness is only provable *after* you run detection against it — it's a promise until then.
- Scale (wallet/tx counts) isn't fixed in this spec — depends on how much time you have left before demo.

---

**Before I regenerate `generate_dataset.py`/`preprocess.py` against this spec** — this is a meaningfully bigger rewrite than the last patch (8 typologies vs. 4, new wallet types, adversarial pipeline, confidence scoring). Confirm this design looks right, and tell me your remaining time budget so I scope the wallet/tx counts sensibly, then I'll implement it.
