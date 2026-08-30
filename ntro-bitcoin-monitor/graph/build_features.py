"""
Driver: builds data/processed/features.parquet (Contract C) from
data/processed/transactions.parquet, entirely offline.

Real transactions.parquet schema differs from the nominal "Contract A"
spec this pipeline was designed against:
  - txid / primary_from_wallet / primary_to_wallet / primary_amount_btc
    stand in for tx_id / from_wallet / to_wallet / amount (renamed below).
  - There is no src_ip/dst_ip/src_port/dst_port on transactions.parquet at
    all -- those live in network_logs.parquet (many rows per txid). We take
    the first network-log row per txid (sorted by timestamp), matching how
    the repo's own transaction_network_map.parquet was built, as the
    transaction's "primary" network observation.
  - input_addresses/output_addresses/input_amounts/output_amounts ARE
    present and ARE JSON-encoded strings, matching the original spec.

GeoIP wallet aggregation rule (assumed, confirmed with the user):
  - country/asn = most frequent value among the IPs a wallet used AS SENDER
    (src_ip on rows where it's from_wallet); null if it's never a sender.
  - is_tor/is_vpn_hosting = True if ANY IP associated with the wallet in
    EITHER role matched -- sender's src_ip, or (per explicit user decision)
    the "receiver's" dst_ip, even though dst_ip in this dataset is really
    just an arbitrary P2P gossip peer unrelated to the receiving wallet,
    not a genuine receiver IP. Kept anyway to match the literal spec
    wording; known to be noisy for the receiver side.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from graph.build_graph import build_tx_graph
from graph.entity_resolution import resolve_entities
from graph.graph_features import compute_graph_features
from ml.features import compute_tx_stats

CONTRACT_A_COLUMNS_RENAME = {
    "txid": "tx_id",
    "primary_from_wallet": "from_wallet",
    "primary_to_wallet": "to_wallet",
    "primary_amount_btc": "amount",
}

JSON_LIST_COLUMNS = [
    "input_addresses",
    "output_addresses",
    "input_amounts",
    "output_amounts",
]

CONTRACT_C_COLUMNS = [
    "wallet_id",
    "avg_amount",
    "amount_variance",
    "avg_time_delta",
    "velocity_score",
    "country",
    "asn",
    "is_tor",
    "is_vpn_hosting",
    "in_degree",
    "out_degree",
    "cluster_id",
    "cluster_size",
    "dist_to_flagged_node",
]


def ingest_transactions(repo_root: Path, data_root: Path | None = None) -> pd.DataFrame:
    # data_root defaults to <repo>/data/processed; pass
    # <repo>/data/processed/adversarial to ingest the adversarial set instead.
    if data_root is None:
        data_root = repo_root / "data" / "processed"
    tx_path = data_root / "transactions.parquet"
    df = pd.read_parquet(tx_path)
    print(f"[ingest] loaded {tx_path}: shape={df.shape}")
    print(df.dtypes)

    df = df.rename(columns=CONTRACT_A_COLUMNS_RENAME)

    required = ["tx_id", "from_wallet", "to_wallet", "amount", "timestamp"] + JSON_LIST_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"transactions.parquet missing required columns after rename: {missing}")

    for col in JSON_LIST_COLUMNS:
        parsed = []
        for tx_id, raw in zip(df["tx_id"], df[col]):
            try:
                parsed.append(json.loads(raw))
            except (json.JSONDecodeError, TypeError) as e:
                raise ValueError(
                    f"Failed to parse column '{col}' as JSON for tx_id={tx_id!r}: "
                    f"raw value={raw!r} ({e})"
                )
        df[col] = parsed

    net_logs_path = data_root / "network_logs.parquet"
    net_logs = pd.read_parquet(net_logs_path)
    primary_net = (
        net_logs.sort_values("timestamp")
        .groupby("txid", as_index=False)
        .first()[["txid", "src_ip", "dst_ip", "src_port", "dst_port"]]
        .rename(columns={"txid": "tx_id"})
    )
    df = df.merge(primary_net, on="tx_id", how="left")
    print(
        f"[ingest] joined network_logs.parquet on tx_id: "
        f"{df['src_ip'].notna().sum()}/{len(df)} rows have src_ip, "
        f"{df['dst_ip'].notna().sum()}/{len(df)} rows have dst_ip"
    )

    sample = df.iloc[0]
    print(
        "[ingest] sample row parsed lists: "
        f"input_addresses={sample['input_addresses']} "
        f"output_addresses={sample['output_addresses']}"
    )

    return df


def compute_wallet_geoip(df: pd.DataFrame) -> pd.DataFrame:
    from enrichment.geoip_lookup import lookup_ip  # lazy: raises if .mmdb missing

    unique_ips = pd.unique(pd.concat([df["src_ip"], df["dst_ip"]]).dropna())
    ip_lookup = {ip: lookup_ip(ip) for ip in unique_ips}
    print(f"[geoip] looked up {len(ip_lookup)} unique IPs")

    universe = sorted(set(df["from_wallet"]) | set(df["to_wallet"]))
    country = {}
    asn = {}
    is_tor = {w: False for w in universe}
    is_vpn_hosting = {w: False for w in universe}

    sender_ips = df.dropna(subset=["src_ip"]).groupby("from_wallet")["src_ip"].apply(list)
    for wallet, ips in sender_ips.items():
        countries = [ip_lookup[ip]["country"] for ip in ips if ip_lookup[ip]["country"] is not None]
        asns = [ip_lookup[ip]["asn"] for ip in ips if ip_lookup[ip]["asn"] is not None]
        country[wallet] = pd.Series(countries).mode().iloc[0] if countries else None
        asn[wallet] = pd.Series(asns).mode().iloc[0] if asns else None
        if any(ip_lookup[ip]["is_tor"] or ip_lookup[ip]["is_vpn_hosting"] for ip in ips):
            is_tor[wallet] = is_tor[wallet] or any(ip_lookup[ip]["is_tor"] for ip in ips)
            is_vpn_hosting[wallet] = is_vpn_hosting[wallet] or any(
                ip_lookup[ip]["is_vpn_hosting"] for ip in ips
            )

    receiver_ips = df.dropna(subset=["dst_ip"]).groupby("to_wallet")["dst_ip"].apply(list)
    for wallet, ips in receiver_ips.items():
        if any(ip_lookup[ip]["is_tor"] for ip in ips):
            is_tor[wallet] = True
        if any(ip_lookup[ip]["is_vpn_hosting"] for ip in ips):
            is_vpn_hosting[wallet] = True

    out = pd.DataFrame(
        {
            "country": pd.Series(country),
            "asn": pd.Series(asn, dtype="Int64"),
            "is_tor": pd.Series(is_tor),
            "is_vpn_hosting": pd.Series(is_vpn_hosting),
        }
    )
    out.index.name = "wallet_id"
    return out.reindex(universe)


def build_features(repo_root: Path, data_root: Path | None = None) -> pd.DataFrame:
    if data_root is None:
        data_root = repo_root / "data" / "processed"
    df = ingest_transactions(repo_root, data_root)

    universe = pd.Index(sorted(set(df["from_wallet"]) | set(df["to_wallet"])), name="wallet_id")
    print(f"[assembly] wallet universe size: {len(universe)}")

    G = build_tx_graph(df)
    print(f"[graph] nodes={G.number_of_nodes()} edges={G.number_of_edges()} tx_rows={len(df)}")

    wallet_to_cluster, cluster_size_by_id = resolve_entities(df)
    print(f"[entity_resolution] total clusters: {len(cluster_size_by_id)}")
    print(pd.Series(list(cluster_size_by_id.values())).describe())

    gt_path = data_root / "ground_truth_DO_NOT_USE_AS_FEATURE.parquet"
    graph_feat = compute_graph_features(G, gt_path)

    tx_stats = compute_tx_stats(df)

    geoip_feat = compute_wallet_geoip(df)

    cluster_id = pd.Series(wallet_to_cluster, name="cluster_id").reindex(universe)
    cluster_size = cluster_id.map(cluster_size_by_id)

    out = pd.DataFrame(index=universe)
    out = out.join(tx_stats).join(geoip_feat).join(graph_feat)
    out["cluster_id"] = cluster_id
    out["cluster_size"] = cluster_size
    out = out.reset_index()

    out = out[CONTRACT_C_COLUMNS]

    assert out["wallet_id"].is_unique, "duplicate wallet_id in output"
    assert (out["in_degree"] >= 0).all(), "negative in_degree found"
    assert (out["out_degree"] >= 0).all(), "negative out_degree found"
    assert out["amount_variance"].notna().all(), "NaN in amount_variance"
    assert out["avg_amount"].notna().all(), "NaN in avg_amount"
    assert out["avg_time_delta"].notna().all(), "NaN in avg_time_delta"
    assert out["velocity_score"].notna().all(), "NaN in velocity_score"
    assert out["cluster_id"].notna().all(), "NaN in cluster_id"
    assert out["cluster_size"].notna().all(), "NaN in cluster_size"
    assert out["in_degree"].notna().all(), "NaN in in_degree"
    assert out["out_degree"].notna().all(), "NaN in out_degree"
    assert out["dist_to_flagged_node"].notna().all(), "NaN in dist_to_flagged_node"
    assert list(out.columns) == CONTRACT_C_COLUMNS, f"column mismatch: {list(out.columns)}"

    return out


if __name__ == "__main__":
    import argparse
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))

    parser = argparse.ArgumentParser(
        description="Build Contract C features.parquet (regular or adversarial set)."
    )
    parser.add_argument(
        "--adversarial",
        action="store_true",
        help="build against data/processed/adversarial/ instead of data/processed/",
    )
    args = parser.parse_args()

    data_root = repo_root / "data" / "processed"
    if args.adversarial:
        data_root = data_root / "adversarial"
    print(f"[main] data_root = {data_root}")

    features = build_features(repo_root, data_root)

    out_path = data_root / "features.parquet"
    features.to_parquet(out_path, index=False)
    print(f"[write] wrote {out_path}: shape={features.shape}")

    print("\n[verify] reloading fresh:")
    reloaded = pd.read_parquet(out_path)
    print(reloaded.shape)
    print(reloaded.dtypes)
    print(reloaded.describe(include="all"))
    print(reloaded.head())
