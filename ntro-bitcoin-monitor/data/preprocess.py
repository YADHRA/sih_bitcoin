"""
Stage 2 - Ingestion & normalization (v2).
Validates and cleans the MAIN dataset, writes processed/*.parquet, and
builds processed/unified_dataset.parquet - a correlated, feature-ready
view joined via transaction_network_map at THIS stage (raw sources stay
separate). The adversarial/ set is validated identically but kept in
its own processed/adversarial/ subfolder - never merged with main.
Run: python preprocess.py
"""

import json
import os
import pandas as pd

BASE = os.path.dirname(__file__)


def load_universe(root):
    bdir = os.path.join(root, "blockchain")
    ndir = os.path.join(root, "network")
    mdir = os.path.join(root, "mapping")
    return {
        "wallets": pd.read_csv(os.path.join(bdir, "wallets.csv")),
        "tx": pd.read_csv(os.path.join(bdir, "transactions.csv")),
        "ground_truth": pd.read_csv(os.path.join(bdir, "ground_truth.csv")),
        "net_logs": pd.read_csv(os.path.join(ndir, "network_logs.csv")),
        "ip_meta": pd.read_csv(os.path.join(ndir, "ip_metadata.csv")),
        "tor_nodes": pd.read_csv(os.path.join(ndir, "tor_nodes.csv")),
        "tx_ip_map": pd.read_csv(os.path.join(mdir, "transaction_network_map.csv")),
    }


def to_utc(df, col):
    df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def _safe_json_list(x):
    try:
        v = json.loads(x)
        return v if isinstance(v, list) else None
    except (TypeError, ValueError):
        return None


def validate_and_clean(u, label):
    print(f"\n--- validating {label} ---")
    wallets, tx, gt = u["wallets"], u["tx"], u["ground_truth"]
    net_logs, ip_meta, tor_nodes, tx_ip_map = u["net_logs"], u["ip_meta"], u["tor_nodes"], u["tx_ip_map"]

    wallets = wallets.dropna(subset=["wallet_id"])
    wallets = to_utc(wallets, "created_at")
    wallets = to_utc(wallets, "last_active_at")
    wallets = wallets.drop_duplicates(subset="wallet_id")

    required_tx_cols = ["txid", "input_addresses", "output_addresses",
                         "input_amounts", "output_amounts", "script_type"]
    before = len(tx)
    tx = tx.dropna(subset=required_tx_cols)
    if before != len(tx):
        print(f"  dropped {before - len(tx)} tx with missing required fields")
    tx = to_utc(tx, "timestamp")
    tx = tx.drop_duplicates(subset="txid")

    for col in ["input_addresses", "output_addresses", "input_amounts", "output_amounts"]:
        parsed = tx[col].apply(_safe_json_list)
        bad = parsed.isna()
        if bad.any():
            print(f"  dropping {bad.sum()} tx with malformed {col}")
        tx = tx[~bad]

    in_sum = tx["input_amounts"].apply(lambda x: sum(json.loads(x)))
    out_sum = tx["output_amounts"].apply(lambda x: sum(json.loads(x)))
    imbalance = (in_sum - out_sum - tx["fee_btc"]).abs() > 1e-6
    if imbalance.any():
        print(f"  WARNING: {imbalance.sum()} tx fail UTXO balance check (kept, flagged)")
    tx["utxo_balanced"] = ~imbalance

    net_logs = net_logs.dropna(subset=["txid", "src_ip", "dst_ip", "src_port", "dst_port"])
    net_logs = to_utc(net_logs, "timestamp")

    ip_meta = ip_meta.dropna(subset=["ip_address"]).drop_duplicates(subset="ip_address")
    tx_ip_map = tx_ip_map.dropna(subset=["txid", "ip_address"])

    known_wallets = set(wallets["wallet_id"])
    def _has_unknown(addr_list_json):
        return any(a not in known_wallets for a in json.loads(addr_list_json))
    unknown_in = tx["input_addresses"].apply(_has_unknown)
    unknown_out = tx["output_addresses"].apply(_has_unknown)
    if unknown_in.any() or unknown_out.any():
        print(f"  WARNING: {unknown_in.sum()} tx unknown input addr, {unknown_out.sum()} unknown output addr")

    orphan_net = ~net_logs["txid"].isin(tx["txid"])
    if orphan_net.any():
        print(f"  WARNING: {orphan_net.sum()} network_logs rows reference unknown txid")

    print(f"  clean: wallets={len(wallets)} tx={len(tx)} net_logs={len(net_logs)} "
          f"ip_meta={len(ip_meta)} map={len(tx_ip_map)}")

    return {"wallets": wallets, "tx": tx, "ground_truth": gt, "net_logs": net_logs,
            "ip_meta": ip_meta, "tor_nodes": tor_nodes, "tx_ip_map": tx_ip_map}


def build_unified(u):
    """Feature-ready correlated view: one row per transaction, enriched with
    its primary network observation and that IP's GeoIP metadata. This is
    the ONLY place blockchain and network layers are joined - raw files
    stay separate, this is a derived preprocessing output."""
    tx = u["tx"].copy()
    joined = tx.merge(u["tx_ip_map"], on="txid", how="left")
    joined = joined.merge(u["ip_meta"], on="ip_address", how="left")
    return joined


def write_processed(u, unified, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    u["wallets"].to_parquet(os.path.join(out_dir, "wallets.parquet"), index=False)
    u["tx"].to_parquet(os.path.join(out_dir, "transactions.parquet"), index=False)
    u["net_logs"].to_parquet(os.path.join(out_dir, "network_logs.parquet"), index=False)
    u["ip_meta"].to_parquet(os.path.join(out_dir, "ip_metadata.parquet"), index=False)
    u["tor_nodes"].to_parquet(os.path.join(out_dir, "tor_nodes.parquet"), index=False)
    u["tx_ip_map"].to_parquet(os.path.join(out_dir, "transaction_network_map.parquet"), index=False)
    u["ground_truth"].to_parquet(os.path.join(out_dir, "ground_truth_DO_NOT_USE_AS_FEATURE.parquet"), index=False)
    unified.to_parquet(os.path.join(out_dir, "unified_dataset.parquet"), index=False)


if __name__ == "__main__":
    main_raw = load_universe(BASE)
    main_clean = validate_and_clean(main_raw, "MAIN")
    main_unified = build_unified(main_clean)
    write_processed(main_clean, main_unified, os.path.join(BASE, "processed"))

    adv_raw = load_universe(os.path.join(BASE, "adversarial"))
    adv_clean = validate_and_clean(adv_raw, "ADVERSARIAL")
    adv_unified = build_unified(adv_clean)
    write_processed(adv_clean, adv_unified, os.path.join(BASE, "processed", "adversarial"))

    print("\nDONE. processed/ (main) and processed/adversarial/ (held-out) written.")
