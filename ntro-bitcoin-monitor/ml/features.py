"""
Per-wallet transaction-stat features: avg_amount, amount_variance,
avg_time_delta, velocity_score. Aggregated across ALL of a wallet's
appearances (sender + receiver, explicitly both).

velocity_score -- pinned definition (this was left open in the spec, so
this exact definition was flagged back and confirmed): for each of a
wallet's receive events at time t, sum its outgoing amounts within 1 hour
after t, divide by the amount received in that event, average across all
receive events, cap at 1.0 (a wallet forwarding more than it received in
the window is capped rather than left unbounded -- it's still "fully
passed through", not "extra suspicious" by this metric). Wallets that
never receive get 0.
"""

import numpy as np
import pandas as pd


def compute_tx_stats(df: pd.DataFrame) -> pd.DataFrame:
    out_df = df[["from_wallet", "amount", "timestamp"]].rename(
        columns={"from_wallet": "wallet_id"}
    )
    in_df = df[["to_wallet", "amount", "timestamp"]].rename(
        columns={"to_wallet": "wallet_id"}
    )
    combined = pd.concat([out_df, in_df], ignore_index=True)

    universe = pd.Index(sorted(set(df["from_wallet"]) | set(df["to_wallet"])), name="wallet_id")

    avg_amount = combined.groupby("wallet_id")["amount"].mean().reindex(universe)
    amount_variance = combined.groupby("wallet_id")["amount"].var().reindex(universe).fillna(0)

    def _mean_consecutive_gap_seconds(ts):
        ts_sorted = np.sort(ts.values)
        if len(ts_sorted) < 2:
            return 0.0
        diffs = np.diff(ts_sorted) / np.timedelta64(1, "s")
        return float(diffs.mean())

    avg_time_delta = (
        combined.groupby("wallet_id")["timestamp"]
        .apply(_mean_consecutive_gap_seconds)
        .reindex(universe)
        .fillna(0.0)
    )

    out_groups = {}
    for wid, g in out_df.groupby("wallet_id"):
        ts = g["timestamp"].values
        amt = g["amount"].values
        order = np.argsort(ts)
        out_groups[wid] = (ts[order], amt[order])

    velocity = {}
    for wid, g in in_df.groupby("wallet_id"):
        ts_out, amt_out = out_groups.get(
            wid, (np.array([], dtype="datetime64[ns]"), np.array([]))
        )
        ratios = []
        for t, r_amt in zip(g["timestamp"].values, g["amount"].values):
            window_end = t + np.timedelta64(1, "h")
            mask = (ts_out > t) & (ts_out <= window_end)
            outgoing_sum = amt_out[mask].sum()
            ratio = outgoing_sum / r_amt if r_amt != 0 else 0.0
            ratios.append(min(ratio, 1.0))
        velocity[wid] = float(np.mean(ratios)) if ratios else 0.0

    velocity_score = pd.Series(velocity, name="velocity_score").reindex(universe).fillna(0.0)

    return pd.DataFrame(
        {
            "avg_amount": avg_amount,
            "amount_variance": amount_variance,
            "avg_time_delta": avg_time_delta,
            "velocity_score": velocity_score,
        }
    )


if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from graph.build_features import ingest_transactions

    repo_root = Path(__file__).resolve().parent.parent
    df = ingest_transactions(repo_root)
    feat = compute_tx_stats(df)
    print(feat.describe())
    print(feat.isna().sum())

    gt = pd.read_parquet(repo_root / "data" / "processed" / "ground_truth_DO_NOT_USE_AS_FEATURE.parquet")
    passthrough = gt[gt["pattern_type"] == "rapid_passthrough"]["wallet_id"].head(5)
    for w in passthrough:
        if w in feat.index:
            print(f"rapid_passthrough wallet {w}: velocity_score={feat.loc[w, 'velocity_score']:.3f}")
