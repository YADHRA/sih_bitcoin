"""
Full-universe live scoring: loads the persisted XGBoost + IsolationForest
artifacts and scores EVERY wallet in data/processed/features.parquet (not
just the held-out regular_test/adversarial_test slices ml/evaluate.py
reports on - the API needs a risk score for every entity, so this scores the
whole production wallet population once at startup).

Entities: each entity_id IS the wallet-clustering cluster_id already present
in features.parquet (produced by graph/entity_resolution.py's
common-input-ownership heuristic - e.g. "E001"). An entity's risk_score is
the MAX fused_score across its member wallets (worst-case: a cluster is
"high risk" if any one of its wallets is) - documented assumption, not
specified by Contract D itself. SHAP/explanation for an entity are taken
from its highest-scoring ("representative") wallet.

Never touches ground_truth - this is pure inference over features only.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import xgboost as xgb

from explainability import sentence_templates, shap_explain
from ml import features as ml_features
from ml import fuse_scores, isolation_forest as ifmod


@dataclasses.dataclass
class EntityScore:
    entity_id: str
    wallets: list[str]
    risk_score: float
    representative_wallet: str
    shap_top_features: list[dict]
    feature_contributions: list[dict]  # every FEATURE_COL: {feature, impact, value, median}
    explanation: str
    top_reason: str


class ScoringService:
    def __init__(self, xgb_model_path: str, if_artifact_path: str, features_path: str):
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(xgb_model_path)
        self.if_artifact = ifmod.load_artifact(if_artifact_path)
        self.explainer = shap_explain.build_explainer(self.xgb_model)

        self.features_df = pd.read_parquet(features_path)
        missing = [c for c in ml_features.FEATURE_COLS if c not in self.features_df.columns]
        if missing:
            raise ValueError(f"{features_path} missing required columns: {missing}")

        self._score_wallets()
        self._build_entity_index()
        # Precomputed once at startup - SHAP is too expensive to redo per
        # request for every hit on /alerts.
        self._entity_score_cache: dict[str, EntityScore] = {
            eid: self._compute_entity_score(eid) for eid in self._entity_wallets
        }

    def _score_wallets(self):
        X = ml_features.prepare_X(self.features_df)
        xgb_prob = self.xgb_model.predict_proba(X)[:, 1]
        if_norm = ifmod.score_dataframe(self.features_df, self.if_artifact)
        fused = fuse_scores.fuse(pd.Series(xgb_prob), pd.Series(if_norm)).to_numpy()

        self.wallet_scores = self.features_df[["wallet_id", "cluster_id"]].copy()
        self.wallet_scores["xgb_prob"] = xgb_prob
        self.wallet_scores["if_norm"] = if_norm
        self.wallet_scores["fused_score"] = fused
        # X is FEATURE_COLS-only, row-aligned with features_df (both untouched
        # order) - keep it for per-wallet SHAP/sentence generation.
        self._X = X
        # Population median per feature - the "vs" reference the detail view
        # shows next to each wallet's own feature value.
        self._feature_medians = {c: float(X[c].median()) for c in ml_features.FEATURE_COLS}

    def _build_entity_index(self):
        self._entity_wallets: dict[str, list[str]] = (
            self.wallet_scores.groupby("cluster_id")["wallet_id"].apply(list).to_dict()
        )
        self._wallet_row_idx = {
            wid: i for i, wid in enumerate(self.wallet_scores["wallet_id"])
        }
        self._wallet_to_entity = dict(
            zip(self.wallet_scores["wallet_id"], self.wallet_scores["cluster_id"])
        )

    def known_entity_ids(self) -> set[str]:
        return set(self._entity_wallets)

    def known_wallet_ids(self) -> set[str]:
        return set(self._wallet_row_idx)

    def entity_to_wallets(self, entity_id: str) -> list[str] | None:
        return self._entity_wallets.get(entity_id)

    def wallet_fused_score(self, wallet_id: str) -> float | None:
        idx = self._wallet_row_idx.get(wallet_id)
        if idx is None:
            return None
        return float(self.wallet_scores.iloc[idx]["fused_score"])

    def _shap_and_explanation(self, wallet_id: str) -> tuple[list[dict], list[dict], str, str]:
        idx = self._wallet_row_idx[wallet_id]
        row = self._X.iloc[[idx]]
        # One SHAP pass: full ranking, then slice the top 3 for the sentence.
        full = shap_explain.top_shap_features(
            self.explainer, row, top_n=len(ml_features.FEATURE_COLS)
        )
        top = full[:3]
        vals = row.iloc[0]
        contributions = [
            {
                "feature": f["feature"],
                "impact": float(f["impact"]),
                "value": float(vals[f["feature"]]),
                "median": self._feature_medians[f["feature"]],
            }
            for f in full
        ]
        explanation = sentence_templates.generate_explanation(top, vals)
        reason = sentence_templates.top_reason(top)
        return top, contributions, explanation, reason

    def _compute_entity_score(self, entity_id: str) -> EntityScore:
        wallets = self._entity_wallets[entity_id]

        sub = self.wallet_scores[self.wallet_scores["wallet_id"].isin(wallets)]
        best_row = sub.loc[sub["fused_score"].idxmax()]
        representative_wallet = best_row["wallet_id"]
        risk_score = float(best_row["fused_score"])

        shap_top, contributions, explanation, reason = self._shap_and_explanation(representative_wallet)

        return EntityScore(
            entity_id=entity_id,
            wallets=list(wallets),
            risk_score=risk_score,
            representative_wallet=representative_wallet,
            shap_top_features=shap_top,
            feature_contributions=contributions,
            explanation=explanation,
            top_reason=reason,
        )

    def score_entity(self, entity_id: str) -> EntityScore | None:
        return self._entity_score_cache.get(entity_id)

    def all_entity_scores(self) -> list[EntityScore]:
        return list(self._entity_score_cache.values())
