"""Scoring, ranking, outreach selection and explanations with the FROZEN model.

This module is what the API/UI will call. It only loads saved artifacts: it never fits or
re-tunes anything. Inputs go through the same `validate_and_clean` used in training, then
through the exact saved pipeline.

Three quantities are kept distinct in every output:
* observed_churn      - the historical label, only if the input file contains `Churn`.
* churn_risk          - the model's score for churn (0-1), plus `flagged` (risk >= threshold).
* priority_indicator  - churn_risk x MonthlyCharges: a ranking aid for limited outreach
                        capacity. It is NOT expected revenue saved or proven profit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import config
from src.data import CATEGORICAL_LEVELS, ID_COL, TARGET_COL, validate_and_clean
from src.evaluation import rank_order

RankBy = Literal["risk", "priority"]

_ENGINEERED = ("n_services", "tenure_group", "avg_monthly_charge", "charge_change")

# Concept groups for explanations (every raw and engineered field belongs to exactly one).
EXPLANATION_GROUPS: dict[str, tuple[str, ...]] = {
    "Contract": ("Contract",),
    "Tenure": ("tenure", "tenure_group", "TotalCharges"),
    "Services & monthly charges": (
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "n_services",
        "MonthlyCharges", "avg_monthly_charge", "charge_change"),
    "Payment & billing": ("PaymentMethod", "PaperlessBilling"),
    "Customer profile": ("gender", "SeniorCitizen", "Partner", "Dependents"),
}
_FIELD_TO_GROUP = {f: g for g, fields in EXPLANATION_GROUPS.items() for f in fields}


@dataclass
class ChurnModel:
    pipeline: Any
    threshold: float
    model_name: str
    model_version: str
    background: np.ndarray | None
    metadata: dict[str, Any]

    @classmethod
    def load(cls, model_path: Path = config.MODEL_PATH,
             metadata_path: Path = config.METADATA_PATH) -> "ChurnModel":
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        trained_with = metadata["environment"]["scikit-learn"]
        if sklearn.__version__ != trained_with:
            raise RuntimeError(
                f"scikit-learn {sklearn.__version__} installed but the model was saved with "
                f"{trained_with}; install the pinned version from requirements.txt"
            )
        bundle = joblib.load(model_path)
        bg = bundle.get("explanation_background")
        return cls(
            pipeline=bundle["pipeline"],
            threshold=float(bundle["threshold"]),
            model_name=bundle["model_name"],
            model_version=bundle["model_version"],
            background=None if bg is None else np.asarray(bg, dtype=float),
            metadata=metadata,
        )

    # ---- scoring ------------------------------------------------------------------------
    def predict_risk(self, clean: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(clean)[:, 1]

    def score(self, records: pd.DataFrame) -> pd.DataFrame:
        """Validate raw records and return one scored row per customer, ranked by risk."""
        clean = validate_and_clean(records)
        risk = self.predict_risk(clean)
        ids = clean[ID_COL].to_numpy()
        out = pd.DataFrame({
            ID_COL: ids,
            "churn_risk": risk,
            "flagged": risk >= self.threshold,
            "MonthlyCharges": clean["MonthlyCharges"].to_numpy(),
            "priority_indicator": risk * clean["MonthlyCharges"].to_numpy(),
        })
        out["risk_rank"] = _ranks(out["churn_risk"].to_numpy(), ids)
        out["priority_rank"] = _ranks(out["priority_indicator"].to_numpy(), ids)
        if TARGET_COL in clean.columns:
            out["observed_churn"] = clean[TARGET_COL].to_numpy()
        return out.sort_values("risk_rank").reset_index(drop=True)

    # ---- explanations -------------------------------------------------------------------
    def explain(self, records: pd.DataFrame, top_n: int = len(EXPLANATION_GROUPS)) -> list[dict[str, Any]]:
        """Per-customer contributions to the model's log-odds, grouped by business concept.

        For the logistic-regression pipeline, logit(risk) = intercept + sum_j w_j * x_j over the
        transformed inputs, so the contribution of input j relative to the average training
        customer is exactly w_j * (x_j - mean_j). Contributions are summed within the groups in
        EXPLANATION_GROUPS, and the group totals add up to logit(risk) - logit(average profile).

        Why groups rather than single fields: MonthlyCharges is almost fully determined by the
        services held (R^2 = 0.999 on the training split), so the model's split of credit between
        "charges" and individual services is arbitrary and can show large offsetting values.
        Group totals are stable. They describe how THIS MODEL produced the score; they are
        associations, not causes.
        """
        if self.background is None:
            raise ValueError(f"explanations are implemented for the linear model only, "
                             f"not '{self.model_name}'")
        clean = validate_and_clean(records)
        transformed = np.asarray(self.pipeline[:-1].transform(clean), dtype=float)
        model = self.pipeline.named_steps["model"]
        contrib = (transformed - self.background) * model.coef_[0]
        names = self.pipeline.named_steps["preprocess"].get_feature_names_out()
        groups = [_FIELD_TO_GROUP[f] for f in _source_columns(names)]
        risk = self.predict_risk(clean)
        baseline_logit = float(model.intercept_[0] + self.background @ model.coef_[0])

        results = []
        for i, cid in enumerate(clean[ID_COL]):
            by_group = pd.Series(contrib[i]).groupby(groups).sum()
            ordered = by_group.reindex(by_group.abs().sort_values(ascending=False).index)
            row = clean.iloc[i]
            results.append({
                ID_COL: cid,
                "churn_risk": float(risk[i]),
                "average_profile_risk": float(1 / (1 + np.exp(-baseline_logit))),
                "contributions": [
                    {"group": g, "log_odds_contribution": round(float(c), 4),
                     "direction": "raises risk" if c > 0 else "lowers risk",
                     "inputs": {f: _plain(row[f]) for f in EXPLANATION_GROUPS[g] if f in row.index}}
                    for g, c in ordered.head(top_n).items()
                ],
            })
        return results


def _ranks(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(values), dtype=int)
    ranks[rank_order(values, ids)] = np.arange(1, len(values) + 1)
    return ranks


def select_for_outreach(scored: pd.DataFrame, capacity: int, rank_by: RankBy = "risk") -> pd.DataFrame:
    """The `capacity` highest-ranked customers by churn risk or by the priority indicator."""
    if not isinstance(capacity, (int, np.integer)) or capacity < 1:
        raise ValueError("capacity must be a positive whole number of customers")
    if rank_by not in ("risk", "priority"):
        raise ValueError("rank_by must be 'risk' or 'priority'")
    col = "risk_rank" if rank_by == "risk" else "priority_rank"
    return scored.sort_values(col).head(capacity).reset_index(drop=True)


def _source_columns(transformed_names: np.ndarray) -> list[str]:
    """Map 'num__tenure' / 'cat__Contract_Two year' back to the input field name."""
    known = sorted([*CATEGORICAL_LEVELS, "SeniorCitizen", "tenure", "MonthlyCharges",
                    "TotalCharges", *_ENGINEERED], key=len, reverse=True)
    out = []
    for name in transformed_names:
        bare = name.split("__", 1)[1]
        out.append(next(k for k in known if bare == k or bare.startswith(k + "_")))
    return out


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value
