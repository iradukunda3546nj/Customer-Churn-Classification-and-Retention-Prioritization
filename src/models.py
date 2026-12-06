"""Model pipelines and the bounded hyperparameter search space for each candidate.

Every candidate is one sklearn Pipeline: FeatureBuilder -> ColumnTransformer (scale numerics,
one-hot categoricals) -> estimator. All learned preprocessing (scaler means, encoder levels)
is therefore fitted inside each CV training fold only.
"""
from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.features import FeatureBuilder


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), make_column_selector(dtype_include="number")),
            (
                "cat",
                # Unknown levels are rejected earlier by data.validate_and_clean.
                OneHotEncoder(drop="if_binary", handle_unknown="error", sparse_output=False),
                make_column_selector(dtype_exclude="number"),
            ),
        ],
        verbose_feature_names_out=True,
    )


def _estimator(name: str) -> Any:
    seed = config.RANDOM_SEED
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name in ("logreg_3feature", "logreg_full"):
        return LogisticRegression(max_iter=5000, random_state=seed)
    if name == "logreg_l1":
        return LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=20000, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed)
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed)
    raise ValueError(f"unknown model: {name}")


def build_pipeline(name: str) -> Pipeline:
    columns = config.BASELINE_FEATURES if name == "logreg_3feature" else None
    return Pipeline(
        [
            ("features", FeatureBuilder(columns=columns)),
            ("preprocess", make_preprocessor()),
            ("model", _estimator(name)),
        ]
    )


# Feature-engineering variants evaluated by CV (bounded: 4 variants, not a full factorial).
FEATURE_VARIANTS: list[dict[str, bool]] = [
    {"merge_no_service": False, "add_engineered": False, "drop_total_charges": False},
    {"merge_no_service": True, "add_engineered": False, "drop_total_charges": False},
    {"merge_no_service": False, "add_engineered": True, "drop_total_charges": False},
    {"merge_no_service": False, "add_engineered": False, "drop_total_charges": True},
]


def _with_feature_variants(grid: dict[str, list]) -> list[dict[str, list]]:
    return [
        {**grid, **{f"features__{k}": [v] for k, v in variant.items()}}
        for variant in FEATURE_VARIANTS
    ]


CLASS_WEIGHTS_LR = [None, "balanced"]

PARAM_GRIDS: dict[str, list[dict[str, list]]] = {
    "logreg_3feature": [
        {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": CLASS_WEIGHTS_LR}
    ],
    "logreg_full": _with_feature_variants(
        {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": CLASS_WEIGHTS_LR}
    ),
    "random_forest": _with_feature_variants(
        {
            "model__max_depth": [8, 16, None],
            "model__min_samples_leaf": [1, 5, 20],
            "model__max_features": ["sqrt", 0.5],
            "model__class_weight": [None, "balanced_subsample"],
        }
    ),
    "gradient_boosting": _with_feature_variants(
        {
            "model__learning_rate": [0.03, 0.1],
            "model__max_iter": [100, 300],
            "model__max_leaf_nodes": [7, 31],
            "model__min_samples_leaf": [20, 50],
            "model__class_weight": [None, "balanced"],
        }
    ),
}
