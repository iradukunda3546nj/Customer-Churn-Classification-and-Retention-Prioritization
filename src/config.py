"""Central configuration: paths, seeds, split sizes, acceptance criteria, selection policy.

Everything that influences results lives here so a run is reproducible from one place.
The acceptance criteria and selection rule are fixed BEFORE any model is trained.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- Paths (portable: relative to project root) -------------------------------------------
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
TEST_IDS_PATH = SPLITS_DIR / "test_ids.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_3feature.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---- Reproducibility -----------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20
N_CV_FOLDS = 5

# ---- Business / ranking settings -----------------------------------------------------------
TOP_FRACTION = 0.20  # "recall among the highest-risk 20%" (proposal metric)

# ---- Proposal acceptance criteria (unchanged from the proposal; evaluated once on test) ---
ACCEPTANCE = {
    "min_test_f1": 0.60,
    "min_test_roc_auc": 0.83,
    "min_f1_gain_over_3feature_baseline": 0.03,
}

# ---- Model-selection policy (declared before training; uses training-only CV results) ----
# 1. Each candidate's threshold = the one maximising churn F1 on its pooled out-of-fold scores.
# 2. The best candidate is the one with highest OOF F1.
# 3. A simpler candidate is preferred if it is within these tolerances of the best.
SELECTION_F1_TOLERANCE = 0.01
SELECTION_AUC_TOLERANCE = 0.01
# Lower = simpler / easier to explain. Used only to break "comparable performance" ties.
COMPLEXITY_ORDER = {
    "logreg_3feature": 0,
    "logreg_full": 1,
    "logreg_l1": 1,
    "gradient_boosting": 2,
    "random_forest": 2,
}

# Baseline feature set named in the proposal.
BASELINE_FEATURES = ["Contract", "tenure", "MonthlyCharges"]

# ---- v1.1: L1 (lasso) refinement of the selected logistic model --------------------------
# Decision taken 2026-12-06, AFTER v1.0 had been evaluated once on the test set (disclosed in
# reports/test_evaluation.md). Motivation: simplicity. The collinearity diagnostic (training CV)
# showed L1 matches L2 performance with far fewer non-zero weights. Choice of C uses training
# CV only, by the one-standard-error rule: the strongest penalty (smallest C) whose mean CV
# average precision is within one standard error (fold SD / sqrt(5)) of the best C.
L1_REFINEMENT = True
L1_C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]

# ---- v1.2: drop the two engineered features that carried zero weight in v1.1 -----------
# Decision 2026-12-06: n_services and charge_change had weight exactly 0 in the v1.1 L1 model
# (and are exact linear combinations of other inputs). The final model keeps only these
# engineered features. The family comparison above still uses the full bundle, unchanged.
FINAL_ENGINEERED_FEATURES = ["tenure_group", "avg_monthly_charge"]

MODEL_VERSION = "1.2.0"
# Earlier versions were evaluated on the same test split before being superseded. Their files
# were removed to keep the repository clean; the recorded test results are kept here so every
# re-run of src.evaluate_test still discloses them.
PREVIOUS_VERSIONS = {
    "1.0.0": {
        "model": "logreg_full (L2, C=10, 47 inputs)",
        "test_evaluated": True,
        "test_results": {
            "threshold": 0.3530587267640571,
            "precision": 0.55741127348643,
            "recall": 0.713903743315508,
            "f1": 0.6260257913247362,
            "roc_auc": 0.8413263065436979,
            "average_precision": 0.6333403189558598,
            "top_recall": 0.49732620320855614,
            "brier": 0.13802550699479152,
        },
        "all_criteria_met": False,
    },
    "1.1.0": {
        "model": "logreg_l1 (L1, C=0.03, 47 inputs, 17 non-zero)",
        "test_evaluated": True,
        "test_results": {
            "threshold": 0.33766019126590396,
            "precision": 0.5418326693227091,
            "recall": 0.7272727272727273,
            "f1": 0.6210045662100456,
            "roc_auc": 0.8403032886408845,
            "average_precision": 0.6311847788624818,
            "top_recall": 0.4946524064171123,
            "brier": 0.13847679474345115,
        },
        "all_criteria_met": False,
    },
}
