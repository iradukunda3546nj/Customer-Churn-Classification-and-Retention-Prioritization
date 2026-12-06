# Customer churn prioritisation (Telco Customer Churn)

**Jean Claude IRADUKUNDA (cleveri)** · 04-638 A Programming for Data Analytics, CMU-Africa · Final Project

## Sources of help and AI Use Statement



**AI Use Statement.**
- **Tool:** Claude (Anthropic)
- **Purpose:** brainstorming the problem and finding the dataset URL (proposal stage); then
  writing and debugging code for the data validatio  and API modules, the tests,  and the web dashboard; setting up the Cloudflare
  deployment; 
- **What I changed or verified:** I provided the project logic: the analytical question, the
  data-cleaning and modelling decisions, the selection rule and the acceptance criteria. I
  reviewed the code, evaluated the results Claude produced, ran and checked the dashboard, and
  refined wherever outputs were unclear or wrong .


## Overview

Helps a retention manager decide **which customers to contact first** when outreach capacity is
limited. A frozen, calibrated L1 (lasso) logistic-regression pipeline scores each customer's churn risk.
Customers can then be ranked by risk or by a risk × monthly-charge *priority indicator*, and each
score comes with an explanation grounded in the model.

## Results at a glance (held-out test set, 1,409 customers)

Final model **v1.2: L1 (lasso) logistic regression, C = 0.1, 45 inputs, 18 non-zero weights**.
Engineered features kept: tenure_group and avg_monthly_charge. Earlier versions (superseded,
files removed) are shown for comparison; their recorded test results are kept in `src/config.py`.

| | **v1.2 L1 (final)** | v1.1 L1 (superseded) | v1.0 L2 (superseded) | Baseline: LR on Contract + tenure + MonthlyCharges |
|---|---|---|---|---|
| Inputs / non-zero weights | 45 / 18 | 47 / 17 | 47 / 47 | 5 / 5 |
| Threshold (from training CV) | 0.373 | 0.338 | 0.353 | 0.495 |
| Churn F1 | **0.617** | 0.621 | 0.626 | 0.605 |
| Precision / recall | 0.564 / 0.679 | 0.542 / 0.727 | 0.557 / 0.714 | 0.488 / 0.797 |
| ROC-AUC | **0.842** | 0.840 | 0.841 | 0.824 |
| Average precision | 0.631 | 0.631 | 0.633 | 0.600 |
| Recall in top-20% by risk | 0.497 | 0.495 | 0.497 | 0.471 |
| Calibration (ECE) | 0.012 | 0.019 | 0.017 | n/a |

Accuracy (v1.2, test): 77.6%, against 73.5% for never predicting churn, which is why selection
used churn-class metrics. Confusion matrix (test): 839 TN, 196 FP, 120 FN, 254 TP.

Proposal acceptance criteria (unchanged), v1.2: F1 ≥ 0.60 **met**; ROC-AUC ≥ 0.83 **met**;
F1 ≥ baseline + 0.03 **not met** (+0.011; 95% bootstrap interval −0.013 to +0.036).

**Test-set use:** the test split has been evaluated three times (v1.0, v1.1, v1.2). Each later
version was chosen for simplicity at equivalent training-CV performance, using training CV only.
They were decided after earlier test results were known, so their test figures are not a fully
untouched estimate. The differences between versions (≤ 0.01 F1) are well inside the test
uncertainty. Details:
[reports/test_evaluation.md](reports/test_evaluation.md).

**What the results mean:** contract type, tenure and monthly charges carry most of the signal.
The full model ranks churners somewhat better and its scores are well calibrated, but its F1
advantage over the simple baseline is small. All results are associations in a historical
snapshot with no dates. They are **not** validated next-month forecasts and do **not**
show that outreach reduces churn.

## Project structure

```
data/raw/                 WA_Fn-UseC_-Telco-Customer-Churn.csv (source data, never modified)
data/splits/test_ids.csv  the recorded held-out customer IDs
docs/                     project proposal
run.py                    single entry point: predict | serve | test | train | evaluate | all
app/main.py               FastAPI service (/, /health, /predict, /predict/batch); loads the saved model once
app/record_demo.py        records real requests/responses against the running API -> reports/api_demo.md
src/                      Python package (all analytics logic lives here)
  config.py               paths, seeds, split sizes, acceptance criteria, selection rule
  data.py                 load, validate & clean (shared by training and inference), split
  features.py             FeatureBuilder: stateless feature construction (pipeline step 1)
  models.py               pipelines + bounded hyperparameter grids
  evaluation.py           metrics, ranking/tie rule, threshold selection, calibration
  audit.py                -> reports/data_audit.{md,json}
  train.py                CV comparison, selection, freeze -> models/, reports/experiments.json
  evaluate_test.py        one-shot frozen test evaluation -> reports/test_evaluation.json
  report.py               renders experiments.md and test_evaluation.md from the JSON
  collinearity.py         VIF, exact dependencies, drop-group information test, L1/elastic net -> reports/collinearity.md
  inference.py            ChurnModel: score, rank, select by capacity, explain
  export_web.py           exports the frozen model + verified figures for the web app
  plotting.py             shared figure style
web/                      extension: static dashboard (Vite, plain JS), browser scoring, tests, Cloudflare config
notebooks/01_eda.ipynb    exploratory analysis with outputs (training split only)
reports/                  data_audit, experiments, test_evaluation, decisions, api_demo, test_run.txt, figures/
report/                   technical report: Overleaf source (overleaf/), figure script, number and word checks
models/                   churn_model.joblib (final pipeline), baseline_3feature.joblib, model_metadata.json
tests/                    pytest suite (55 tests: validation, features, metrics, inference, API, web parity)
```

### Classes and responsibilities

| Class | Module | Responsibility |
|---|---|---|
| `FeatureBuilder` | `src/features.py` | scikit-learn transformer (inherits `BaseEstimator`, `TransformerMixin`): stateless feature construction, first pipeline step, options tunable by grid search |
| `ChurnModel` | `src/inference.py` | dataclass that composes the fitted pipeline with threshold, version and explanation baseline; `load` (version check), `score`, `explain` |
| `InputValidationError` | `src/data.py` | `ValueError` subclass carrying every input problem, so callers report all of them at once |
| `ChurnPredictionService` | `app/main.py` | owns a `ChurnModel` in a private attribute (composition, encapsulation); turns validated API records into responses |
| `CustomerRecord`, `BatchRequest`, `PredictResponse`, `BatchResponse`, `HealthResponse` | `app/main.py` | pydantic schemas: request validation (types, required fields) and documented responses |

Module flow: `data` (validate, clean, split) → `features` + `models` (pipeline: `FeatureBuilder` →
`ColumnTransformer` → estimator) → `train` (CV, grid search, selection, freeze) → `evaluate_test`
(one-shot test) → `inference.ChurnModel` → `app` (API) / `export_web` (dashboard).

## Setup

Python 3.14 with the pinned packages in `requirements.txt` (runtime) and `requirements-dev.txt`
(analysis/tests). The model was built with the **Anaconda** base environment, which already has
every package at these versions.

On Windows, `python` on the PATH may point to a different interpreter without these packages.
Use an *Anaconda Prompt* (or `conda activate base`) so `python` is Anaconda's.

Clean environment (Python 3.14):
```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt    # or requirements.txt for scoring and the API only
python run.py test                     # 55 tests should pass
```
The saved model must be loaded with **scikit-learn 1.9.0**. `ChurnModel.load()` refuses to run
with any other version, rather than risk silently different predictions.

## Run

```bash
python run.py predict                  # inference: score + rank the sample of held-out customers -> outputs/outreach_list.csv
python run.py predict --input my_customers.csv --capacity 200 --rank-by priority
python run.py serve                    # start the API at http://127.0.0.1:8000 (docs at /docs)
python run.py test                     # run the test suite
python run.py train                    # reproduce: audit -> CV comparison/selection/freeze -> reports (~7-10 min)
python run.py all                      # train, then predict (one command for training + inference)
```

## Reproduce everything (individual steps)

Run from the project root, in this order (`run.py train` and `run.py evaluate` wrap these):

```bash
python -m src.audit           # data audit                       (~5 s)
python -m src.train           # CV comparison, selection, freeze (~7-10 min)
python -m src.evaluate_test   # one-shot test evaluation         (~5 s)
python -m src.report          # render Markdown reports
python -m src.collinearity    # collinearity / penalty diagnostics (~40 s, training split only)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m src.export_web      # export model + figures for web/ (after any re-training)
python -m pytest              # 55 tests
```

- `src.train` writes the test IDs, re-checks them, and never reads the test rows. It records
  data/split/model fingerprints and package versions in `models/model_metadata.json`.
- `src.evaluate_test` refuses to run if the data file, split record or model artifacts differ
  from the frozen fingerprints. Re-running `src.train` re-freezes the model, so the test should
  only be evaluated again if the data or code actually changed.
- Re-training in a clean copy reproduced the same selection, threshold and predictions (max difference 0.0 over all 7,043 rows).

## Using the model from Python

```python
import pandas as pd
from src.inference import ChurnModel, select_for_outreach

model = ChurnModel.load()   # loads the frozen pipeline; never trains
records = pd.read_csv("customers.csv", dtype=str, keep_default_na=False)  # same columns as the source file; Churn optional

scored = model.score(records)          # validated, ranked by risk
top = select_for_outreach(scored, capacity=100, rank_by="priority")   # or rank_by="risk"
reasons = model.explain(records.head(5))   # grouped log-odds contributions per customer
top.to_csv("outreach_list.csv", index=False)
```

Output columns keep three things separate:

| column | meaning |
|---|---|
| `observed_churn` | historical label, present only if the input had `Churn` |
| `churn_risk`, `flagged`, `risk_rank` | model score (calibrated probability for this population); flagged if ≥ 0.373 |
| `priority_indicator`, `priority_rank` | churn_risk × MonthlyCharges. **A ranking aid, not expected revenue or proven savings.** |

Ranking: score descending, ties broken by customerID ascending. Invalid input raises
`InputValidationError` listing every problem with row and column (not the full record).

## Key decisions (full log: [reports/decisions.md](reports/decisions.md))
- Blank TotalCharges (11 rows, all tenure 0) → 0. A blank with tenure > 0 is rejected.
- Identical-profile rows are kept (distinct customers, conflicting labels). The sensitivity check shows no effect.
- "No internet service" merge, dropping TotalCharges, engineered features and class weights
  were all **tested by CV**, not assumed.
- Selection rule declared before training. The three full models were within tolerance, so
  the simplest (logistic regression) was chosen. v1.1 then switched its penalty from L2 to L1
  (C by the one-standard-error rule on CV) at equivalent performance. v1.2 removed the two engineered
  features that carried zero weight (n_services, charge_change). With performance equal, the
  simpler model was preferred each time.
- Explanations are grouped by concept because charges and services are collinear (R² = 0.999).

## Deployment API (FastAPI)

```bash
python run.py serve          # or: uvicorn app.main:app --port 8000
```
The saved pipeline `models/churn_model.joblib` is loaded **once**, at startup; requests never
retrain. Interactive documentation: <http://127.0.0.1:8000/docs>.

| Endpoint | Purpose |
|---|---|
| `GET /` | service description and endpoint list |
| `GET /health` | status, model name, version (1.2.0) and threshold |
| `POST /predict` | one customer → `churn_risk`, `flagged`, `priority_indicator`, grouped explanation |
| `POST /predict/batch` | up to 1,000 customers → ranked list by `risk` or `priority`, optional `capacity` (extension) |

Example (fields and spellings as in the source CSV; `TotalCharges` may be `null` only when `tenure` is 0):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"customerID\":\"DEMO-0001\",\"gender\":\"Female\",\"SeniorCitizen\":0,\"Partner\":\"Yes\",\"Dependents\":\"No\",\"tenure\":2,\"PhoneService\":\"Yes\",\"MultipleLines\":\"No\",\"InternetService\":\"Fiber optic\",\"OnlineSecurity\":\"No\",\"OnlineBackup\":\"No\",\"DeviceProtection\":\"No\",\"TechSupport\":\"No\",\"StreamingTV\":\"Yes\",\"StreamingMovies\":\"No\",\"Contract\":\"Month-to-month\",\"PaperlessBilling\":\"Yes\",\"PaymentMethod\":\"Electronic check\",\"MonthlyCharges\":85.5,\"TotalCharges\":171.0}"
```

Invalid input returns **HTTP 422** listing every problem: pydantic rejects missing fields and
wrong types; then `validate_and_clean` (the same function used in training) rejects unknown
categories, negative or fractional tenure, invalid charges, a blank TotalCharges with tenure > 0,
inconsistent service fields and duplicate IDs. Nothing is silently defaulted, and records are
never logged.

**Recorded demonstration** (three valid inputs, one invalid input, one batch request, against the
running server): [reports/api_demo.md](reports/api_demo.md) (raw: `reports/api_demo.json`).
Re-record with `python run.py serve` and, in a second terminal, `python -m app.record_demo`.

## Web dashboard (extension)

`web/` is a static dashboard (overview, single and CSV batch scoring, ranked downloadable lists,
explanations, model evaluation and limitations), live at <https://churn.zolilabs.com>. The model is
exported to JSON by `python -m src.export_web` and evaluated in the browser, so uploaded customer
files never leave the user's device. Browser and Python predictions are identical within 1e-12 on all
7,043 records (automated tests; the web build fails if they don't).

Hosting: Cloudflare Workers static assets (Workers Builds) connected to this GitHub repository
(root directory `web`, build command `npm run build`, deploy command `npx wrangler deploy`), with
custom domain `churn.zolilabs.com`. Full details, metric
provenance and test descriptions: [web/README.md](web/README.md).

## Data

Telco Customer Churn, IBM sample data (fictional company), via Kaggle
(<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>, version 1; licence shown on
Kaggle: "Data files © Original Authors"). 7,043 customers, 21 columns. The same file is
published by IBM at <https://github.com/IBM/telco-customer-churn-on-icp4d>
(`data/Telco-Customer-Churn.csv`, byte-identical after line-ending normalisation), a repository
released under the Apache License 2.0, which permits redistribution with attribution; the CSV is
therefore included in `data/raw/`.
SHA-256 of the CSV is recorded in `reports/data_audit.json` and `models/model_metadata.json`.

**If the CSV is not included:** download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the Kaggle page
(or `Telco-Customer-Churn.csv` from the IBM repository and rename it) and place it at
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. `src.evaluate_test` checks the file's fingerprint.

## Limitations

- The company is fictional and the data is an undated snapshot: scores are associations, not
  validated next-month forecasts, and need fresh validation before any real use.
- The F1 gain over the three-feature baseline (+0.011) missed the proposal's +0.03 criterion.
- The test split was evaluated three times (v1.0-v1.2), so the final test figures are not a fully
  untouched estimate.
- Individual probabilities are uncertain even though calibration holds on average; SeniorCitizen
  and Dependents carry small weights, so outreach should be checked for unfair effects.
- Nothing here shows that contacting customers prevents churn or saves money; the priority
  indicator is a ranking aid, and explanations describe the model, not customer behaviour.
- The API caps a batch at 1,000 customers and has no authentication; it is meant for local or
  internal use.
