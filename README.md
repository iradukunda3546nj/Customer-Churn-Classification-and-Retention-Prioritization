# Customer churn prioritisation (Telco Customer Churn)

Helps a retention manager decide **which customers to contact first** when outreach capacity is
limited. A frozen, calibrated L1 (lasso) logistic-regression pipeline scores each customer's churn risk.
Customers can then be ranked by risk or by a risk × monthly-charge *priority indicator*, and each
score comes with an explanation grounded in the model.

> Status: analysis, modelling, evaluation, the inference module and the **web dashboard**
> (`web/`, a static site that scores in the browser) are complete and tested. Hosting target:
> Cloudflare at `churn.zolilabs.com`. See [Web dashboard and deployment](#web-dashboard-and-deployment).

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
docs/                     project proposal and guide.pdf (chronological walkthrough)
src/                      Python package (all logic lives here)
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
web/                      static dashboard (Vite, plain JS): browser scoring, tests, Cloudflare config
notebooks/01_eda.ipynb    exploratory analysis (training split only, executed)
reports/                  data_audit.md, experiments.md, test_evaluation.md, decisions.md, figures/
models/                   churn_model.joblib, baseline_3feature.joblib, model_metadata.json
tests/                    pytest suite (48 tests, incl. web export and browser parity)
test.ipynb                original scratch notebook (kept as is)
```

## Setup

Python 3.14 with the pinned packages in `requirements.txt` (runtime) and `requirements-dev.txt`
(analysis/tests). The model was built with the **Anaconda** base environment, which already has
every package at these versions.

On Windows, `python` on the PATH may point to a different interpreter without these packages.
Use an *Anaconda Prompt* (or `conda activate base`) so `python` is Anaconda's.

Without Anaconda (e.g. on the server):
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt    # or requirements.txt for scoring only
```
The saved model must be loaded with **scikit-learn 1.9.0**. `ChurnModel.load()` refuses to run
with any other version, rather than risk silently different predictions.

## Reproduce everything

Run from the project root, in this order:

```bash
python -m src.audit           # data audit                       (~5 s)
python -m src.train           # CV comparison, selection, freeze (~7-10 min)
python -m src.evaluate_test   # one-shot test evaluation         (~5 s)
python -m src.report          # render Markdown reports
python -m src.collinearity    # collinearity / penalty diagnostics (~40 s, training split only)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m src.export_web      # export model + figures for web/ (after any re-training)
python -m pytest              # 48 tests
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

## Web dashboard and deployment

`web/` is a static dashboard (overview, single and CSV batch scoring, ranked downloadable lists,
explanations, model evaluation and limitations). The model is exported to JSON by
`python -m src.export_web` and evaluated in the browser, so no Python server is needed and customer
files never leave the user's device. Browser and Python predictions are identical within 1e-12 on all
7,043 records (automated tests; the web build fails if they don't).

Hosting: Cloudflare Workers static assets (Workers Builds) connected to this GitHub repository
(root directory `web`, build command `npm run build`, deploy command `npx wrangler deploy`), with
custom domain `churn.zolilabs.com`. Full details, metric
provenance and test descriptions: [web/README.md](web/README.md).

## Data

Telco Customer Churn, IBM sample data (fictional company), via Kaggle
(<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>). 7,043 customers, 21 columns.
SHA-256 of the CSV is recorded in `reports/data_audit.json` and `models/model_metadata.json`.
