# Churn-risk dashboard (static web app)

A customer-retention dashboard for the frozen churn model **v1.2.0**: overview figures, single
and CSV batch scoring, ranked and downloadable outreach lists, per-customer explanations, and the
model's evaluation and limitations. It is a static site: **the model runs in the browser**, so
there is no Python server to keep awake. Customer files are processed on the user's device and
are never uploaded.

Target hosting: Cloudflare (Workers static assets, free plan), deployed from GitHub, at `churn.zolilabs.com`.

## How it works

```
models/churn_model.joblib ──► python -m src.export_web ──► web/public/data/model.json
reports/test_evaluation.json                               web/public/data/dashboard.json
data/raw/*.csv, data/splits/test_ids.csv                   web/public/data/sample_customers.csv
                                                           web/tests/fixtures/*.json (expected Python outputs)
```

`src/export_web.py` refuses to run unless the data, split and model match the fingerprints recorded
when the model was frozen. It also refuses unless the pipeline has exactly the structure the browser
implements: FeatureBuilder(tenure_group, avg_monthly_charge) → StandardScaler / OneHotEncoder(drop="if_binary")
→ logistic regression. Before writing, it re-scores all 7,043 records from the exported numbers and
checks them against the pipeline (|difference| ≤ 1e-12). The Python training and evaluation pipeline is unchanged.

In the browser (`src/lib/`):

| file | mirrors | does |
|---|---|---|
| `validate.js` | `src/data.py::validate_and_clean` | same rules, order and messages; no default is ever filled in |
| `model.js` | the saved sklearn pipeline, `src/inference.py` | features, scaling, one-hot, logistic score, ranks, flags, priority indicator, grouped explanations |
| `csv.js` | `pandas.read_csv(dtype=str, keep_default_na=False)` | parse/write CSV; malformed files are rejected, not padded |

Pages (`src/views/`): **Dashboard** (customers, observed churners and churn rate, test accuracy,
and observed churn rates by contract, tenure, internet service and payment method), **Predict churn** (grouped form with all 19 inputs), **Batch scoring** (CSV
upload), **At-risk customers** (the labelled sample: 1,409 held-out test customers with their churn
labels removed), and **Model & limits**.

## What is shown, and where it comes from

Every figure is read from the exported files; nothing is typed into the interface code.

| Shown | Source |
|---|---|
| Customers 7,043, churned 1,869 (26.5%), churn rate by contract / tenure group / internet / payment | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, all rows, observed labels (`dashboard.json → observed`) |
| Model accuracy 77.6% (dashboard tile) | (TP + TN) / n of the test confusion matrix in `reports/test_evaluation.json`: 1,093 of 1,409 held-out customers; re-checked against the saved pipeline. The never-flag baseline would score 73.5%, so ROC-AUC and F1 on the Model page are the better quality measures |
| Test ROC-AUC 0.842, F1 0.617, precision 56.4%, recall 67.9%, 450 flagged, top-20% recall 49.7%, Brier, AP, confusion matrix, calibration deciles, ECE | `reports/test_evaluation.json` (held-out 1,409 customers) |
| Acceptance criteria (2 of 3 met; F1 gain +0.011 not met) and bootstrap intervals | `reports/test_evaluation.json` |
| Test-set use disclosure (v1.0, v1.1 evaluated earlier) | `reports/test_evaluation.json → test_set_use` (recorded in `src/config.py`) |
| Threshold 0.373, version, frozen date, scikit-learn version, artifact SHA-256 | `models/model_metadata.json` |
| Training CV F1 / ROC-AUC | `models/model_metadata.json → cv_summary` |
| Model weights (18 non-zero) | coefficients of `models/churn_model.joblib` |
| "Raising / lowering the risk" for one customer | per-field log-odds contribution relative to the average training profile, (x − mean) × weight, from `model.json` (`src/lib/insights.js`); the fields add up exactly to the score |
| "What would lower the score" (flagged customers) | the model's risk for the same record with Contract or PaymentMethod changed; only drops of at least 1 point are listed. Tested against the Python pipeline for every held-out customer and option. It is the model's score, not a measured effect of outreach |
| Churn risk, flag, ranks, priority indicator, explanation for any record | computed in the browser from `model.json` |

Separation of concepts: **observed churn** (a historical label, only from data) is never mixed with
**churn risk** (the model's score). The risk label is binary: *Flagged* if risk ≥ the threshold chosen on
training data, otherwise *Not flagged*. No high/medium/low bands are invented. The **priority indicator**
(risk × monthly charges) is labelled as a ranking aid only. Scores are associations in a date-less
snapshot: they are not period forecasts and do not show that outreach reduces churn.

Inputs: the form and uploads require all 19 fields of the training schema plus `customerID`.
Three fields have weight 0 in v1.2 (gender, Partner, DeviceProtection), and PhoneService only decides which
MultipleLines values are valid. The form still requires them (listed on the Model page), so a record scored
here is exactly a valid record for the Python pipeline. When a parent service is "No", the dependent
fields are set to the only valid value ("No internet service" / "No phone service"), visibly, with a note.

## Develop and test

Requires Node.js ≥ 22.12 (tested with 24.21) and, for the end-to-end tests, an installed Microsoft Edge
(or Chrome with `E2E_CHANNEL=chrome`); no browser is downloaded.

```bash
cd web
npm ci
npm test            # parity + validation + CSV + insight tests (241), against Python fixtures
npm run build       # runs npm test first, then builds dist/
npm run test:e2e    # real browser, desktop 1440x900 and mobile 390x844, production headers
npm run dev         # local development server
```

- `tests/parity.test.js`: all 7,043 source records: risk within 1e-12 of Python, identical flags,
  risk ranks and priority ranks; grouped explanations for the 1,409 test customers; preprocessing vectors.
- `tests/validation.test.js`: 215 valid and invalid inputs (numeric edge cases such as `inf`, `1e400`,
  `0x10`, unicode whitespace, inconsistent services, duplicates, missing columns) with identical messages.
- `tests/csv.test.js`: CSV parsing parity with pandas, malformed-file rejection.
- `tests/insights.test.js`: per-field contributions sum to the score for all 7,043 records; every
  "what would lower the score" figure matches the Python pipeline's risk for the changed record.
- `e2e/run.mjs`: every page; figures match the exports; typed-in and sample customers get the Python
  score; empty form rejected field by field; dependent-field locks; filters, search, pagination,
  explanations; batch upload with downloads compared to Python; invalid/malformed files; mobile
  navigation; no horizontal overflow; no console errors or CSP violations; axe-core (no serious or
  critical WCAG 2.1 A/AA findings); missing-data and unknown-route states.
- Python side: `tests/test_web_export.py` fails if the committed export is stale and also runs the Node tests.

After re-training or re-evaluating the model: `python -m src.export_web`, then commit `web/public/data`
and `web/tests/fixtures`.

## Deployment (Cloudflare Workers static assets, GitHub-connected)

Deployed with Workers Builds from the GitHub repository. `wrangler.jsonc` serves `dist/` as static
assets; there is no server code. On the free plan, static asset requests are not billed.

| Setting | Value |
|---|---|
| Repository | `iradukunda3546nj/Customer-Churn-Classification-and-Retention-Prioritization` |
| Project (Worker) name | `customer-churn-classification-and-retention-prioritization` (must equal `name` in `wrangler.jsonc`) |
| Production branch | `main` |
| Root directory / path | `web` |
| Build command | `npm run build` (runs the parity tests; a failing test fails the deployment) |
| Deploy command | `npx wrangler deploy` (uses the pinned wrangler in `package.json`) |
| Non-production branch command | `npx wrangler versions upload` (preview builds) |
| Node version | `web/.node-version` = 24 (or environment variable `NODE_VERSION=24`) |
| Custom domain | `churn.zolilabs.com` (Worker → Settings → Domains & Routes → Add → Custom domain) |

Cloudflare Pages works too: root directory `web`, build command `npm run build`, output directory `dist`.

`public/_headers` sets a strict Content-Security-Policy (`default-src 'self'`, no inline scripts or
styles, `connect-src 'self'`), `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and caching:
`/data/*` revalidated, hashed `/assets/*` immutable. The site makes no third-party requests and has no
analytics, cookies or secrets.
