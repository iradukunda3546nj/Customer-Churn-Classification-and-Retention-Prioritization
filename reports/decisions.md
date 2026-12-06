# Decisions log and changes from the proposal

Each entry gives the decision, the evidence behind it, and whether it changes the proposal.
Evidence references point to generated reports (`data_audit.md`, `experiments.md`,
`test_evaluation.md`) or to the EDA notebook.

## Kept exactly as proposed
| Proposal item | Status |
|---|---|
| Classification of `Churn` (Yes = 1, No = 0) | Kept |
| Stratified 20% test split, untouched until the end | Kept (seed 42; IDs in `data/splits/test_ids.csv`) |
| 5-fold CV on the remaining 80% for selection | Kept (same folds for every model) |
| All preprocessing inside scikit-learn pipelines | Kept |
| Logistic regression, random forest, gradient boosting | Kept, plus both proposed baselines |
| Metrics: churn F1, recall, PR-AUC, ROC-AUC, top-20% recall | Kept, plus precision, confusion matrix, Brier/ECE |
| Prefer logistic regression if performance is close | Kept, written as an explicit rule before training |
| Success criteria (F1 ≥ 0.60, AUC ≥ 0.83, +0.03 F1 over 3-feature baseline) | **Unchanged**, reported as met / not met |

## Changes and refinements (with justification)

1. **Blank TotalCharges → 0, only when tenure = 0.** As proposed. The audit confirmed all 11
   blanks have tenure 0, and no other row does. *Refinement:* at inference a blank TotalCharges
   with tenure > 0 is rejected instead of silently filled, because that case never occurs in the
   data and would signal a data problem.

2. **"No internet service" / "No phone service" are *not* merged by default.** The proposal
   planned to merge them into "No". The audit shows the merge is lossless, because
   InternetService/PhoneService carry the same information. Rather than assume it helps, it was
   tested as a CV feature variant. It made no material difference (≤ 0.003 AP, versus a fold SD of ≈ 0.02), so the
   source categories were kept. *Change from proposal, justified by CV.*

3. **TotalCharges kept.** The proposal asked whether it adds anything (r = 0.9996 with
   tenure × MonthlyCharges). Dropping it was a CV variant: no material difference (≤ 0.002 AP).
   It was kept to avoid an unnecessary schema change.

4. **The 22 surplus identical-profile rows are kept.** The proposal flagged them for review. They are all
   tenure-1 customers with distinct IDs, and 18 of the 33 profile groups contain both churners
   and non-churners, so they are not copies of one record. A test sensitivity check excluding
   the 13 overlapping test rows changed F1 by < 0.001.

5. **Engineered features (n_services, tenure groups, average monthly charge, charge change)
   were evaluated, not assumed.** They gave the logistic model a small AP gain (+0.004) and were
   kept for it. Tree models did not benefit. Note: `charge_change = 0` is almost entirely
   tenure-1 customers (EDA), so it carries tenure information, not evidence about price changes.

6. **Class weighting evaluated explicitly.** Because thresholds are tuned per model, weighting
   changed OOF F1 by ≤ 0.002 but distorted probabilities (ECE ≈ 0.13–0.17 vs ≈ 0.01–0.03). The
   selected model is unweighted, so its scores stay interpretable as probabilities.

7. **Hyperparameters were tuned on average precision; thresholds were chosen for F1.** AP is
   threshold-free and focused on the churn class. Each model's operating threshold
   then maximises F1 on its own out-of-fold scores. The same policy applies to every model,
   including the 3-feature baseline.

8. **Majority baseline reported as defined (always "No", F1 = 0).** A "flag everyone" reference
   (test F1 0.420) is also shown, because a trivial F1 of 0 is not an informative floor.

9. **Selection rule made explicit before training:** highest OOF F1. A simpler model is preferred
   if within 0.01 F1 and 0.01 ROC-AUC. Random forest had the highest OOF F1 (0.638), but logistic
   regression (0.634) and gradient boosting (0.632) were within tolerance, so **logistic
   regression was selected**.

10. **C at the grid edge (C = 10) checked, not extended.** CV AP is flat from C = 1 to C = 1000
    (0.6647–0.6649). The frozen configuration was left unchanged.

11. **Explanations are grouped by concept, not by single field.** MonthlyCharges is almost fully
    determined by the services held (R² = 0.999), and the fitted model splits that signal into
    large offsetting coefficients (MonthlyCharges −0.99, fiber +1.20, n_services +0.93).
    Per-field attributions would therefore be arbitrary and could mislead. Contributions are
    summed into five groups (Contract, Tenure, Services & monthly charges, Payment & billing,
    Customer profile). These are exact for the model and stable. This changes presentation
    only; predictions are unaffected. Made after freezing and without using test data.

12. **Outreach ranking offers two orderings.** By churn risk, or by the *priority indicator*
    risk × MonthlyCharges as the proposal intended ("high risk and high monthly charges first").
    The indicator is a ranking aid only, not expected revenue saved. It relies on calibrated
    risk, which was checked (test ECE 0.017 for v1.0, 0.019 for v1.1).

13. **Collinearity diagnosed after freezing (diagnostic only; `reports/collinearity.md`).**
    Training split and the same CV folds only. The frozen model was not changed.
    - The frozen model's 47 inputs contain **20 exact linear dependencies** (one-hot sets, the
      repeated "No internet service" column, n_services = sum of service dummies,
      charge_change = MonthlyCharges − avg_monthly_charge). With exact dependencies removed,
      VIFs remain severe: MonthlyCharges 983, fiber 148, avg_monthly_charge 137, tenure 27.
    - Removing any *single* field costs ≤ 0.006 CV AP, because correlated fields compensate.
      Removing a whole *concept group* shows where the information is: Tenure −0.055 AP and
      Services & monthly charges −0.045 AP, versus Contract −0.004, Payment & billing −0.006,
      and Customer profile ≈ 0.
    - L1 regularisation reaches the same CV performance with far fewer weights: C = 0.1 keeps 19
      of 47 weights (AP 0.660, F1 0.639 vs frozen 0.662 / 0.634) and drops MonthlyCharges,
      TotalCharges, n_services, PhoneService, Partner, gender and DeviceProtection. The strongest
      penalty tried (C = 0.003) keeps only tenure and MonthlyCharges (AP 0.593).
    - **Not adopted automatically.** L1 was not in the pre-declared candidate set, and the test
      set has already been used once. Adopting it would mean a second, disclosed use of the
      test set (see README / reply for the trade-off). It is a defensible option for a sparser,
      more interpretable v1.1.

14. **v1.1: L1 (lasso) penalty adopted because its performance is equivalent to L2 and it is simpler (decision 2026-12-06).**
    - *Why:* in the diagnostic above, L1 matched L2's CV performance with far fewer non-zero
      weights. Collinear duplicates are zeroed instead of being split into offsetting weights.
    - *How C was chosen (training CV only):* the one-standard-error rule. Pick the smallest C
      whose mean CV AP is within one SE of the best C. Best C = 10 (AP 0.6650, SE 0.0091), so the
      cut-off is 0.6559 and **C = 0.03** (AP 0.6563) is chosen. The rule was written down after
      the diagnostic table had been seen (training data only). An earlier informal suggestion of
      C = 0.1 was *not* used; the rule's result was kept.
    - *Result:* 17 of 47 weights non-zero; fields with no weight: DeviceProtection, Partner,
      PhoneService, TotalCharges, gender, n_services, charge_change. OOF (training) F1 0.636 vs
      0.634 (L2); AP 0.653 vs 0.662; AUC 0.842 vs 0.846; ECE 0.018 vs 0.012.
      Feature settings, class weighting (none) and the threshold policy are unchanged. The new
      threshold is 0.338.
    - All weights now have the signs the EDA suggests (e.g. MonthlyCharges +0.14, where L2 had
      −0.99 offset by fiber +1.20). Explanations stay grouped by concept, because fiber and
      charges remain correlated.
    - **Disclosure:** this is the second evaluation of the test split. v1.0 test results are recorded
      in `src/config.py` (PREVIOUS_VERSIONS) and shown in `test_evaluation.md`.

15. **v1.2: removed the two zero-weight engineered features (decision 2026-12-06).**
    - *Why:* n_services and charge_change had weight exactly 0 in v1.1 and are exact linear
      combinations of other inputs (decision 13). Removing them makes the pipeline cleaner.
    - *How:* `FeatureBuilder(engineered=["tenure_group", "avg_monthly_charge"])`. Everything else
      is unchanged, and the same one-SE rule re-selects C on training CV. The family comparison
      (v1.0) still uses the full four-feature bundle, so it stays reproducible.
    - *Unexpected but reported:* the rule now picks **C = 0.1**, not 0.03. Without the two
      columns the CV path shifted slightly: best AP 0.6655 at C = 0.3, cut-off 0.6570. C = 0.03
      scores 0.6563, just 0.0007 below, so the rule moves one step. The choice between 0.03 and
      0.1 sits on a knife-edge, and both perform equivalently. The rule's result was kept, not
      overridden.
    - *Result:* 45 inputs, 18 non-zero weights, threshold 0.373. Training CV: F1 0.637, AP
      0.661, AUC 0.846, ECE 0.008 (v1.1: 0.636 / 0.653 / 0.842 / 0.018). MonthlyCharges now gets
      zero weight: its information is carried by fiber, the streaming add-ons and
      avg_monthly_charge. Predictions on training rows correlate 0.994 with v1.1; 96% of
      customers get the same flag and the top-20% lists overlap 94%.
    - *Superseded files:* the v1.0 and v1.1 artifacts were later removed to keep the repository
      clean. Their recorded test results stay in `src/config.py` (`PREVIOUS_VERSIONS`).
    - **Disclosure:** third evaluation of the test split (see `test_evaluation.md`).

16. **Web delivery as a static site that scores in the browser (no model change).**
    - *Why:* free hosting (Cloudflare Pages) with no server that sleeps or holds customer files.
      The final model is linear, so the whole pipeline can be exported exactly as numbers.
    - *How:* `python -m src.export_web` writes the scaler means and scales, one-hot levels, weights,
      threshold and explanation baseline to `web/public/data/model.json`. It refuses to run if the
      fingerprints or the pipeline structure differ, and it re-checks every record before writing.
      `web/src/lib/` re-implements validation, features and scoring.
    - *Verified:* automated parity on all 7,043 records (risk within 1e-12, identical flags and
      ranks), 215 validation cases with identical messages, CSV parsing against pandas, and
      end-to-end browser tests on desktop and mobile. The build fails if parity fails.
    - *Displayed figures* come only from the exported files (see `web/README.md`, "What is shown").
      Observed churn labels and predicted risk are kept in separate, labelled sections. The sample
      customers page uses the held-out test split with its labels removed.

17. **Non-finite numbers rejected (validation fix found while porting).** pandas reads `inf`,
    `Infinity` and overflowing values such as `1e400` as numbers, so they previously passed
    validation. `validate_and_clean` now reports them as "must be numeric". The source data has none,
    so training, the split and the frozen model are unaffected (fingerprints unchanged).

## Encoding (verified in the saved pipeline; guarded by `test_encoding_never_imposes_order_on_categories`)
| fields | treatment | why |
|---|---|---|
| tenure, MonthlyCharges, TotalCharges, avg_monthly_charge | standardised number | real quantities, where "more" has meaning |
| SeniorCitizen | standardised 0/1 | two levels, so one weight is exactly equivalent to one-hot |
| gender, Partner, Dependents, PhoneService, PaperlessBilling | one 0/1 column | two levels: no order can be imposed |
| Contract, PaymentMethod, InternetService, MultipleLines, the 6 add-ons, tenure_group | one-hot, one column per level | no order or equal spacing is assumed, and each level gets its own weight |

No categorical field is coded as 0/1/2. tenure_group is ordered by nature but deliberately one-hot
encoded, so the model can give each tenure band its own effect.

## Engineered features (evaluated by CV as one bundle: +0.004 AP for L2)
| feature | definition | intended signal | evidence | final L1 weight |
|---|---|---|---|---|
| tenure_group | tenure binned 0–12 / 13–24 / 25–48 / 49+ (yearly cuts fixed in advance, not tuned) | churn falls steeply in year 1, not linearly | EDA 47.3% → 28.6% → 20.2% → 9.9%; removing it costs 0.006 AP (one of the largest single losses) | 0–12 band +0.24; other bands 0 |
| avg_monthly_charge | TotalCharges / tenure (MonthlyCharges if tenure = 0) | the customer's historical average bill (turns cumulative TotalCharges into a per-month figure) | R² 0.993 with MonthlyCharges; Lasso splits the charge signal between them | +0.17 |
| n_services | count of services held (phone, extra lines, internet, 6 add-ons) | engagement / ties to the company | exact sum of service columns already in the model (R² = 1); EDA shows a non-monotonic shape (peak at 3), which one linear weight cannot fit | 0 |
| charge_change | MonthlyCharges − avg_monthly_charge | a recent price change as a churn trigger | exact combination of two other inputs; its strongest pattern (0 ⇒ 61% churn) is a tenure = 1 artefact | 0 |

n_services and charge_change had zero weight in v1.1 and were **removed in v1.2** (entry 15).
In v1.2 the weights are: tenure_group 0–12 +0.37, 13–24 −0.09, 25–48 −0.09; avg_monthly_charge
+0.05.

## Outcome against the proposal's criteria (test set)
v1.2 (final), with v1.1 / v1.0 in brackets:
- F1 0.617 (0.621 / 0.626) ≥ 0.60: **met**
- ROC-AUC 0.842 (0.840 / 0.841) ≥ 0.83: **met**
- F1 gain over 3-feature baseline +0.011 (+0.016 / +0.021) ≥ 0.03: **not met** (v1.2 95%
  bootstrap interval −0.013 to +0.036)

The criteria were not changed. Across versions, the differences are ≤ 0.01 F1 and ≤ 0.002 AUC,
well inside the bootstrap uncertainty (F1 interval width ≈ 0.07). Each simplification was adopted
*because* training-CV performance was equivalent. Had a simpler version been clearly worse, it
would not have been adopted. The test set has now been evaluated three times. No version was
chosen *for* its test score, but repeated looks mean the test figures are no longer a fully
untouched estimate.

The honest conclusion stands: contract, tenure and monthly charges carry most of the predictive
signal in this dataset. The final model is well calibrated (ECE 0.012) and ranks churners
somewhat better (top-20% recall 0.497 vs 0.471), but it does not reach the margin the proposal
set.

## Limitations (apply to every result)
- **Snapshot, no dates.** Features and the churn label come from the same snapshot, so for
  churners, tenure and charges describe the account at departure. The model has not been validated
  as a forecast of future churn, and nothing here shows that outreach reduces churn.
- **Associations, not causes.** Explanations and churn-rate differences describe patterns in
  historical data. They do not say that changing a contract or payment method would change behaviour.
- **Fictional IBM sample data.** Results show what is achievable with this kind of data; they
  do not describe a real company.
- **Population.** Calibration and thresholds hold for customers like those in this file
  (tenure 0–72 months, monthly charges about 18–119). Scores outside those ranges are extrapolations.
- **Threshold choice.** The F1-optimal threshold (0.373 in v1.2) is a modelling convention, not a
  business optimum. With limited capacity, ranking and selecting the top *k* is the intended
  use.
