// Model & limitations: version, held-out evaluation against baselines, acceptance criteria
// (including the one not met), calibration, weights, test-set use, limitations and sources.

import { loadDashboard, loadModel } from "../data.js";
import { FIELD_LABELS } from "../fields.js";
import { featureLabel, fixed, int, isoDate, pct, shortHash, signed } from "../lib/format.js";
import { calibrationSvg, dataTable, divergingChart, responsiveSvg } from "../ui/charts.js";
import { html, mount } from "../ui/html.js";
import { icons } from "../ui/icons.js";
import { pageHeader, provenance } from "../ui/layout.js";

const CRITERIA_LABELS = {
  "test_f1_ge_0.60": ["Test F1 ≥ 0.60", (v) => fixed(v)],
  "test_roc_auc_ge_0.83": ["Test ROC-AUC ≥ 0.83", (v) => fixed(v)],
  "f1_gain_over_3feature_ge_0.03": ["F1 at least 0.03 above the 3-feature baseline", (v) => signed(v, 3)],
};
const CI_KEYS = {
  "test_f1_ge_0.60": "f1", "test_roc_auc_ge_0.83": "roc_auc", "f1_gain_over_3feature_ge_0.03": "f1_gain_over_baseline",
};

export async function render(el) {
  const [d, model] = await Promise.all([loadDashboard(), loadModel()]);
  const info = model.info;
  const T = d.test;
  const cols = [["Final model (v" + info.version + ")", T.selected], ["Baseline: Contract + tenure + MonthlyCharges", T.baseline_3feature], ["Majority class (never flags)", T.majority_baseline]];
  const metricRows = [
    ["Threshold (set on training data)", (m) => fixed(m.threshold)],
    ["Customers flagged", (m) => int(m.n_flagged)],
    ["Precision (flagged who churned)", (m) => pct(m.precision)],
    ["Recall (churners flagged)", (m) => pct(m.recall)],
    ["F1 for churners", (m) => fixed(m.f1)],
    ["ROC-AUC", (m) => fixed(m.roc_auc)],
    ["Average precision", (m) => fixed(m.average_precision)],
    [`Recall in top 20% (${int(T.selected.top_k)} customers)`, (m) => pct(m.top_recall)],
    ["Brier score (lower is better)", (m) => fixed(m.brier)],
  ];
  const cm = T.selected.confusion_matrix;
  const labels = { ...FIELD_LABELS };
  const weights = d.weights.map((w) => ({
    label: featureLabel(w.feature, labels), value: w.weight, display: signed(w.weight),
    tip: `${featureLabel(w.feature, labels)}: weight ${signed(w.weight, 3)}`,
  }));
  const cal = T.calibration.table;
  const previous = T.test_set_use.previous;

  mount(el, html`
    ${pageHeader("Model &", "limitations", "What the model is, how well it did on customers it never saw, and what the score can and cannot tell you.")}
    <div class="grid-2">
      <section class="card" aria-labelledby="ver-h">
        <h2 id="ver-h" class="card-title">Model version</h2>
        <dl class="kv">
          <div><dt>Version</dt><dd>v${info.version}, frozen ${isoDate(info.frozen_at_utc)}</dd></div>
          <div><dt>Model</dt><dd>${info.description}, C = ${info.C}</dd></div>
          <div><dt>Inputs</dt><dd>19 fields → ${info.n_inputs} encoded inputs, ${info.non_zero_weights} with non-zero weight</dd></div>
          <div><dt>Threshold</dt><dd>${fixed(info.threshold)}: maximises churn F1 on 5-fold out-of-fold training scores; flag if risk ≥ threshold</dd></div>
          <div><dt>Ranking</dt><dd>Risk descending, ties by customer ID</dd></div>
          <div><dt>Trained with</dt><dd>scikit-learn ${info.scikit_learn}; artifact SHA-256 <code>${shortHash(info.artifact_sha256)}</code></dd></div>
          <div><dt>Scoring here</dt><dd>In your browser from the exported preprocessing and weights; matches the Python pipeline on all 7,043 records (automated test)</dd></div>
        </dl>
      </section>
      <section class="card" aria-labelledby="crit-h">
        <h2 id="crit-h" class="card-title">Proposal acceptance criteria</h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="Acceptance criteria (table)"><table>
          <thead><tr><th scope="col">Criterion</th><th scope="col" class="num">Result</th><th scope="col" class="num">95% interval</th><th scope="col">Status</th></tr></thead>
          <tbody>${Object.entries(T.acceptance_criteria).map(([k, c]) => {
            const [name, fmt] = CRITERIA_LABELS[k] || [k, (v) => fixed(v)];
            const ci = T.bootstrap_95ci[CI_KEYS[k]];
            return html`<tr><th scope="row">${name}</th><td class="num">${fmt(c.value)}</td>
              <td class="num">${ci ? `${fmt(ci[0])} to ${fmt(ci[1])}` : "–"}</td>
              <td>${c.met ? html`<span class="badge badge-ok">${icons.check}Met</span>` : html`<span class="badge badge-bad">${icons.cross}Not met</span>`}</td></tr>`;
          })}</tbody>
        </table></div>
        <p class="fine">Criteria were fixed in the proposal and not changed. Intervals: stratified bootstrap of the test set
          (2,000 resamples).</p>
      </section>
    </div>

    <section class="card" aria-labelledby="perf-h">
      <h2 id="perf-h" class="card-title">Held-out test performance <span class="tag">${int(T.selected.n)} customers, ${int(T.selected.n_churn)} churners</span></h2>
      <div class="table-scroll" tabindex="0" role="region" aria-label="Test metrics (table)"><table class="metrics-table">
        <thead><tr><th scope="col">Metric</th>${cols.map(([n]) => html`<th scope="col" class="num">${n}</th>`)}</tr></thead>
        <tbody>${metricRows.map(([n, f]) => html`<tr><th scope="row">${n}</th>${cols.map(([, m]) => html`<td class="num">${f(m)}</td>`)}</tr>`)}</tbody>
      </table></div>
      <p class="fine">Training cross-validation (out-of-fold, ${int(d.cv.metrics.n)} customers): F1 ${fixed(d.cv.metrics.f1)},
        ROC-AUC ${fixed(d.cv.metrics.roc_auc)}. The model, features and threshold were fixed from training data before the test evaluation.</p>
    </section>

    <div class="grid-2">
      <section class="card" aria-labelledby="cm-h">
        <h2 id="cm-h" class="card-title">Flags vs observed outcomes (test)</h2>
        <div class="table-scroll" tabindex="0" role="region" aria-label="Flags vs outcomes (table)"><table class="confusion">
          <thead><tr><td></td><th scope="col" class="num">Flagged</th><th scope="col" class="num">Not flagged</th></tr></thead>
          <tbody>
            <tr><th scope="row">Churned</th><td class="num cm-good">${int(cm.tp)}</td><td class="num">${int(cm.fn)}</td></tr>
            <tr><th scope="row">Stayed</th><td class="num">${int(cm.fp)}</td><td class="num cm-good">${int(cm.tn)}</td></tr>
          </tbody></table></div>
        <p class="fine">Of ${int(T.selected.n_flagged)} flagged customers, ${int(cm.tp)} churned (precision ${pct(T.selected.precision)}).
          Of ${int(T.selected.n_churn)} churners, ${int(cm.tp)} were flagged (recall ${pct(T.selected.recall)}).
          A lower threshold flags more customers: more churners found, more contacts wasted.</p>
      </section>
      <section class="card" aria-labelledby="cal-h">
        <h2 id="cal-h" class="card-title">Calibration (test)</h2>
        <p class="card-sub">Expected calibration error ${fixed(T.calibration.ece)} · scores close to the diagonal mean a risk of 30% is observed about 30% of the time</p>
        <div class="svg-chart" id="cal-chart"></div>
        ${dataTable("Calibration by score decile", ["Decile", "Customers", "Mean predicted", "Observed rate"],
          cal.mean_predicted.map((p, i) => [String(i + 1), int(cal.n[i]), pct(p), pct(cal.observed_rate[i])]))}
      </section>
    </div>

    <section class="card" aria-labelledby="w-h">
      <h2 id="w-h" class="card-title">Model weights <span class="tag">${weights.length} non-zero of ${info.n_inputs}</span></h2>
      <p class="card-sub">Numeric inputs: change in log-odds per standard deviation. Categories: log-odds added when a customer has that value (one column per value). Associations, not causes.</p>
      ${divergingChart({ label: "Non-zero model weights", items: weights, posLabel: "Raises risk", negLabel: "Lowers risk" })}
      ${dataTable("Non-zero model weights", ["Input", "Weight"], d.weights.map((w) => [featureLabel(w.feature, labels), fixed(w.weight, 4)]))}
      <p class="fine">Fields with no weight in this version: ${Object.entries(model.spec.field_use)
        .filter(([, u]) => !u.direct_weight).map(([f, u]) => `${FIELD_LABELS[f]}${u.via_engineered.length ? " (used through average monthly charge)" : ""}`).join(", ")}.
        Charges and services are strongly correlated, so single weights should not be read in isolation; the
        per-customer explanations group them.</p>
    </section>

    <div class="grid-2">
      <section class="card" aria-labelledby="use-h">
        <h2 id="use-h" class="card-title">Test-set use</h2>
        <p>${T.test_set_use.disclosure}</p>
        <ul class="plain-list">${previous.map((p) => html`<li>v${p.version} (${p.model}): F1 ${fixed(p.selected.f1)}, ROC-AUC ${fixed(p.selected.roc_auc)}</li>`)}
          <li>v${info.version} (this model): F1 ${fixed(T.selected.f1)}, ROC-AUC ${fixed(T.selected.roc_auc)}</li></ul>
      </section>
      <section class="card" aria-labelledby="lim-h">
        <h2 id="lim-h" class="card-title">How to read the score</h2>
        <ul class="plain-list">
          <li>The score is the model's estimated churn probability for customers with this profile in the sample data. It is not a forecast for a particular month: the data has no dates.</li>
          <li>Inputs and churn are associated, not shown to cause each other. A high score does not mean outreach will change the outcome; no outreach was tested.</li>
          <li>The data describes a fictional company. Applying the model to another customer base needs fresh validation.</li>
          <li>The priority indicator (risk × monthly charges) is a ranking aid, not expected revenue or savings.</li>
          <li>Over the simple 3-feature baseline, the F1 gain (${signed(T.acceptance_criteria["f1_gain_over_3feature_ge_0.03"].value, 3)}) is small and uncertain.</li>
        </ul>
      </section>
    </div>
    ${provenance(d)}`);

  responsiveSvg(el.querySelector("#cal-chart"), (w) => calibrationSvg({ predicted: cal.mean_predicted, observed: cal.observed_rate, n: cal.n }, w));
}
