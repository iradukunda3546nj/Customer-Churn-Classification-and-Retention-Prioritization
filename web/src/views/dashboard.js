// Dashboard: observed history (labels in the sample data) kept visibly separate from model
// performance (held-out test), plus how the model's scores are driven. All numbers come from
// dashboard.json, exported from the project's verified outputs.

import { loadDashboard, loadModel } from "../data.js";
import { FIELD_LABELS } from "../fields.js";
import { fixed, int, pct } from "../lib/format.js";
import { barChart, dataTable } from "../ui/charts.js";
import { html, mount } from "../ui/html.js";
import { icons } from "../ui/icons.js";
import { pageHeader, provenance, statTile } from "../ui/layout.js";

const RATE_CHARTS = [
  ["Contract", "Churn rate by contract type"],
  ["tenure_group", "Churn rate by tenure (months)"],
  ["InternetService", "Churn rate by internet service"],
  ["PaymentMethod", "Churn rate by payment method"],
];

function rateCard(key, title, rows) {
  const name = FIELD_LABELS[key];
  const items = rows.map((r) => ({
    label: r.level,
    value: r.rate,
    display: pct(r.rate),
    tip: `${name} ${r.level}: ${int(r.churners)} of ${int(r.n)} customers churned (${pct(r.rate)})`,
  }));
  return html`<article class="card">
    <h3>${title}</h3>
    <p class="card-sub">Observed churn rate · highest highlighted</p>
    ${barChart({ label: title, items, emphasis: "max" })}
    ${dataTable(title, [name, "Customers", "Churned (observed)", "Churn rate"],
      rows.map((r) => [r.level, int(r.n), int(r.churners), pct(r.rate)]))}
  </article>`;
}

function criteriaSentence(criteria) {
  const all = Object.values(criteria);
  const met = all.filter((c) => c.met).length;
  return `${met} of ${all.length} proposal acceptance criteria are met on the test set.`;
}

export async function render(el) {
  const [d, model] = await Promise.all([loadDashboard(), loadModel()]);
  const o = d.observed;
  const t = d.test.selected;
  const drivers = [...d.drivers.groups].sort((a, b) => b.mean_abs_log_odds - a.mean_abs_log_odds);

  mount(el, html`
    ${pageHeader("Telecom customer", "churn risk", "Find customers at higher risk of leaving, see why the model scores them that way, and plan retention outreach.")}
    <div class="notice" role="note">${icons.info}<p><strong>About this data.</strong> IBM's Telco Customer Churn
      sample: a fictional company, ${int(o.n)} customers, one snapshot without dates. Scores estimate churn risk
      for customers like these; they are not forecasts for a particular month and do not show that contacting
      customers reduces churn.</p></div>

    <section aria-labelledby="hist-h">
      <h2 id="hist-h" class="section-title">Historical data <span class="tag">observed labels</span></h2>
      <div class="tiles tiles-3">
        ${statTile(icons.users, "Customers in the dataset", int(o.n), "All records in the source file")}
        ${statTile(icons.userX, "Customers who churned", int(o.churners), "Observed in the snapshot", "accent")}
        ${statTile(icons.gauge, "Observed churn rate", pct(o.rate), `${int(o.churners)} of ${int(o.n)}`, "accent")}
      </div>
    </section>

    <section aria-labelledby="perf-h">
      <h2 id="perf-h" class="section-title">Model performance <span class="tag">held-out test, ${int(t.n)} customers</span></h2>
      <div class="tiles tiles-4">
        ${statTile(icons.target, "ROC-AUC", fixed(t.roc_auc), "Ranking quality (0.5 = chance)")}
        ${statTile(icons.check, "F1 for churners", fixed(t.f1), `Precision ${pct(t.precision)} · recall ${pct(t.recall)}`)}
        ${statTile(icons.flag, "Flagged at threshold", `${int(t.n_flagged)}`, `of ${int(t.n)} (threshold ${pct(model.threshold)}, set on training data)`)}
        ${statTile(icons.users, "Churners in top 20%", pct(t.top_recall), `Recall among the ${int(t.top_k)} highest scores`)}
      </div>
      <p class="fine">Model v${model.info.version}: ${model.info.description}.
        ${criteriaSentence(d.test.acceptance_criteria)}
        <a href="#/model">Full evaluation, limitations and sources</a>.</p>
    </section>

    <section aria-labelledby="rates-h">
      <h2 id="rates-h" class="section-title">Who churned <span class="tag">observed, all ${int(o.n)} customers</span></h2>
      <div class="grid-2">${RATE_CHARTS.map(([key, title]) => rateCard(key, title, o.by[key]))}</div>
      <p class="fine">Associations in a historical snapshot, not causes.</p>
    </section>

    <section aria-labelledby="drivers-h">
      <h2 id="drivers-h" class="section-title">What moves the model's scores</h2>
      <div class="grid-2">
        <article class="card">
          <h3>Average contribution by input group</h3>
          <p class="card-sub">Mean absolute log-odds contribution, held-out test customers (n = ${int(d.drivers.n)})</p>
          ${barChart({ label: "Average contribution by input group", items: drivers.map((g) => ({
            label: g.group, value: g.mean_abs_log_odds, display: fixed(g.mean_abs_log_odds, 2),
            tip: `${g.group}: moves scores by ${fixed(g.mean_abs_log_odds, 2)} log-odds on average` })) })}
          ${dataTable("Average contribution by input group", ["Group", "Mean |log-odds|"],
            drivers.map((g) => [g.group, fixed(g.mean_abs_log_odds, 3)]))}
          <p class="fine">How far each group moves scores away from the average training profile. This is model
            behaviour, not evidence of cause.</p>
        </article>
        <article class="card card-cta">
          <h3>Put the model to work</h3>
          <ul class="cta-list">
            <li><a href="#/predict">${icons.predict}<span><strong>Score one customer</strong>All 19 inputs, with an explanation</span></a></li>
            <li><a href="#/batch">${icons.batch}<span><strong>Score a CSV file</strong>Ranked, downloadable results; the file stays in your browser</span></a></li>
            <li><a href="#/customers">${icons.customers}<span><strong>Explore sample customers</strong>${int(d.split.test_rows)} held-out records, ranked by risk</span></a></li>
          </ul>
        </article>
      </div>
    </section>
    ${provenance(d)}
  `);
}
