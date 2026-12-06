// Dashboard: headline figures and observed churn rates. All numbers come from dashboard.json,
// exported from the project's verified outputs. Accuracy is (TP + TN) / n of the held-out test
// confusion matrix in reports/test_evaluation.json.

import { loadDashboard } from "../data.js";
import { FIELD_LABELS } from "../fields.js";
import { int, pct } from "../lib/format.js";
import { barChart, dataTable } from "../ui/charts.js";
import { html, mount } from "../ui/html.js";
import { icons } from "../ui/icons.js";
import { pageHeader, statTile } from "../ui/layout.js";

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
    ${barChart({ label: title, items, emphasis: "max" })}
    ${dataTable(title, [name, "Customers", "Churned (observed)", "Churn rate"],
      rows.map((r) => [r.level, int(r.n), int(r.churners), pct(r.rate)]))}
  </article>`;
}

export async function render(el) {
  const d = await loadDashboard();
  const o = d.observed;
  const t = d.test.selected;
  const cm = t.confusion_matrix;
  const correct = cm.tp + cm.tn;

  mount(el, html`
    ${pageHeader("Telecom customer", "churn risk", "Find customers at higher risk of leaving, see why the model scores them that way, and plan retention outreach.")}
    <div class="tiles tiles-4">
      ${statTile(icons.users, "Total customers", int(o.n))}
      ${statTile(icons.userX, "Churned customers", int(o.churners), "", "accent")}
      ${statTile(icons.gauge, "Churn rate", pct(o.rate), "", "accent")}
      ${statTile(icons.target, "Model accuracy", pct(correct / t.n), `${int(correct)} of ${int(t.n)} unseen customers`)}
    </div>

    <section aria-labelledby="rates-h">
      <h2 id="rates-h" class="section-title">Who churned</h2>
      <div class="grid-2">${RATE_CHARTS.map(([key, title]) => rateCard(key, title, o.by[key]))}</div>
    </section>
  `);
}
