// At-risk customers in the labelled SAMPLE data: the 1,409 held-out test customers of the IBM
// Telco sample, scored in the browser. Their historical churn labels are not loaded here, so
// this page shows only model output, exactly as for a new customer file.

import { loadModel, loadSample } from "../data.js";
import { int, pct } from "../lib/format.js";
import { html, mount } from "../ui/html.js";
import { icons } from "../ui/icons.js";
import { pageHeader, statTile } from "../ui/layout.js";
import { renderResults } from "../ui/results.js";

export async function render(el) {
  const [model, { scored }] = await Promise.all([loadModel(), loadSample()]);
  const flagged = scored.filter((r) => r.flagged).length;
  const mean = scored.reduce((s, r) => s + r.churn_risk, 0) / scored.length;

  mount(el, html`
    ${pageHeader("At-risk", "customers", "Customers ranked by the model's churn risk, with reasons and downloadable outreach lists.", "Sample data")}
    <div class="notice notice-sample" role="note">${icons.info}<p><strong>Sample data.</strong> These are the
      ${int(scored.length)} held-out test customers from the IBM Telco sample (fictional). They were never used to
      train the model. Their historical churn labels are not shown here; this page shows model scores only.
      To rank your own customers, use <a href="#/batch">Batch scoring</a>.</p></div>
    <div class="tiles tiles-4">
      ${statTile(icons.users, "Customers in sample", int(scored.length), "Held-out test split")}
      ${statTile(icons.flag, "Flagged", int(flagged), `${pct(flagged / scored.length)} of customers`, "accent")}
      ${statTile(icons.gauge, "Average churn risk", pct(mean), "Mean model score")}
      ${statTile(icons.target, "Flag threshold", pct(model.threshold), "Chosen on training data (max F1)")}
    </div>
    <div class="card" id="sample-table"></div>`);
  renderResults(el.querySelector("#sample-table"), { model, scored, fileLabel: "sample", isSample: true });
}
