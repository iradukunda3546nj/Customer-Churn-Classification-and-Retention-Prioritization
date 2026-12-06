// Per-customer score card and explanation, shared by the Predict page and result tables.
// The numbers come from src/lib/insights.js (tested against Python).

import { pct, signed } from "../lib/format.js";
import { MIN_EFFECT, fieldContributions, scoreLevers } from "../lib/insights.js";
import { divergingChart } from "./charts.js";
import { html } from "./html.js";
import { icons } from "./icons.js";

export function statusBadge(flagged) {
  return flagged
    ? html`<span class="badge badge-flag">${icons.flag}Flagged</span>`
    : html`<span class="badge badge-clear">Not flagged</span>`;
}

/** One plain sentence for the decision, from the model's threshold. */
export function statusLine(flagged) {
  return flagged
    ? html`<p class="status-line is-flagged">${icons.flag}This customer is at high risk of churning.</p>`
    : html`<p class="status-line">${icons.check}This customer is not likely to churn.</p>`;
}

/** Risk meter: the score on a 0-100% track with the decision threshold marked. */
export function riskMeter(risk, threshold) {
  return html`<div class="meter" role="img" aria-label="Churn risk ${pct(risk)}; flag threshold ${pct(threshold)}">
    <div class="meter-track"><div class="meter-fill ${risk >= threshold ? "is-flagged" : ""}" data-w="${risk}"></div>
      <div class="meter-threshold" data-x="${threshold}"></div></div>
    <div class="meter-scale" aria-hidden="true"><span>0%</span><span class="meter-threshold-label" data-x="${threshold}">threshold ${pct(threshold)}</span><span>100%</span></div>
  </div>`;
}

/** Concise summary: what raises and lowers this score, and what would lower it. */
export function explanationBlock(model, rec, { chart = false } = {}) {
  const fields = fieldContributions(model, rec);
  const up = fields.filter((f) => f.logOdds >= MIN_EFFECT).sort((a, b) => b.logOdds - a.logOdds).slice(0, 3);
  const down = fields.filter((f) => f.logOdds <= -MIN_EFFECT).sort((a, b) => a.logOdds - b.logOdds).slice(0, 3);
  const risk = model.risk(rec);
  const levers = risk >= model.threshold ? scoreLevers(model, rec) : [];
  const list = (items, cls) => html`<ul class="factor-list ${cls}">${items.map((f) => html`<li>${f.text}</li>`)}</ul>`;

  let chartBlock = "";
  if (chart) {
    const ex = model.explain(rec);
    chartBlock = divergingChart({
      label: "Contribution of each input group to this customer's score",
      items: ex.contributions.map((c) => ({
        label: c.group, value: c.log_odds, display: signed(c.log_odds),
        tip: `${c.group}: ${c.log_odds >= 0 ? "raises" : "lowers"} the score`,
      })),
      posLabel: "Raises risk", negLabel: "Lowers risk",
    });
  }

  return html`<div class="explanation">
    ${chartBlock}
    <div class="summary-grid">
      <div class="summary-col"><h4>Raising the risk</h4>${up.length ? list(up, "is-up") : html`<p class="muted">Nothing stands out.</p>`}</div>
      <div class="summary-col"><h4>Lowering the risk</h4>${down.length ? list(down, "is-down") : html`<p class="muted">Nothing stands out.</p>`}</div>
    </div>
    ${levers.length ? html`<div class="levers"><h4>What would lower the score</h4>
      <ul>${levers.map((l) => html`<li><span>${l.text}</span><strong>${pct(risk)} → ${pct(l.risk)}</strong></li>`)}</ul></div>` : ""}
  </div>`;
}
