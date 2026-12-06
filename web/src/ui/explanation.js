// Per-customer score card and grouped explanation, shared by the Predict page and result tables.

import { FIELD_LABELS, VALUE_LABELS } from "../fields.js";
import { pct, signed } from "../lib/format.js";
import { divergingChart } from "./charts.js";
import { html } from "./html.js";
import { icons } from "./icons.js";

export function statusBadge(flagged) {
  return flagged
    ? html`<span class="badge badge-flag">${icons.flag}Flagged</span>`
    : html`<span class="badge badge-clear">Not flagged</span>`;
}

/** Risk meter: the score on a 0-100% track with the decision threshold marked. */
export function riskMeter(risk, threshold) {
  return html`<div class="meter" role="img" aria-label="Churn risk ${pct(risk)}; flag threshold ${pct(threshold)}">
    <div class="meter-track"><div class="meter-fill ${risk >= threshold ? "is-flagged" : ""}" data-w="${risk}"></div>
      <div class="meter-threshold" data-x="${threshold}"></div></div>
    <div class="meter-scale" aria-hidden="true"><span>0%</span><span class="meter-threshold-label" data-x="${threshold}">threshold ${pct(threshold)}</span><span>100%</span></div>
  </div>`;
}

function valueText(field, value) {
  const label = VALUE_LABELS[field]?.[value];
  return label ?? (typeof value === "number" ? String(value) : value);
}

/** Explanation of one cleaned record by concept group (exact for this linear model). */
export function explanationBlock(model, rec) {
  const ex = model.explain(rec);
  const items = ex.contributions.map((c) => ({
    label: c.group,
    value: c.log_odds,
    display: signed(c.log_odds),
    tip: `${c.group}: ${signed(c.log_odds)} log-odds (${c.log_odds >= 0 ? "raises" : "lowers"} the score)`,
  }));
  return html`<div class="explanation">
    ${divergingChart({ label: "Contribution of each input group to this customer's score", items, posLabel: "Raises risk", negLabel: "Lowers risk" })}
    <p class="fine">Bars show how far each group of inputs moves this customer's score away from the
    average training profile (risk ${pct(ex.average_profile_risk)}), in log-odds; the bars add up to the
    difference exactly. They describe how the model scores, not what causes churn.</p>
    <dl class="inputs-grid">
      ${ex.contributions.map((c) => html`<div><dt>${c.group}</dt><dd>${c.fields
        .map((f) => `${FIELD_LABELS[f]}: ${valueText(f, rec[f])}`).join(" · ")}</dd></div>`)}
    </dl>
  </div>`;
}
