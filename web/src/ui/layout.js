// Page-level building blocks shared by the views.

import { int, isoDate, shortHash } from "../lib/format.js";
import { html } from "./html.js";
import { icons } from "./icons.js";

export function pageHeader(plain, accent, subtitle, badge = null) {
  return html`<header class="page-header">
    <h1 tabindex="-1">${plain} <span class="accent">${accent}</span>${badge ? html` <span class="badge badge-sample">${badge}</span>` : ""}</h1>
    <p class="subtitle">${subtitle}</p>
  </header>`;
}

export function statTile(icon, label, value, note = "", tone = "") {
  return html`<div class="tile ${tone ? `tile-${tone}` : ""}">
    <span class="tile-icon">${icon}</span>
    <div><p class="tile-label">${label}</p><p class="tile-value">${value}</p>${note ? html`<p class="tile-note">${note}</p>` : ""}</div>
  </div>`;
}

export function loadingState(text = "Loading…") {
  return html`<div class="state state-loading" role="status"><span class="spinner" aria-hidden="true"></span><p>${text}</p></div>`;
}

export function errorState(title, detail, retry = true) {
  return html`<div class="state state-error" role="alert">${icons.alert}<div><p><strong>${title}</strong></p><p>${detail}</p>
    ${retry ? html`<button class="btn" data-action="retry">Try again</button>` : ""}</div></div>`;
}

/** Where the numbers on a page come from. */
export function provenance(d) {
  const s = d.sources;
  return html`<details class="provenance">
    <summary>Sources of these figures</summary>
    <ul>
      <li>Observed counts and rates: <code>${s.data_file}</code> (SHA-256 <code>${shortHash(s.data_sha256)}</code>), all ${int(d.observed.n)} rows.</li>
      <li>Test metrics: <code>${s.test_evaluation}</code>, evaluated ${isoDate(s.test_evaluated_at_utc)} on the held-out ${int(d.split.test_rows)} customers.</li>
      <li>Model and threshold: <code>${s.model_metadata}</code>, frozen ${isoDate(s.frozen_at_utc)}; artifact SHA-256 <code>${shortHash(s.model_artifact_sha256)}</code>.</li>
      <li>Exported for this site by <code>${s.generated_by}</code>, which checks the fingerprints first.</li>
    </ul>
  </details>`;
}
