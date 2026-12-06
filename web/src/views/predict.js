// Score one customer from a grouped form. Every model input is required and starts empty: no
// value is ever filled in by default. The record goes through the same validator and model as
// uploaded files.

import { loadModel, loadSample } from "../data.js";
import { FIELD_LABELS, FORM_GROUPS, NUMERIC_HINTS, VALUE_LABELS, fieldUseNote } from "../fields.js";
import { money, pct } from "../lib/format.js";
import { InputValidationError, validateAndClean } from "../lib/validate.js";
import { explanationBlock, riskMeter, statusBadge } from "../ui/explanation.js";
import { html, mount } from "../ui/html.js";
import { icons } from "../ui/icons.js";
import { pageHeader } from "../ui/layout.js";

const NUMERIC = new Set(["tenure", "MonthlyCharges", "TotalCharges"]);
const PHONE_DEPENDENT = ["MultipleLines"];

function choiceField(name, levels, spec) {
  const note = fieldUseNote(name, spec);
  const options = name === "SeniorCitizen" ? ["0", "1"] : levels;
  const label = (v) => VALUE_LABELS[name]?.[v] ?? v;
  if (options.length > 3) {
    return html`<div class="form-field" data-field="${name}">
      <label for="f-${name}">${FIELD_LABELS[name]}</label>
      <select id="f-${name}" name="${name}" required aria-describedby="e-${name}${note ? ` n-${name}` : ""}">
        <option value="">Select…</option>${options.map((v) => html`<option value="${v}">${label(v)}</option>`)}
      </select>
      ${note ? html`<p class="field-note" id="n-${name}">${note}</p>` : ""}
      <p class="field-error" id="e-${name}" hidden></p>
    </div>`;
  }
  return html`<fieldset class="form-field choice" data-field="${name}" aria-describedby="e-${name}${note ? ` n-${name}` : ""}">
    <legend>${FIELD_LABELS[name]}</legend>
    <div class="segmented">${options.map((v) => html`<label><input type="radio" name="${name}" value="${v}" required><span>${label(v)}</span></label>`)}</div>
    ${note ? html`<p class="field-note" id="n-${name}">${note}</p>` : ""}
    <p class="field-note lock-note" id="l-${name}" hidden></p>
    <p class="field-error" id="e-${name}" hidden></p>
  </fieldset>`;
}

function numberField(name, spec) {
  const note = fieldUseNote(name, spec);
  return html`<div class="form-field" data-field="${name}">
    <label for="f-${name}">${FIELD_LABELS[name]}</label>
    <input id="f-${name}" name="${name}" type="text" inputmode="decimal" autocomplete="off" aria-describedby="h-${name} e-${name}${note ? ` n-${name}` : ""}">
    <p class="field-note" id="h-${name}">${NUMERIC_HINTS[name]}</p>
    ${note ? html`<p class="field-note" id="n-${name}">${note}</p>` : ""}
    <p class="field-error" id="e-${name}" hidden></p>
  </div>`;
}

export async function render(el) {
  const model = await loadModel();
  const spec = model.spec;
  const schema = spec.input;
  const levels = schema.categorical_levels;
  const columns = [schema.id_column, ...schema.feature_columns];
  let sampleIndex = 0;
  let sampleId = null;

  mount(el, html`
    ${pageHeader("Score a", "customer", "Enter every model input. Nothing is pre-filled or assumed; the score is computed in your browser.")}
    <div class="predict-layout">
      <form class="card predict-form" novalidate aria-labelledby="form-h">
        <h2 id="form-h" class="sr-only">Customer inputs</h2>
        <div class="form-actions-top">
          <button type="button" class="btn" data-action="sample">Fill with a sample customer</button>
          <button type="button" class="btn btn-ghost" data-action="clear">Clear form</button>
        </div>
        <div class="notice notice-sample" id="sample-note" role="status" hidden></div>
        <div class="form-field" data-field="customerID">
          <label for="f-customerID">Customer ID</label>
          <input id="f-customerID" name="customerID" type="text" autocomplete="off" aria-describedby="h-customerID e-customerID">
          <p class="field-note" id="h-customerID">Labels the result only; it is never a model input.</p>
          <p class="field-error" id="e-customerID" hidden></p>
        </div>
        ${FORM_GROUPS.map((g) => html`<fieldset class="form-group"><legend>${g.title}</legend><div class="form-grid">
          ${g.fields.map((f) => (NUMERIC.has(f) ? numberField(f, spec) : choiceField(f, levels[f] || ["0", "1"], spec)))}
        </div></fieldset>`)}
        <div class="form-actions"><button type="submit" class="btn btn-primary btn-large">Score customer</button></div>
      </form>
      <aside class="card result-panel" aria-labelledby="result-h" aria-live="polite">
        <h2 id="result-h">Churn risk</h2>
        <div id="result"><div class="state state-empty">${icons.predict}<p>Fill in all fields and select <strong>Score customer</strong>.</p></div></div>
      </aside>
    </div>`);

  const form = el.querySelector("form");
  const result = el.querySelector("#result");
  const radios = (name) => [...form.querySelectorAll(`input[type=radio][name="${name}"]`)];
  const getValue = (name) => {
    const r = radios(name);
    if (r.length) return r.find((x) => x.checked)?.value ?? "";
    return form.querySelector(`[name="${name}"]`).value;
  };
  const setValue = (name, value) => {
    const r = radios(name);
    if (r.length) r.forEach((x) => { x.checked = x.value === value; });
    else form.querySelector(`[name="${name}"]`).value = value;
  };

  // A dependent service field has exactly one valid value when its parent service is "No".
  const syncDependents = () => {
    const rules = [["PhoneService", PHONE_DEPENDENT, "No phone service"], ["InternetService", schema.internet_addons, "No internet service"]];
    for (const [parent, children, none] of rules) {
      const p = getValue(parent);
      const parentNo = p === "No";
      for (const child of children) {
        const lock = form.querySelector(`#l-${child}`);
        radios(child).forEach((x) => {
          x.disabled = p === "" || (parentNo ? x.value !== none : x.value === none);
          if (parentNo) x.checked = x.value === none;
          else if (x.value === none) x.checked = false;
        });
        lock.hidden = !(p === "" || parentNo);
        lock.textContent = p === ""
          ? `Choose ${FIELD_LABELS[parent].toLowerCase()} first.`
          : `Set to "${none}" because ${FIELD_LABELS[parent].toLowerCase()} is "No"; the model only accepts this combination.`;
      }
    }
  };

  const clearErrors = () => {
    form.querySelectorAll(".field-error").forEach((p) => { p.hidden = true; p.textContent = ""; });
    form.querySelectorAll("[aria-invalid]").forEach((x) => x.removeAttribute("aria-invalid"));
  };

  const showErrors = (issues) => {
    const byField = new Map();
    for (const issue of issues) {
      const field = (issue.message.match(/^(?:missing required column\(s\): )?'([^']+)'/) || [])[1];
      const key = columns.includes(field) ? field : null;
      if (key && !byField.has(key)) byField.set(key, issue.message);
    }
    byField.forEach((msg, field) => {
      const p = form.querySelector(`#e-${field}`);
      p.hidden = false;
      p.textContent = friendly(msg, field);
      form.querySelectorAll(`[name="${field}"]`).forEach((x) => x.setAttribute("aria-invalid", "true"));
    });
    mount(result, html`<div class="state state-error" role="alert">${icons.alert}<div>
      <p><strong>${byField.size} field${byField.size === 1 ? "" : "s"} need${byField.size === 1 ? "s" : ""} attention</strong></p>
      <ul class="error-links">${[...byField].map(([f, m]) => html`<li><a href="#f-${f}" data-focus="${f}">${FIELD_LABELS[f]}</a>: ${friendly(m, f)}</li>`)}</ul>
    </div></div>`);
  };

  const score = () => {
    clearErrors();
    const row = columns.map(getValue);
    let rec;
    try {
      [rec] = validateAndClean({ columns, rows: [row] }, schema);
    } catch (err) {
      if (err instanceof InputValidationError) return showErrors(err.issues);
      throw err;
    }
    const risk = model.risk(rec);
    const flagged = risk >= model.threshold;
    mount(result, html`
      <p class="result-id">Customer <span class="mono">${rec.customerID}</span>${sampleId === rec.customerID ? html` <span class="badge badge-sample">Sample data</span>` : ""}</p>
      <p class="result-risk">${pct(risk)}</p>
      ${riskMeter(risk, model.threshold)}
      <p>${statusBadge(flagged)} ${flagged
        ? `At or above the ${pct(model.threshold)} threshold, so this customer would be flagged for outreach.`
        : `Below the ${pct(model.threshold)} threshold, so this customer would not be flagged.`}</p>
      <dl class="kv">
        <div><dt>Priority indicator</dt><dd>${money(risk * rec.MonthlyCharges)} <span class="fine">(risk × monthly charges; a ranking aid only)</span></dd></div>
        <div><dt>Model</dt><dd>v${model.info.version}, threshold set on training data</dd></div>
      </dl>
      <h3>Why this score</h3>
      ${explanationBlock(model, rec)}
      <p class="fine">The score is the model's estimate for customers with this profile in the sample data
        (well calibrated on held-out customers). It is not a forecast for a specific period.</p>`);
    result.closest(".result-panel").classList.remove("is-stale");
    if (window.matchMedia("(max-width: 1099px)").matches) result.closest(".result-panel").scrollIntoView({ behavior: "smooth", block: "start" });
    return undefined;
  };

  form.addEventListener("submit", (e) => { e.preventDefault(); score(); });
  form.addEventListener("change", (e) => {
    if (e.target.name === "PhoneService" || e.target.name === "InternetService") syncDependents();
    markEdited();
  });
  form.addEventListener("input", markEdited);
  function markEdited() {
    const panel = result.closest(".result-panel");
    if (result.querySelector(".result-risk")) panel.classList.add("is-stale");
    if (sampleId) {
      el.querySelector("#sample-note").textContent = `Edited from sample customer ${sampleId}. Score again to see the new result.`;
    }
  }
  el.addEventListener("click", async (e) => {
    const link = e.target.closest("[data-focus]");
    if (link) {
      e.preventDefault();
      form.querySelector(`[name="${link.dataset.focus}"]`)?.focus();
      return;
    }
    const action = e.target.closest("button")?.dataset.action;
    if (action === "clear") {
      form.reset();
      sampleId = null;
      el.querySelector("#sample-note").hidden = true;
      clearErrors();
      syncDependents();
      mount(result, html`<div class="state state-empty">${icons.predict}<p>Fill in all fields and select <strong>Score customer</strong>.</p></div>`);
      result.closest(".result-panel").classList.remove("is-stale");
    } else if (action === "sample") {
      const btn = e.target.closest("button");
      btn.disabled = true;
      try {
        const { table } = await loadSample();
        const row = table.rows[sampleIndex % table.rows.length];
        sampleIndex += 1;
        table.columns.forEach((c, i) => { if (columns.includes(c)) setValue(c, row[i]); });
        syncDependents();
        table.columns.forEach((c, i) => { if (columns.includes(c)) setValue(c, row[i]); });
        sampleId = row[table.columns.indexOf(schema.id_column)].trim();
        const note = el.querySelector("#sample-note");
        note.hidden = false;
        note.textContent = `Sample data: fields filled from held-out test customer ${sampleId}. Edit any field to try a different profile.`;
        clearErrors();
        score();
      } catch (err) {
        mount(result, html`<div class="state state-error" role="alert">${icons.alert}<p>Could not load the sample customers: ${err.message}</p></div>`);
      } finally {
        btn.disabled = false;
      }
    }
  });
  syncDependents();
}

/** Turn a validator message into form wording (the rule is unchanged). */
function friendly(message, field) {
  const label = FIELD_LABELS[field];
  if (/is missing$|is empty$/.test(message)) return `${label} is required.`;
  if (/has invalid value ''/.test(message)) return `Choose a value for ${label.toLowerCase()}.`;
  return message.replace(`'${field}'`, label);
}
