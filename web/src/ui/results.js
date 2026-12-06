// Ranked results table shared by the sample-customer page and batch scoring: search, filters,
// sort by risk or by the priority indicator, pagination, per-customer explanations and CSV
// downloads. Ranks always refer to the whole scored file, not to the filtered view.

import { toCsv } from "../lib/csv.js";
import { downloadText } from "../lib/download.js";
import { int, money, pct } from "../lib/format.js";
import { resultsCsvColumns, resultsCsvRows, selectForOutreach } from "../lib/model.js";
import { explanationBlock, statusBadge } from "./explanation.js";
import { html, mount } from "./html.js";
import { icons } from "./icons.js";

const PAGE_SIZE = 15;

/**
 * @param {HTMLElement} el
 * @param {{model, scored: object[], fileLabel: string, isSample: boolean}} opts
 */
export function renderResults(el, { model, scored, fileLabel, isSample }) {
  const levels = model.spec.input.categorical_levels;
  const hasObserved = scored.some((r) => "observed_churn" in r);
  const defaultCapacity = Math.ceil(0.2 * scored.length);
  const state = { query: "", status: "all", contract: "all", internet: "all", sort: "risk", page: 0, open: null };
  const uid = `r${Math.random().toString(36).slice(2, 8)}`;

  mount(el, html`<div class="results">
    <div class="toolbar" role="search" aria-label="Filter customers">
      <label class="field search-field"><span class="sr-only">Search by customer ID</span>
        ${icons.search}<input type="search" id="${uid}-q" placeholder="Search by customer ID" autocomplete="off"></label>
      <label class="field"><span>Status</span><select id="${uid}-status">
        <option value="all">All</option><option value="flagged">Flagged</option><option value="clear">Not flagged</option></select></label>
      <label class="field"><span>Contract</span><select id="${uid}-contract">
        <option value="all">All</option>${levels.Contract.map((l) => html`<option>${l}</option>`)}</select></label>
      <label class="field"><span>Internet</span><select id="${uid}-internet">
        <option value="all">All</option>${levels.InternetService.map((l) => html`<option>${l}</option>`)}</select></label>
      <label class="field"><span>Rank by</span><select id="${uid}-sort">
        <option value="risk">Churn risk</option><option value="priority">Priority indicator</option></select></label>
    </div>
    <p class="fine" id="${uid}-sort-note"></p>
    <div id="${uid}-summary" class="table-summary" aria-live="polite"></div>
    <div class="table-scroll" tabindex="0" aria-label="Scored customers table"><table class="results-table" id="${uid}-table"></table></div>
    <nav class="pager" id="${uid}-pager" aria-label="Table pages"></nav>
    <section class="export" aria-labelledby="${uid}-export-h">
      <h2 id="${uid}-export-h" class="export-title">Download ranked results</h2>
      <p class="fine">Files are created in your browser. Columns: customerID, churn_risk, flagged, MonthlyCharges,
      priority_indicator, risk_rank, priority_rank${hasObserved ? ", observed_churn (historical label from your file)" : ""}, model_version.</p>
      <div class="export-row">
        <label class="field capacity"><span>Outreach capacity (customers)</span>
          <input type="number" id="${uid}-cap" min="1" max="${scored.length}" step="1" value="${defaultCapacity}" inputmode="numeric"></label>
        <button class="btn btn-primary" id="${uid}-dl-top">${icons.download}<span>Top <span id="${uid}-cap-n">${int(defaultCapacity)}</span> by <span id="${uid}-cap-by">risk</span></span></button>
        <button class="btn" id="${uid}-dl-view">${icons.download}<span>Current view</span></button>
        <button class="btn" id="${uid}-dl-all">${icons.download}<span>All ${int(scored.length)}</span></button>
      </div>
      <p class="fine" id="${uid}-cap-msg" role="status"></p>
      <p class="fine">Capacity starts at 20% of the file (${int(defaultCapacity)}), the share used in the project's
      "recall in the top 20%" metric; set it to the number of customers your team can contact.</p>
    </section>
  </div>`);

  const $ = (id) => el.querySelector(`#${uid}-${id}`);
  const rankKey = () => (state.sort === "risk" ? "risk_rank" : "priority_rank");

  const filtered = () => {
    const q = state.query.trim().toLowerCase();
    return scored
      .filter((r) => (q ? r.customerID.toLowerCase().includes(q) : true))
      .filter((r) => (state.status === "all" ? true : (state.status === "flagged") === r.flagged))
      .filter((r) => (state.contract === "all" ? true : r.record.Contract === state.contract))
      .filter((r) => (state.internet === "all" ? true : r.record.InternetService === state.internet))
      .sort((a, b) => a[rankKey()] - b[rankKey()]);
  };

  const draw = () => {
    const rows = filtered();
    const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
    state.page = Math.min(state.page, pages - 1);
    const pageRows = rows.slice(state.page * PAGE_SIZE, (state.page + 1) * PAGE_SIZE);
    const flagged = rows.filter((r) => r.flagged).length;
    $("sort-note").textContent = state.sort === "risk"
      ? "Ranked by churn risk (highest first; ties by customer ID)."
      : "Ranked by the priority indicator = churn risk × monthly charges. It is a ranking aid for limited outreach capacity, not expected revenue or proven savings.";
    $("cap-by").textContent = state.sort === "risk" ? "risk" : "priority";
    $("summary").textContent = rows.length
      ? `Showing ${int(state.page * PAGE_SIZE + 1)}–${int(state.page * PAGE_SIZE + pageRows.length)} of ${int(rows.length)} customers${rows.length !== scored.length ? ` (filtered from ${int(scored.length)})` : ""} · ${int(flagged)} flagged in this view`
      : "";
    const cols = 8 + (hasObserved ? 1 : 0);
    mount($("table"), html`
      <thead><tr>
        <th scope="col" class="num">${state.sort === "risk" ? "Risk rank" : "Priority rank"}</th>
        <th scope="col">Customer ID</th><th scope="col">Churn risk</th><th scope="col">Status</th>
        <th scope="col"><span class="sr-only">Explanation</span></th>
        <th scope="col">Contract</th><th scope="col" class="num">Tenure (months)</th>
        <th scope="col" class="num">Monthly charges</th><th scope="col" class="num">Priority indicator</th>
        ${hasObserved ? html`<th scope="col">Observed churn <span class="th-note">(historical label)</span></th>` : ""}
      </tr></thead>
      <tbody>${rows.length === 0
        ? html`<tr><td colspan="${cols + 1}" class="empty-cell"><p><strong>No customers match these filters.</strong></p>
            <button class="btn btn-small" data-action="reset">Clear filters</button></td></tr>`
        : pageRows.map((r) => html`<tr class="${state.open === r.customerID ? "is-open" : ""}">
          <td class="num rank">${int(r[rankKey()])}</td>
          <td class="mono">${r.customerID}</td>
          <td><span class="risk-cell"><span class="mini-track" aria-hidden="true"><span class="mini-bar ${r.flagged ? "is-flagged" : ""}" data-w="${r.churn_risk}"></span></span><span class="num">${pct(r.churn_risk)}</span></span></td>
          <td>${statusBadge(r.flagged)}</td>
          <td><button class="btn btn-small btn-ghost" data-action="explain" data-id="${r.customerID}" aria-expanded="${String(state.open === r.customerID)}">Why?</button></td>
          <td>${r.record.Contract}</td>
          <td class="num">${int(r.record.tenure)}</td>
          <td class="num">${money(r.MonthlyCharges)}</td>
          <td class="num">${money(r.priority_indicator)}</td>
          ${hasObserved ? html`<td>${r.observed_churn === 1 ? "Churned" : "Stayed"}</td>` : ""}
        </tr>${state.open === r.customerID ? html`<tr class="detail-row"><td colspan="${cols + 1}">
          <h3 class="detail-title">Why ${r.customerID} scores ${pct(r.churn_risk)}</h3>${explanationBlock(model, r.record)}</td></tr>` : ""}`)}
      </tbody>`);
    mount($("pager"), pages <= 1 ? html`` : html`
      <button class="btn btn-small" data-page="${state.page - 1}" ${state.page === 0 ? "disabled" : ""} aria-label="Previous page">‹</button>
      <span>Page ${state.page + 1} of ${pages}</span>
      <button class="btn btn-small" data-page="${state.page + 1}" ${state.page >= pages - 1 ? "disabled" : ""} aria-label="Next page">›</button>`);
  };

  const fileName = (what) => `churn_scores_v${model.info.version}_${fileLabel}_${what}.csv`;
  const save = (rows, what) => downloadText(fileName(what), toCsv(resultsCsvColumns(scored), resultsCsvRows(rows, model.info.version)));

  const bind = (id, event, fn) => $(id).addEventListener(event, fn);
  bind("q", "input", (e) => { state.query = e.target.value; state.page = 0; draw(); });
  bind("status", "change", (e) => { state.status = e.target.value; state.page = 0; draw(); });
  bind("contract", "change", (e) => { state.contract = e.target.value; state.page = 0; draw(); });
  bind("internet", "change", (e) => { state.internet = e.target.value; state.page = 0; draw(); });
  bind("sort", "change", (e) => { state.sort = e.target.value; state.page = 0; draw(); });
  bind("cap", "input", (e) => { $("cap-n").textContent = e.target.value || "?"; });
  bind("dl-top", "click", () => {
    const cap = Number($("cap").value);
    if (!Number.isInteger(cap) || cap < 1) {
      $("cap-msg").textContent = "Enter a whole number of customers (1 or more).";
      $("cap").focus();
      return;
    }
    $("cap-msg").textContent = cap > scored.length ? `The file has ${int(scored.length)} customers; all are included.` : "";
    save(selectForOutreach(scored, Math.min(cap, scored.length), state.sort), `top${cap}_by_${state.sort}`);
  });
  bind("dl-view", "click", () => save(filtered(), `view_by_${state.sort}`));
  bind("dl-all", "click", () => save(scored, "all"));
  el.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn || !el.contains(btn)) return;
    if (btn.dataset.action === "explain") {
      state.open = state.open === btn.dataset.id ? null : btn.dataset.id;
      draw();
      el.querySelector(`button[data-id="${CSS.escape(btn.dataset.id)}"]`)?.focus();
    } else if (btn.dataset.action === "reset") {
      Object.assign(state, { query: "", status: "all", contract: "all", internet: "all", page: 0 });
      ["q", "status", "contract", "internet"].forEach((k) => { $(k).value = k === "q" ? "" : "all"; });
      draw();
    } else if (btn.dataset.page !== undefined) {
      state.page = Number(btn.dataset.page);
      draw();
      $("summary").scrollIntoView({ block: "nearest" });
    }
  });
  if (isSample) el.dataset.sample = "true";
  draw();
}
