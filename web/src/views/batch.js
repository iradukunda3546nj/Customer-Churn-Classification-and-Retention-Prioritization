// Batch scoring of a CSV file, entirely in the browser: the file is never uploaded anywhere.
// The file must contain customerID and all 19 model inputs (extra columns are ignored); every
// problem is reported by CSV line, without echoing the customer record.

import { loadModel } from "../data.js";
import { CsvFormatError, parseCsv, toCsv } from "../lib/csv.js";
import { downloadText } from "../lib/download.js";
import { int, pct } from "../lib/format.js";
import { InputValidationError, validateAndClean } from "../lib/validate.js";
import { html, mount } from "../ui/html.js";
import { icons } from "../ui/icons.js";
import { errorState, loadingState, pageHeader, statTile } from "../ui/layout.js";
import { renderResults } from "../ui/results.js";

const MAX_BYTES = 20 * 1024 * 1024;
const MAX_SHOWN_ISSUES = 100;

export async function render(el) {
  const model = await loadModel();
  const schema = model.spec.input;

  mount(el, html`
    ${pageHeader("Score a", "customer file", "Upload a CSV of customer records to rank them by churn risk and download the results.")}
    <div class="grid-upload">
      <section class="card" aria-labelledby="up-h">
        <h2 id="up-h" class="card-title">Upload customers</h2>
        <label class="dropzone" id="dropzone">
          <input type="file" id="file" accept=".csv,text/csv" class="sr-only">
          ${icons.upload}
          <span><strong>Choose a CSV file</strong> or drop it here</span>
          <span class="fine">Up to 20 MB. Processed in your browser; the file is not uploaded or stored.</span>
        </label>
        <div class="button-row">
          <a class="btn" href="/data/customer_template.csv" download="customer_template.csv">${icons.download}<span>Blank template</span></a>
          <a class="btn" href="/data/sample_customers.csv" download="sample_customers.csv">${icons.download}<span>Sample file (labelled sample data)</span></a>
        </div>
      </section>
      <section class="card" aria-labelledby="req-h">
        <h2 id="req-h" class="card-title">File requirements</h2>
        <ul class="req-list">
          <li>Header row with <code>${schema.id_column}</code> and all 19 inputs, spelled as in the template. Extra columns are ignored.</li>
          <li>Values exactly as in the training data, e.g. <code>Month-to-month</code>, <code>Fiber optic</code>, <code>No internet service</code>.</li>
          <li><code>TotalCharges</code> may be blank only when <code>tenure</code> is 0. Nothing else may be blank; no value is filled in for you.</li>
          <li>An optional <code>${schema.target_column}</code> column (Yes/No) is kept as the <em>observed</em> label, shown separately from the predicted risk. It is never used to score.</li>
          <li>Customer IDs must be unique within the file.</li>
        </ul>
      </section>
    </div>
    <div id="batch-output" aria-live="polite"></div>`);

  const out = el.querySelector("#batch-output");
  const input = el.querySelector("#file");
  const zone = el.querySelector("#dropzone");

  const handle = async (file) => {
    if (!file) return;
    if (file.size > MAX_BYTES) {
      mount(out, errorState("File too large", `This file is ${(file.size / 1048576).toFixed(1)} MB; the limit is 20 MB.`, false));
      return;
    }
    mount(out, loadingState(`Reading ${file.name}…`));
    await new Promise((r) => { setTimeout(r, 0); }); // let the loading state paint
    let table;
    try {
      table = parseCsv(await file.text());
    } catch (err) {
      if (!(err instanceof CsvFormatError)) throw err;
      mount(out, errorState("This file could not be read as a table", `${err.message}.`, false));
      return;
    }
    let records;
    try {
      records = validateAndClean(table, schema);
    } catch (err) {
      if (!(err instanceof InputValidationError)) throw err;
      showIssues(out, err.issues, table, file.name);
      return;
    }
    const scored = model.score(records);
    const flagged = scored.filter((r) => r.flagged).length;
    const label = file.name.replace(/\.csv$/i, "").replace(/[^\w-]+/g, "_").slice(0, 40) || "upload";
    mount(out, html`<section aria-labelledby="res-h">
      <h2 id="res-h" class="section-title">Results for ${file.name}</h2>
      <div class="tiles tiles-3">
        ${statTile(icons.users, "Customers scored", int(scored.length), "All rows passed validation")}
        ${statTile(icons.flag, "Flagged", int(flagged), `${pct(flagged / scored.length)} at or above ${pct(model.threshold)}`, "accent")}
        ${statTile(icons.gauge, "Average churn risk", pct(scored.reduce((s, r) => s + r.churn_risk, 0) / scored.length), "Mean model score in this file")}
      </div>
      <div class="card" id="batch-table"></div>
    </section>`);
    renderResults(out.querySelector("#batch-table"), { model, scored, fileLabel: label, isSample: false });
    out.querySelector("#res-h").focus?.();
  };

  input.addEventListener("change", () => { handle(input.files[0]); input.value = ""; });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("is-over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("is-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("is-over");
    handle(e.dataTransfer.files[0]);
  });
}

function showIssues(out, issues, table, fileName) {
  const where = (issue) => (issue.row === null ? "File" : `Line ${table.lines[issue.row]}`);
  const shown = issues.slice(0, MAX_SHOWN_ISSUES);
  const rowsAffected = new Set(issues.filter((i) => i.row !== null).map((i) => i.row)).size;
  mount(out, html`<section class="card issues" role="alert" aria-labelledby="iss-h">
    <h2 id="iss-h" class="card-title">${icons.alert} ${int(issues.length)} problem${issues.length === 1 ? "" : "s"} found; nothing was scored</h2>
    <p>${rowsAffected ? `${int(rowsAffected)} of ${int(table.rows.length)} rows are affected. ` : ""}Fix the file and upload it again. Rows are not skipped or repaired automatically, so the results always cover the whole file.</p>
    <ol class="issue-list">${shown.map((i) => html`<li><strong>${where(i)}</strong>: ${i.message}</li>`)}</ol>
    ${issues.length > shown.length ? html`<p class="fine">Showing the first ${MAX_SHOWN_ISSUES}.</p>` : ""}
    <button class="btn" id="dl-issues">${icons.download}<span>Download all problems (CSV)</span></button>
  </section>`);
  out.querySelector("#dl-issues").addEventListener("click", () => {
    const rows = issues.map((i) => [i.row === null ? "" : table.lines[i.row], i.message]);
    downloadText(`problems_${fileName.replace(/[^\w.-]+/g, "_")}`, toCsv(["line", "problem"], rows));
  });
}
