// Browser port of src/data.py::validate_and_clean. Same rules, same order of checks, same
// messages, so the browser accepts and rejects exactly what the Python pipeline does
// (verified by tests/validation.test.js against fixtures produced by src/export_web.py).
//
// Rules: whitespace is stripped; category levels must match the training data exactly (no
// re-mapping); numbers must be finite; SeniorCitizen is 0/1; tenure is a whole number >= 0;
// MonthlyCharges > 0; TotalCharges >= 0 and may be blank only when tenure is 0 (then 0.0);
// service fields must agree with PhoneService / InternetService; customerID is non-empty and
// unique; Churn, if present, is Yes/No (an observed label, never a model input).
// Nothing is filled in with a default: any missing or invalid model input is an error.

import { parseFiniteNumber, pyListRepr, pyStrip } from "./text.js";

export class InputValidationError extends Error {
  /** @param {{row: number|null, message: string}[]} issues */
  constructor(issues) {
    super(`${issues.length} input problem(s)`);
    this.issues = issues;
  }
}

/** Python's wording: "row 3: 'tenure' is missing" (row = 0-based record index). */
export function formatIssue(issue) {
  return issue.row === null ? issue.message : `row ${issue.row}: ${issue.message}`;
}

/**
 * Validate raw text records and return typed, cleaned records.
 * @param {{columns: string[], rows: string[][]}} table
 * @param {object} schema  model.json "input" section
 * @returns {object[]} records with customerID, the 19 inputs (typed) and Churn (0/1) if present
 * @throws {InputValidationError}
 */
export function validateAndClean(table, schema, { requireTarget = false } = {}) {
  const ID = schema.id_column;
  const TARGET = schema.target_column;
  const levels = schema.categorical_levels;
  const required = [ID, ...schema.feature_columns, ...(requireTarget ? [TARGET] : [])];
  const index = new Map(table.columns.map((c, i) => [c, i]));
  const missing = required.filter((c) => !index.has(c));
  if (missing.length) {
    throw new InputValidationError([
      { row: null, message: `missing required column(s): ${missing.join(", ")}` },
    ]);
  }
  const n = table.rows.length;
  if (n === 0) throw new InputValidationError([{ row: null, message: "no customer records supplied" }]);

  const issues = [];
  const add = (row, message) => issues.push({ row, message });
  const col = (name) => table.rows.map((r) => String(r[index.get(name)]));

  // Identifier: non-empty and unique within this batch.
  const ids = col(ID).map(pyStrip);
  ids.forEach((v, i) => { if (v === "") add(i, `'${ID}' is empty`); });
  const counts = new Map();
  for (const v of ids) if (v !== "") counts.set(v, (counts.get(v) || 0) + 1);
  const repeated = [...counts.values()].filter((c) => c > 1).length;
  if (repeated) add(null, `'${ID}' must be unique; ${repeated} value(s) repeat`);

  // Categorical levels.
  const cat = {};
  for (const [name, allowed] of Object.entries(levels)) {
    cat[name] = col(name).map(pyStrip);
    cat[name].forEach((v, i) => {
      if (!allowed.includes(v)) {
        add(i, `'${name}' has invalid value '${v}'; allowed: ${pyListRepr(allowed)}`);
      }
    });
  }

  // Numerics.
  const parse = (name) => {
    const text = col(name).map(pyStrip);
    const values = text.map((t) => (t === "" ? NaN : parseFiniteNumber(t)));
    values.forEach((v, i) => { if (Number.isNaN(v) && text[i] !== "") add(i, `'${name}' must be numeric`); });
    return { text, values };
  };
  const senior = parse("SeniorCitizen");
  senior.values.forEach((v, i) => { if (!Number.isNaN(v) && v !== 0 && v !== 1) add(i, "'SeniorCitizen' must be 0 or 1"); });
  const tenure = parse("tenure");
  tenure.values.forEach((v, i) => {
    if (!Number.isNaN(v) && (v < 0 || v !== Math.floor(v))) add(i, "'tenure' must be a whole number of months >= 0");
  });
  const monthly = parse("MonthlyCharges");
  monthly.values.forEach((v, i) => { if (!Number.isNaN(v) && v <= 0) add(i, "'MonthlyCharges' must be > 0"); });
  const total = parse("TotalCharges");
  total.values.forEach((v, i) => { if (!Number.isNaN(v) && v < 0) add(i, "'TotalCharges' must be >= 0"); });
  for (const [name, parsed] of [["SeniorCitizen", senior], ["tenure", tenure], ["MonthlyCharges", monthly]]) {
    parsed.values.forEach((v, i) => { if (Number.isNaN(v) && parsed.text[i] === "") add(i, `'${name}' is missing`); });
  }

  // Blank TotalCharges: valid only for brand-new customers (tenure 0) -> 0.0.
  const totals = total.values.map((v, i) => {
    const blank = Number.isNaN(v) && total.text[i] === "";
    if (blank && !Number.isNaN(tenure.values[i]) && tenure.values[i] !== 0) {
      add(i, "'TotalCharges' may be blank only when tenure is 0");
    }
    return blank && tenure.values[i] === 0 ? 0 : v;
  });

  // Logical consistency between service fields.
  for (let i = 0; i < n; i += 1) {
    if ((cat.PhoneService[i] === "No") !== (cat.MultipleLines[i] === "No phone service")) {
      add(i, "'MultipleLines' must be 'No phone service' exactly when PhoneService is 'No'");
    }
  }
  for (const name of schema.internet_addons) {
    for (let i = 0; i < n; i += 1) {
      if ((cat.InternetService[i] === "No") !== (cat[name][i] === "No internet service")) {
        add(i, `'${name}' must be 'No internet service' exactly when InternetService is 'No'`);
      }
    }
  }

  // Target (observed label), if supplied.
  const hasTarget = index.has(TARGET);
  const target = hasTarget ? col(TARGET).map(pyStrip) : null;
  if (hasTarget) {
    target.forEach((v, i) => { if (v !== "Yes" && v !== "No") add(i, `'${TARGET}' must be 'Yes' or 'No'`); });
  }

  if (issues.length) throw new InputValidationError(issues);

  return ids.map((id, i) => {
    const rec = { [ID]: id };
    for (const name of schema.feature_columns) {
      if (name in cat) rec[name] = cat[name][i];
    }
    rec.SeniorCitizen = senior.values[i];
    rec.tenure = tenure.values[i];
    rec.MonthlyCharges = monthly.values[i];
    rec.TotalCharges = totals[i];
    if (hasTarget) rec[TARGET] = target[i] === "Yes" ? 1 : 0;
    return rec;
  });
}
