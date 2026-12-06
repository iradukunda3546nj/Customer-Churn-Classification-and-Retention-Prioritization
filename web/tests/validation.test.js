// The browser validator must accept and reject exactly what src/data.py::validate_and_clean does,
// with the same messages. Cases and Python's verdicts come from python -m src.export_web.
import assert from "node:assert/strict";
import { test } from "node:test";

import { parseCsv, toCsv } from "../src/lib/csv.js";
import { ChurnModel } from "../src/lib/model.js";
import { formatIssue, InputValidationError, validateAndClean } from "../src/lib/validate.js";
import { modelSpec, readJson } from "./helpers.js";

const spec = modelSpec();
const model = new ChurnModel(spec);
const cases = readJson("tests/fixtures/validation_cases.json");

test("fixture covers valid and invalid inputs", () => {
  assert.ok(cases.length > 150);
  assert.ok(cases.some((c) => c.issues === null));
  assert.ok(cases.some((c) => c.issues !== null));
});

for (const c of cases) {
  test(`validation parity: ${JSON.stringify(c.name)}`, () => {
    const table = { columns: c.columns, rows: c.rows };
    if (c.issues === null) {
      const recs = validateAndClean(table, spec.input);
      for (const rec of recs) {
        const exp = c.churn_risk[rec.customerID];
        assert.ok(Math.abs(model.risk(rec) - exp) <= 1e-12, `${rec.customerID} risk`);
      }
    } else {
      let err = null;
      try {
        validateAndClean(table, spec.input);
      } catch (e) {
        err = e;
      }
      assert.ok(err instanceof InputValidationError, "expected a validation error");
      assert.deepEqual(err.issues.map(formatIssue), c.issues);
    }
  });
}

test("records survive a CSV round trip unchanged", () => {
  for (const c of cases) {
    const parsed = parseCsv(toCsv(c.columns, c.rows));
    assert.deepEqual(parsed.columns, c.columns, c.name);
    assert.deepEqual(parsed.rows, c.rows, c.name);
  }
});
