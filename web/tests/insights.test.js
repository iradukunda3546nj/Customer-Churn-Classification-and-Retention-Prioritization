// Plain-language insights: per-field contributions must add up to the model's score, and every
// "what would lower the score" figure must equal the Python pipeline's risk for the changed record.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { parseCsv } from "../src/lib/csv.js";
import { fieldContributions, scoreLevers } from "../src/lib/insights.js";
import { ChurnModel } from "../src/lib/model.js";
import { validateAndClean } from "../src/lib/validate.js";
import { modelSpec, readJson, REPO_DIR } from "./helpers.js";

const expected = readJson("tests/fixtures/expected_scores.json");
const spec = modelSpec();
const model = new ChurnModel(spec);
const records = validateAndClean(parseCsv(readFileSync(resolve(REPO_DIR, expected.source_csv), "utf8")), spec.input, { requireTarget: true });
const byId = new Map(records.map((r) => [r.customerID, r]));
const testRecords = expected.what_if_ids.map((id) => byId.get(id));
const ATOL = expected.atol;

test("field contributions add up to logit(risk) - logit(average profile) for every record", () => {
  for (const rec of records) {
    const sum = fieldContributions(model, rec).reduce((s, f) => s + f.logOdds, 0);
    const risk = model.risk(rec);
    const diff = Math.log(risk / (1 - risk)) - model.averageLogit;
    assert.ok(Math.abs(sum - diff) < 1e-9, `${rec.customerID}: ${sum} vs ${diff}`);
  }
});

test("field contributions name only entered fields, with readable text", () => {
  const allowed = new Set(spec.input.feature_columns);
  for (const rec of testRecords) {
    for (const f of fieldContributions(model, rec)) {
      assert.ok(allowed.has(f.field), f.field);
      assert.ok(f.text && !f.text.includes("undefined"), f.text);
    }
  }
});

test("re-scored records match the Python pipeline for every contract and payment option", () => {
  for (const [field, levels] of Object.entries(expected.what_if)) {
    for (const [level, risks] of Object.entries(levels)) {
      testRecords.forEach((rec, i) => {
        const got = model.risk({ ...rec, [field]: level });
        assert.ok(Math.abs(got - risks[i]) <= ATOL, `${rec.customerID} ${field}=${level}: ${got} vs ${risks[i]}`);
      });
    }
  }
});

test("levers show only real score reductions, taken from the Python what-if scores", () => {
  let shown = 0;
  testRecords.forEach((rec, i) => {
    const now = expected.scores[rec.customerID][0];
    for (const lever of scoreLevers(model, rec)) {
      shown += 1;
      assert.ok(now - lever.risk >= 0.01, `${rec.customerID}: ${lever.text}`);
      const field = lever.text.includes("contract") ? "Contract" : "PaymentMethod";
      const candidates = Object.entries(expected.what_if[field])
        .filter(([level]) => level !== rec[field])
        .map(([, risks]) => risks[i]);
      assert.ok(candidates.some((r) => Math.abs(r - lever.risk) <= ATOL), `${rec.customerID}: ${lever.text}`);
    }
  });
  assert.ok(shown > 0);
});
