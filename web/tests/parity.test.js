// Browser/Python prediction parity on every record of the source data.
// Expected values come from the saved scikit-learn pipeline (python -m src.export_web).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { parseCsv } from "../src/lib/csv.js";
import { ChurnModel, selectForOutreach } from "../src/lib/model.js";
import { validateAndClean } from "../src/lib/validate.js";
import { modelSpec, readJson, REPO_DIR, sha256 } from "./helpers.js";

const expected = readJson("tests/fixtures/expected_scores.json");
const spec = modelSpec();
const model = new ChurnModel(spec);
const bytes = readFileSync(resolve(REPO_DIR, expected.source_csv));
const records = validateAndClean(parseCsv(bytes.toString("utf8")), spec.input, { requireTarget: true });
const scored = model.score(records);
const byId = new Map(scored.map((r) => [r.customerID, r]));
const ATOL = expected.atol;

test("fixtures belong to this model and data file", () => {
  assert.equal(sha256(bytes), expected.source_sha256);
  assert.equal(sha256(bytes), spec.model.data_sha256);
  assert.equal(expected.model_version, spec.model.version);
  assert.equal(expected.threshold, spec.model.threshold);
});

test("every source record is scored", () => {
  assert.equal(scored.length, 7043);
  assert.equal(Object.keys(expected.scores).length, 7043);
});

test("preprocessing reproduces the scikit-learn transform", () => {
  const recById = new Map(records.map((r) => [r.customerID, r]));
  expected.transformed_first_rows.ids.forEach((id, i) => {
    const x = model.transform(recById.get(id));
    const ref = expected.transformed_first_rows.X[i];
    assert.equal(x.length, ref.length);
    x.forEach((v, j) => assert.ok(Math.abs(v - ref[j]) <= ATOL, `${id} input ${spec.feature_names[j]}: ${v} vs ${ref[j]}`));
  });
});

test("churn risk, flags, ranks and priority indicator match Python on all 7,043 records", () => {
  let maxDiff = 0;
  const [iRisk, iFlag, iRiskRank, iPrioRank, iPrio] = [0, 1, 2, 3, 4];
  for (const [id, exp] of Object.entries(expected.scores)) {
    const got = byId.get(id);
    assert.ok(got, `missing ${id}`);
    maxDiff = Math.max(maxDiff, Math.abs(got.churn_risk - exp[iRisk]));
    assert.ok(Math.abs(got.priority_indicator - exp[iPrio]) <= ATOL * 200, `${id} priority`);
    assert.equal(got.flagged, exp[iFlag], `${id} flagged`);
    assert.equal(got.risk_rank, exp[iRiskRank], `${id} risk rank`);
    assert.equal(got.priority_rank, exp[iPrioRank], `${id} priority rank`);
  }
  assert.ok(maxDiff <= ATOL, `max |risk difference| ${maxDiff}`);
});

test("observed churn is carried separately from the score", () => {
  for (const r of scored) assert.ok(r.observed_churn === 0 || r.observed_churn === 1);
  assert.equal(scored.reduce((s, r) => s + r.observed_churn, 0), 1869);
});

test("grouped explanations match Python and add up to the score", () => {
  const recById = new Map(records.map((r) => [r.customerID, r]));
  const logit = (p) => Math.log(p / (1 - p));
  for (const [id, groupValues] of Object.entries(expected.explanations)) {
    const ex = model.explain(recById.get(id));
    const got = Object.fromEntries(ex.contributions.map((c) => [c.group, c.log_odds]));
    expected.explanation_groups.forEach((g, k) => {
      assert.ok(Math.abs(got[g] - groupValues[k]) <= 1e-9, `${id} ${g}`);
    });
    const total = ex.contributions.reduce((s, c) => s + c.log_odds, 0);
    assert.ok(Math.abs(total - (logit(ex.churn_risk) - logit(ex.average_profile_risk))) <= 1e-9);
    assert.ok(Math.abs(ex.average_profile_risk - expected.average_profile_risk) <= ATOL);
  }
  assert.equal(Object.keys(expected.explanations).length, 1409);
});

test("capacity selection follows the ranks", () => {
  const top = selectForOutreach(scored, 25, "priority");
  assert.deepEqual(top.map((r) => r.priority_rank), Array.from({ length: 25 }, (_, i) => i + 1));
  assert.equal(selectForOutreach(scored, 100000).length, scored.length);
  for (const bad of [0, -3, 2.5]) assert.throws(() => selectForOutreach(scored, bad));
  assert.throws(() => selectForOutreach(scored, 5, "revenue"));
});

test("unknown category levels are refused by the model, not guessed", () => {
  const rec = { ...records[0], Contract: "Monthly" };
  assert.throws(() => model.risk(rec), /level the model has not seen/);
  assert.throws(() => model.risk({ ...records[0], TotalCharges: Number.NaN }), /finite number/);
  assert.throws(() => model.risk({ ...records[0], tenure: Number.NaN }), /outside the tenure groups/);
  const { InternetService, ...withoutField } = records[0];
  assert.ok(InternetService);
  assert.throws(() => model.risk(withoutField), /level the model has not seen/);
});
