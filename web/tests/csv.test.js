// CSV reading must match pandas.read_csv(dtype=str, keep_default_na=False) on well-formed files.
import assert from "node:assert/strict";
import { test } from "node:test";

import { CsvFormatError, parseCsv, toCsv } from "../src/lib/csv.js";
import { readJson } from "./helpers.js";

for (const c of readJson("tests/fixtures/csv_cases.json")) {
  test(`pandas parity: ${c.name}`, () => {
    const got = parseCsv(c.text);
    assert.deepEqual(got.columns, c.columns);
    assert.deepEqual(got.rows, c.rows);
  });
}

test("malformed files are rejected with a line number, never padded", () => {
  assert.throws(() => parseCsv("a,b\n1,2,3\n"), (e) => e instanceof CsvFormatError && /line 2/.test(e.message));
  assert.throws(() => parseCsv("a,b\n1\n"), /line 2 has 1 value/);
  assert.throws(() => parseCsv("a,a\n1,2\n"), /more than once/);
  assert.throws(() => parseCsv("a,\n1,2\n"), /no name/);
  assert.throws(() => parseCsv('a,b\n"open,2\n'), /never closed/);
  assert.throws(() => parseCsv(""), /empty/);
  assert.throws(() => parseCsv("\n\n"), /empty/);
});

test("line numbers account for skipped blank lines and quoted newlines", () => {
  const got = parseCsv('a,b\n\n"x\ny",1\n2,3\n');
  assert.deepEqual(got.lines, [3, 5]);
});

test("writer quotes only where needed and round-trips", () => {
  const text = toCsv(["id", "note"], [["1", 'say "hi", ok'], ["2", "line\nbreak"], ["3", "plain"]]);
  assert.equal(text, 'id,note\n1,"say ""hi"", ok"\n2,"line\nbreak"\n3,plain\n');
  assert.deepEqual(parseCsv(text).rows, [["1", 'say "hi", ok'], ["2", "line\nbreak"], ["3", "plain"]]);
});
