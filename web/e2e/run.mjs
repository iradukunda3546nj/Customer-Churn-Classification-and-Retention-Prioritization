// End-to-end tests of the built site (dist/) in a real browser, on desktop and mobile viewports,
// under the production security headers. Uses the locally installed Microsoft Edge (or Chrome
// with E2E_CHANNEL=chrome) through playwright-core; no browser is downloaded.
//
//   npm run build && npm run test:e2e
//   E2E_SCREENSHOTS=<dir> npm run test:e2e   # also save full-page screenshots
//   E2E_URL=https://churn.zolilabs.com npm run test:e2e   # test the deployed site
//
// Every number checked against the page is recomputed from the exported files or the Python
// fixtures, never typed in here.
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "playwright-core";

import { parseCsv, toCsv } from "../src/lib/csv.js";
import { serve } from "./serve.mjs";

const WEB = resolve(fileURLToPath(import.meta.url), "../..");
const SHOTS = process.env.E2E_SCREENSHOTS || null;
const readJson = async (p) => JSON.parse(await readFile(join(WEB, p), "utf8"));
const dash = await readJson("public/data/dashboard.json");
const spec = await readJson("public/data/model.json");
const expected = await readJson("tests/fixtures/expected_scores.json");
const sampleText = await readFile(join(WEB, "public/data/sample_customers.csv"), "utf8");
const sample = parseCsv(sampleText);
const rawText = await readFile(join(WEB, "..", expected.source_csv), "utf8");
const raw = parseCsv(rawText);
const pct1 = (v) => `${(v * 100).toFixed(1)}%`;
const int = (v) => new Intl.NumberFormat("en-US").format(v);
const risk = (id) => expected.scores[id][0];

const results = [];
async function check(name, fn) {
  try {
    await fn();
    results.push([true, name]);
    console.log(`  ok   ${name}`);
  } catch (err) {
    results.push([false, name, err]);
    console.log(`  FAIL ${name}\n       ${String(err.message || err.stack).split("\n").slice(0, 6).join("\n       ")}`);
  }
}

// E2E_URL=https://... tests a deployed site instead of the local dist/ build.
const { server, url } = process.env.E2E_URL
  ? { server: null, url: process.env.E2E_URL.replace(/\/$/, "") }
  : await serve(join(WEB, "dist"));
const browser = await chromium.launch({ channel: process.env.E2E_CHANNEL || "msedge", headless: true });
const axeSource = await readFile(join(WEB, "node_modules/axe-core/axe.min.js"), "utf8");
if (SHOTS) await mkdir(SHOTS, { recursive: true });

async function newPage(viewport, mobile) {
  const context = await browser.newContext({
    viewport, isMobile: mobile, hasTouch: mobile, deviceScaleFactor: mobile ? 2 : 1, acceptDownloads: true,
  });
  const page = await context.newPage();
  page.problems = [];
  page.on("console", (m) => { if (m.type() === "error") page.problems.push(`console: ${m.text()}`); });
  page.on("pageerror", (e) => page.problems.push(`pageerror: ${e.message}`));
  page.on("requestfailed", (r) => {
    const reason = r.failure()?.errorText || "";
    // Browsers abort the favicon fetch when a test navigates away quickly; that is not a site fault.
    if (r.url().endsWith("/favicon.svg") && reason.includes("ERR_ABORTED")) return;
    page.problems.push(`requestfailed: ${r.url()} (${reason})`);
  });
  return { context, page };
}

async function go(page, hash) {
  await page.goto("about:blank"); // a fresh load even when the hash is unchanged
  await page.goto(`${url}/#${hash}`);
  await page.locator("#view h1").first().waitFor();
}

async function noHorizontalOverflow(page) {
  const { sw, iw } = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, iw: window.innerWidth }));
  assert.ok(sw <= iw, `page scrolls horizontally: ${sw} > ${iw}`);
}

async function axe(page, label) {
  await page.evaluate(axeSource);
  const res = await page.evaluate(() => window.axe.run(document, { runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"] }));
  const serious = res.violations.filter((v) => ["serious", "critical"].includes(v.impact));
  assert.deepEqual(serious.map((v) => `${v.id}: ${v.nodes.length} node(s) e.g. ${v.nodes[0].target.join(" ")}`), [], `${label} accessibility`);
  return res.violations.filter((v) => !["serious", "critical"].includes(v.impact)).map((v) => `${v.id} (${v.impact})`);
}

async function shot(page, name) {
  if (SHOTS) await page.screenshot({ path: join(SHOTS, `${name}.png`), fullPage: true });
}

async function fillForm(page, row, columns) {
  for (const [i, col] of columns.entries()) {
    if (col === "Churn") continue;
    const value = row[i];
    const radio = page.locator(`input[type=radio][name="${col}"][value="${value}"]`);
    if (await radio.count()) {
      if (!(await radio.isDisabled())) await radio.check({ force: true });
    } else if (await page.locator(`select[name="${col}"]`).count()) {
      await page.locator(`select[name="${col}"]`).selectOption(value);
    } else {
      await page.locator(`[name="${col}"]`).fill(value);
    }
  }
}

const minorA11y = new Set();

for (const [label, viewport, mobile] of [["desktop", { width: 1440, height: 900 }, false], ["mobile", { width: 390, height: 844 }, true]]) {
  console.log(`\n${label} ${viewport.width}x${viewport.height}`);
  const { context, page } = await newPage(viewport, mobile);

  await check(`${label}: dashboard shows the exported figures`, async () => {
    await go(page, "/");
    const text = await page.locator("#view").innerText();
    const cm = dash.test.selected.confusion_matrix;
    const accuracy = (cm.tp + cm.tn) / dash.test.selected.n;
    for (const v of [int(dash.observed.n), int(dash.observed.churners), pct1(dash.observed.rate), pct1(accuracy)]) {
      assert.ok(text.includes(v), `missing ${v}`);
    }
    for (const r of dash.observed.by.Contract) assert.ok(text.includes(pct1(r.rate)), `contract rate ${r.level}`);
    assert.equal(await page.locator(".bars").count(), 4);
    await noHorizontalOverflow(page);
    await shot(page, `${label}-dashboard`);
    (await axe(page, "dashboard")).forEach((v) => minorA11y.add(v));
  });

  await check(`${label}: chart marks expose values on keyboard focus`, async () => {
    const bar = page.locator(".bar").first();
    await bar.focus();
    const tip = page.locator(".tooltip");
    await tip.waitFor({ state: "visible" });
    assert.match(await tip.innerText(), /customers churned/);
    await page.keyboard.press("Escape");
  });

  if (mobile) {
    await check("mobile: navigation drawer opens, navigates and closes", async () => {
      await page.locator("#nav-toggle").click();
      await page.locator("#sidebar a[data-path='/model']").waitFor({ state: "visible" });
      assert.equal(await page.locator("#nav-toggle").getAttribute("aria-expanded"), "true");
      await shot(page, "mobile-nav-open");
      await page.locator("#sidebar a[data-path='/model']").click();
      await page.locator("#view h1", { hasText: "limitations" }).waitFor();
      assert.equal(await page.locator("#nav-toggle").getAttribute("aria-expanded"), "false");
    });
  }

  await check(`${label}: empty form is rejected field by field, nothing is defaulted`, async () => {
    await go(page, "/predict");
    assert.equal(await page.locator("input[type=radio]:checked").count(), 0);
    await page.locator("button[type=submit]").click();
    await page.locator("#result .state-error").waitFor();
    const n = await page.locator(".field-error:not([hidden])").count();
    assert.equal(n, 1 + spec.input.feature_columns.length - 1, `fields flagged: ${n}`); // TotalCharges blank is allowed only with tenure 0; tenure is blank
    assert.equal(await page.locator(".result-risk").count(), 0);
    await shot(page, `${label}-predict-errors`);
  });

  await check(`${label}: a typed-in customer gets the Python score`, async () => {
    await go(page, "/predict");
    const row = sample.rows[5];
    const id = row[0];
    await fillForm(page, row, sample.columns);
    await page.locator("button[type=submit]").click();
    await page.locator(".result-risk").waitFor();
    assert.equal(await page.locator(".result-risk").innerText(), pct1(risk(id)));
    assert.equal(await page.locator("#result .div-row").count(), Object.keys(spec.explanation_groups).length);
    const status = await page.locator("#result .status-line").innerText();
    assert.equal(status.includes("high risk"), expected.scores[id][1], status);
    await page.locator("#result .summary-grid").waitFor();
    await noHorizontalOverflow(page);
    await shot(page, `${label}-predict-result`);
    (await axe(page, "predict")).forEach((v) => minorA11y.add(v));
  });

  await check(`${label}: dependent service fields lock to the only valid value`, async () => {
    await go(page, "/predict");
    await page.locator('input[name="InternetService"][value="No"]').check({ force: true });
    for (const f of spec.input.internet_addons) {
      assert.ok(await page.locator(`input[name="${f}"][value="No internet service"]`).isChecked(), f);
      assert.ok(await page.locator(`input[name="${f}"][value="Yes"]`).isDisabled(), f);
    }
    await page.locator('input[name="InternetService"][value="DSL"]').check({ force: true });
    assert.ok(!(await page.locator('input[name="OnlineSecurity"][value="No internet service"]').isChecked()));
  });

  await check(`${label}: sample fill is labelled and scores like Python`, async () => {
    await go(page, "/predict");
    await page.locator("button[data-action=sample]").click();
    await page.locator(".result-risk").waitFor();
    const note = await page.locator("#sample-note").innerText();
    const id = sample.rows[0][0];
    assert.ok(note.includes("Sample data") && note.includes(id), note);
    assert.equal(await page.locator(".result-risk").innerText(), pct1(risk(id)));
    await page.locator("[name=tenure]").fill("3");
    await page.locator(".result-panel.is-stale").waitFor();
  });

  await check(`${label}: at-risk sample page ranks, filters, explains`, async () => {
    await go(page, "/customers");
    await page.locator(".results-table tbody tr").first().waitFor();
    const text = await page.locator("#view").innerText();
    assert.match(text, /Sample data/i);
    const testIds = sample.rows.map((r) => r[0]);
    const flaggedCount = testIds.filter((id) => expected.scores[id][1]).length;
    assert.ok(text.includes(int(flaggedCount)), `flagged count ${flaggedCount}`);
    const top = [...testIds].sort((a, b) => risk(b) - risk(a) || (a < b ? -1 : 1))[0];
    assert.equal(await page.locator(".results-table tbody tr td.mono").first().innerText(), top);
    assert.ok(!/Observed churn/.test(await page.locator(".results-table thead").innerText()), "sample page shows no labels");
    const status = page.locator("select[id$='-status']");
    await status.selectOption("flagged");
    assert.match(await page.locator(".table-summary").innerText(), new RegExp(`of ${int(flaggedCount)} customers`));
    await status.selectOption("all");
    await page.locator("input[type=search]").fill(testIds[10]);
    assert.equal(await page.locator(".results-table tbody tr").count(), 1);
    await page.locator("button[data-action=explain]").click();
    await page.locator(".detail-row .summary-grid").first().waitFor();
    await shot(page, `${label}-customers-why`);
    await page.locator("input[type=search]").fill("no-such-id");
    await page.locator(".empty-cell").waitFor();
    await page.locator("button[data-action=reset]").click();
    await page.locator(".pager button[aria-label='Next page']").click();
    assert.match(await page.locator(".pager").innerText(), /Page 2 of/);
    await noHorizontalOverflow(page);
    await shot(page, `${label}-customers`);
    (await axe(page, "customers")).forEach((v) => minorA11y.add(v));
  });

  await check(`${label}: model page shows criteria (incl. not met), calibration and weights`, async () => {
    await go(page, "/model");
    const text = await page.locator("#view").innerText();
    assert.match(text, /Not met/);
    assert.equal((text.match(/\bMet\b/g) || []).length, Object.values(dash.test.acceptance_criteria).filter((c) => c.met).length);
    await page.locator("#cal-chart circle").first().waitFor();
    assert.equal(await page.locator("#cal-chart circle").count(), dash.test.calibration.table.n.length);
    assert.equal(await page.locator(".diverging .div-row").count(), dash.weights.length);
    await noHorizontalOverflow(page);
    await shot(page, `${label}-model`);
    (await axe(page, "model")).forEach((v) => minorA11y.add(v));
  });

  await check(`${label}: batch upload scores in the browser and downloads match Python`, async () => {
    await go(page, "/batch");
    await shot(page, `${label}-batch-empty`);
    const rows = raw.rows.slice(0, 300);
    const file = join(tmpdir(), `e2e_batch_${label}.csv`);
    await writeFile(file, toCsv(raw.columns, rows));
    await page.locator("#file").setInputFiles(file);
    await page.locator(".results-table tbody tr").first().waitFor();
    assert.match(await page.locator(".results-table thead").innerText(), /Observed churn/);
    const [download] = await Promise.all([page.waitForEvent("download"), page.locator("button[id$='-dl-all']").click()]);
    const got = parseCsv(await readFile(await download.path(), "utf8"));
    assert.deepEqual(got.columns, ["customerID", "churn_risk", "flagged", "MonthlyCharges", "priority_indicator", "risk_rank", "priority_rank", "observed_churn", "model_version"]);
    assert.equal(got.rows.length, 300);
    const ids = rows.map((r) => r[0]);
    const order = [...ids].sort((a, b) => risk(b) - risk(a) || (a < b ? -1 : 1));
    got.rows.forEach((r, k) => {
      assert.equal(r[0], order[k]);
      assert.ok(Math.abs(Number(r[1]) - risk(r[0])) <= expected.atol, `${r[0]} risk`);
      assert.equal(r[2], expected.scores[r[0]][1] ? "True" : "False");
      assert.equal(Number(r[5]), k + 1);
      assert.equal(r[8], spec.model.version);
    });
    await page.locator("input[id$='-cap']").fill("25");
    await page.locator("select[id$='-sort']").selectOption("priority");
    const [top] = await Promise.all([page.waitForEvent("download"), page.locator("button[id$='-dl-top']").click()]);
    const topRows = parseCsv(await readFile(await top.path(), "utf8")).rows;
    assert.equal(topRows.length, 25);
    assert.deepEqual(topRows.map((r) => Number(r[6])), Array.from({ length: 25 }, (_, i) => i + 1));
    await noHorizontalOverflow(page);
    await shot(page, `${label}-batch-results`);
    (await axe(page, "batch")).forEach((v) => minorA11y.add(v));
  });

  await check(`${label}: invalid and malformed files are reported, not scored`, async () => {
    await go(page, "/batch");
    const bad = raw.rows.slice(0, 5).map((r) => [...r]);
    bad[1][raw.columns.indexOf("Contract")] = "Monthly";
    bad[3][raw.columns.indexOf("tenure")] = "-2";
    const file = join(tmpdir(), `e2e_bad_${label}.csv`);
    await writeFile(file, toCsv(raw.columns, bad));
    await page.locator("#file").setInputFiles(file);
    await page.locator(".issues").waitFor();
    const text = await page.locator(".issues").innerText();
    assert.match(text, /2 problems found; nothing was scored/);
    assert.match(text, /Line 3: 'Contract' has invalid value 'Monthly'/);
    assert.match(text, /Line 5: 'tenure' must be a whole number/);
    assert.ok(!text.includes(bad[1][1]), "no customer record values are echoed");
    await shot(page, `${label}-batch-errors`);
    const ragged = join(tmpdir(), `e2e_ragged_${label}.csv`);
    await writeFile(ragged, "customerID,gender\nA,Male,extra\n");
    await page.locator("#file").setInputFiles(ragged);
    await page.locator(".state-error", { hasText: "could not be read" }).waitFor();
    const missing = join(tmpdir(), `e2e_missing_${label}.csv`);
    await writeFile(missing, "customerID,gender\nA,Male\n");
    await page.locator("#file").setInputFiles(missing);
    await page.locator(".issues", { hasText: "missing required column" }).waitFor();
  });

  await check(`${label}: no console errors, failed requests or CSP violations`, async () => {
    assert.deepEqual(page.problems, []);
  });
  await context.close();
}

await check("unknown route shows a not-found state", async () => {
  const { context, page } = await newPage({ width: 1024, height: 768 }, false);
  await page.goto(`${url}/#/nope`);
  await page.locator(".state-error", { hasText: "Page not found" }).waitFor();
  await context.close();
});

await check("missing data files show an error state with retry", async () => {
  const { context, page } = await newPage({ width: 1024, height: 768 }, false);
  await page.route("**/data/model.json", (r) => r.fulfill({ status: 503, body: "unavailable" }));
  await page.goto(`${url}/#/predict`);
  await page.locator(".state-error", { hasText: "could not be loaded" }).waitFor();
  assert.match(await page.locator(".state-error").innerText(), /HTTP 503/);
  await page.unroute("**/data/model.json");
  await page.locator("button[data-action=retry]").click();
  await page.locator("form.predict-form").waitFor();
  await context.close();
});

await browser.close();
server?.close();
const failed = results.filter((r) => !r[0]);
console.log(`\n${results.length - failed.length} passed, ${failed.length} failed`);
if (minorA11y.size) console.log(`minor/moderate axe findings: ${[...minorA11y].join(", ")}`);
process.exit(failed.length ? 1 : 0);
