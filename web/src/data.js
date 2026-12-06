// Loads the exported model, dashboard figures and labelled sample data (static files under
// /data, produced by `python -m src.export_web`). Results are cached for the session.

import { parseCsv } from "./lib/csv.js";
import { ChurnModel } from "./lib/model.js";
import { validateAndClean } from "./lib/validate.js";

const cache = new Map();

async function fetchFile(name, as) {
  const response = await fetch(`/data/${name}`, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Could not load ${name} (HTTP ${response.status}).`);
  return as === "json" ? response.json() : response.text();
}

function once(key, load) {
  if (!cache.has(key)) {
    cache.set(key, load().catch((err) => {
      cache.delete(key); // allow a retry after a failed load
      throw err;
    }));
  }
  return cache.get(key);
}

export const loadModel = () => once("model", async () => new ChurnModel(await fetchFile("model.json", "json")));
export const loadDashboard = () => once("dashboard", () => fetchFile("dashboard.json", "json"));

/** Labelled sample data: held-out test customers (no Churn column), scored in the browser. */
export const loadSample = () => once("sample", async () => {
  const [model, text] = await Promise.all([loadModel(), fetchFile("sample_customers.csv", "text")]);
  const table = parseCsv(text);
  const records = validateAndClean(table, model.spec.input);
  return { table, records, scored: model.score(records) };
});
