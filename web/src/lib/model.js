// Browser implementation of the frozen scikit-learn pipeline exported by src/export_web.py:
//   FeatureBuilder (tenure_group, avg_monthly_charge)
//   -> StandardScaler on numeric inputs, OneHotEncoder(drop="if_binary") on categories
//   -> logistic regression: risk = 1 / (1 + exp(-(w . x + b)))
// Every parameter comes from model.json; nothing is fitted here. Parity with Python is checked
// by tests/parity.test.js on all 7,043 source records.

/** Engineered features, exactly as src/features.py::FeatureBuilder derives them. */
function derive(rec, features) {
  const out = {};
  const t = rec.tenure;
  if (features.engineered.includes("tenure_group")) {
    // pd.cut(tenure, bins=[-1, 12, 24, 48, inf], right=True)
    const bins = features.tenure_bins.map((b) => (b === null ? Infinity : b));
    let label = null;
    for (let k = 0; k < features.tenure_labels.length; k += 1) {
      if (t > bins[k] && t <= bins[k + 1]) label = features.tenure_labels[k];
    }
    if (label === null) throw new Error(`tenure ${t} is outside the tenure groups`);
    out.tenure_group = label;
  }
  if (features.engineered.includes("avg_monthly_charge")) {
    out.avg_monthly_charge = t > 0 ? rec.TotalCharges / Math.max(t, 1) : rec.MonthlyCharges;
  }
  return out;
}

export class ChurnModel {
  constructor(spec) {
    if (spec.export_schema !== 1) throw new Error("unsupported model export format");
    this.spec = spec;
    this.info = spec.model;
    this.threshold = spec.model.threshold;
    this.idColumn = spec.input.id_column;
    this.targetColumn = spec.input.target_column;
    const fieldGroup = {};
    for (const [group, fields] of Object.entries(spec.explanation_groups)) {
      for (const f of fields) fieldGroup[f] = group;
    }
    this.groups = Object.keys(spec.explanation_groups);
    this.featureGroup = spec.feature_source.map((f) => {
      if (!(f in fieldGroup)) throw new Error(`no explanation group for ${f}`);
      return fieldGroup[f];
    });
    this.averageLogit = spec.explanation_background.reduce((s, v, j) => s + v * spec.coef[j], 0)
      + spec.intercept;
  }

  /** The model's input vector for one cleaned record (same order as feature_names). */
  transform(rec) {
    const { preprocess, features } = this.spec;
    const values = { ...rec, ...derive(rec, features) };
    const x = [];
    for (const { name, mean, scale } of preprocess.numeric) {
      const v = values[name];
      if (typeof v !== "number" || !Number.isFinite(v)) throw new Error(`'${name}' must be a finite number`);
      x.push((v - mean) / scale);
    }
    for (const { name, categories, drop } of preprocess.categorical) {
      const k = categories.indexOf(values[name]);
      if (k < 0) throw new Error(`'${name}' has a level the model has not seen: '${values[name]}'`);
      categories.forEach((_, j) => { if (j !== drop) x.push(j === k ? 1 : 0); });
    }
    if (x.length !== this.spec.coef.length) throw new Error("input vector length does not match the model");
    return x;
  }

  logit(x) {
    let z = 0;
    for (let j = 0; j < x.length; j += 1) z += this.spec.coef[j] * x[j];
    return z + this.spec.intercept;
  }

  /** Churn risk (0-1) for one cleaned record. */
  risk(rec) {
    return 1 / (1 + Math.exp(-this.logit(this.transform(rec))));
  }

  /**
   * Score cleaned records like src/inference.py::ChurnModel.score: one row per customer,
   * ranked by risk (ties by customerID), with flags and the priority indicator.
   */
  score(records) {
    const id = this.idColumn;
    const rows = records.map((rec) => {
      const risk = this.risk(rec);
      const row = {
        customerID: rec[id],
        churn_risk: risk,
        flagged: risk >= this.threshold,
        MonthlyCharges: rec.MonthlyCharges,
        priority_indicator: risk * rec.MonthlyCharges,
        record: rec,
      };
      if (this.targetColumn in rec) row.observed_churn = rec[this.targetColumn];
      return row;
    });
    assignRanks(rows, "churn_risk", "risk_rank");
    assignRanks(rows, "priority_indicator", "priority_rank");
    return rows.sort((a, b) => a.risk_rank - b.risk_rank);
  }

  /**
   * Grouped log-odds contributions relative to the average training profile, like
   * ChurnModel.explain: contribution_j = w_j * (x_j - mean_j), summed within concept groups.
   * The group totals add up exactly to logit(risk) - logit(average profile).
   */
  explain(rec) {
    const x = this.transform(rec);
    const bg = this.spec.explanation_background;
    const totals = Object.fromEntries(this.groups.map((g) => [g, 0]));
    x.forEach((v, j) => { totals[this.featureGroup[j]] += (v - bg[j]) * this.spec.coef[j]; });
    const risk = 1 / (1 + Math.exp(-this.logit(x)));
    const contributions = this.groups
      .map((group) => ({
        group,
        log_odds: totals[group],
        fields: this.spec.explanation_groups[group].filter((f) => f in rec),
      }))
      .sort((a, b) => Math.abs(b.log_odds) - Math.abs(a.log_odds));
    return {
      churn_risk: risk,
      average_profile_risk: 1 / (1 + Math.exp(-this.averageLogit)),
      contributions,
    };
  }
}

/** Rank 1..n by value descending, ties broken by customerID ascending (code-point order). */
export function assignRanks(rows, valueKey, rankKey) {
  const order = rows.map((r, i) => i).sort((a, b) => {
    const d = rows[b][valueKey] - rows[a][valueKey];
    if (d !== 0) return d;
    return compareCodePoints(rows[a].customerID, rows[b].customerID);
  });
  order.forEach((idx, k) => { rows[idx][rankKey] = k + 1; });
}

function compareCodePoints(a, b) {
  const x = [...a];
  const y = [...b];
  for (let i = 0; i < Math.min(x.length, y.length); i += 1) {
    const d = x[i].codePointAt(0) - y[i].codePointAt(0);
    if (d !== 0) return d;
  }
  return x.length - y.length;
}

/** The `capacity` highest-ranked customers by "risk" or "priority" (select_for_outreach). */
export function selectForOutreach(scored, capacity, rankBy = "risk") {
  if (!Number.isInteger(capacity) || capacity < 1) {
    throw new Error("capacity must be a positive whole number of customers");
  }
  if (rankBy !== "risk" && rankBy !== "priority") throw new Error("rank_by must be 'risk' or 'priority'");
  const key = rankBy === "risk" ? "risk_rank" : "priority_rank";
  return [...scored].sort((a, b) => a[key] - b[key]).slice(0, capacity);
}

/** Columns of a downloaded results file (src/inference.py output plus the model version). */
export function resultsCsvColumns(scored) {
  const cols = ["customerID", "churn_risk", "flagged", "MonthlyCharges", "priority_indicator",
    "risk_rank", "priority_rank"];
  if (scored.some((r) => "observed_churn" in r)) cols.push("observed_churn");
  return [...cols, "model_version"];
}

export function resultsCsvRows(scored, version) {
  const cols = resultsCsvColumns(scored);
  return scored.map((r) => cols.map((c) => {
    if (c === "model_version") return version;
    if (c === "flagged") return r.flagged ? "True" : "False";
    return r[c];
  }));
}
