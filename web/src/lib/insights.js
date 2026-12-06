// Plain-language insights for one cleaned record, computed from the exported model only.
//  - fieldContributions: log-odds contribution of each entered field relative to the average
//    training profile, (x - background) * weight, summed per field. They add up exactly to
//    logit(risk) - logit(average profile).
//  - scoreLevers: the model's score for the same record with Contract or PaymentMethod changed
//    (tests/insights.test.js compares these with the Python pipeline).

import { money } from "./format.js";

// Engineered inputs are reported under the field the customer actually entered.
const FIELD_OF = { tenure_group: "tenure", avg_monthly_charge: "MonthlyCharges" };

const SERVICE_NAMES = {
  OnlineSecurity: "online security", OnlineBackup: "online backup", DeviceProtection: "device protection",
  TechSupport: "tech support", StreamingTV: "TV streaming", StreamingMovies: "movie streaming",
};

/** Plain description of a customer's value for one field. */
function describe(field, rec) {
  const v = rec[field];
  switch (field) {
    case "tenure": return `${v} month${v === 1 ? "" : "s"} with the company`;
    case "MonthlyCharges": return `Monthly charges of ${money(v)}`;
    case "TotalCharges": return `Total charges of ${money(v)}`;
    case "Contract": return { "Month-to-month": "Month-to-month contract", "One year": "One-year contract", "Two year": "Two-year contract" }[v] ?? `Contract: ${v}`;
    case "InternetService": return v === "No" ? "No internet service" : `${v} internet`;
    case "PaymentMethod": return `Pays by ${v.replace(" (automatic)", "").toLowerCase()}${v.includes("automatic") ? " (automatic)" : ""}`;
    case "PaperlessBilling": return v === "Yes" ? "Paperless billing" : "Paper billing";
    case "PhoneService": return v === "Yes" ? "Has phone service" : "No phone service";
    case "MultipleLines": return v === "Yes" ? "Multiple phone lines" : v === "No" ? "Single phone line" : "No phone service";
    case "SeniorCitizen": return v === 1 ? "Senior citizen" : "Not a senior citizen";
    case "Dependents": return v === "Yes" ? "Has dependents" : "No dependents";
    case "Partner": return v === "Yes" ? "Has a partner" : "No partner";
    case "gender": return v;
    default:
      if (field in SERVICE_NAMES) {
        if (v === "Yes") return `Has ${SERVICE_NAMES[field]}`;
        if (v === "No") return `No ${SERVICE_NAMES[field]}`;
        return "No internet service";
      }
      return `${field}: ${v}`;
  }
}

/** Log-odds contribution of each entered field, relative to the average training profile. */
export function fieldContributions(model, rec) {
  const x = model.transform(rec);
  const { coef, explanation_background: bg, feature_source: src } = model.spec;
  const totals = new Map();
  x.forEach((v, j) => {
    const c = (v - bg[j]) * coef[j];
    if (c === 0) return;
    const field = FIELD_OF[src[j]] ?? src[j];
    totals.set(field, (totals.get(field) ?? 0) + c);
  });
  return [...totals].map(([field, logOdds]) => ({ field, logOdds, text: describe(field, rec) }));
}

export const MIN_EFFECT = 0.1; // log-odds; smaller contributions are not worth a line

/**
 * Changes a retention team could offer that the model responds to, each scored by re-running
 * the model on the same record with that one field changed. Only changes that lower the score
 * by at least one percentage point are listed.
 */
export function scoreLevers(model, rec) {
  const risk = model.risk(rec);
  const options = [];
  const contracts = { "Month-to-month": ["One year", "Two year"], "One year": ["Two year"] }[rec.Contract] ?? [];
  for (const c of contracts) {
    options.push({ text: `Moved to a ${c === "One year" ? "one" : "two"}-year contract`, risk: model.risk({ ...rec, Contract: c }) });
  }
  if (!rec.PaymentMethod.includes("automatic")) {
    const auto = ["Bank transfer (automatic)", "Credit card (automatic)"]
      .map((m) => ({ m, risk: model.risk({ ...rec, PaymentMethod: m }) }))
      .sort((a, b) => a.risk - b.risk);
    const same = Math.abs(auto[0].risk - auto[1].risk) < 1e-12;
    const how = same ? "" : ` (${auto[0].m.replace(" (automatic)", "").toLowerCase()})`;
    options.push({ text: `Switched to automatic payment${how}`, risk: auto[0].risk });
  }
  return options.filter((o) => risk - o.risk >= 0.01).sort((a, b) => a.risk - b.risk);
}
