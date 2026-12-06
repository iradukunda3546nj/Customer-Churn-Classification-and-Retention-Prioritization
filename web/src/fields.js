// Display labels and form grouping for the 19 model inputs. Allowed values and the meaning of
// each field come from model.json (the training schema); only wording lives here.

export const FIELD_LABELS = {
  customerID: "Customer ID",
  gender: "Gender",
  SeniorCitizen: "Senior citizen",
  Partner: "Has a partner",
  Dependents: "Has dependents",
  tenure: "Tenure (months)",
  PhoneService: "Phone service",
  MultipleLines: "Multiple lines",
  InternetService: "Internet service",
  OnlineSecurity: "Online security",
  OnlineBackup: "Online backup",
  DeviceProtection: "Device protection",
  TechSupport: "Tech support",
  StreamingTV: "Streaming TV",
  StreamingMovies: "Streaming movies",
  Contract: "Contract",
  PaperlessBilling: "Paperless billing",
  PaymentMethod: "Payment method",
  MonthlyCharges: "Monthly charges",
  TotalCharges: "Total charges to date",
  tenure_group: "Tenure group",
  avg_monthly_charge: "Average monthly charge",
};

export const FORM_GROUPS = [
  { title: "Contract & billing", fields: ["Contract", "tenure", "MonthlyCharges", "TotalCharges", "PaperlessBilling", "PaymentMethod"] },
  { title: "Internet services", fields: ["InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] },
  { title: "Phone services", fields: ["PhoneService", "MultipleLines"] },
  { title: "Customer profile", fields: ["SeniorCitizen", "Partner", "Dependents", "gender"] },
];

export const NUMERIC_HINTS = {
  tenure: "Whole months with the company (0 for a new customer).",
  MonthlyCharges: "Current monthly bill, greater than 0.",
  TotalCharges: "Billed to date. May be left blank only when tenure is 0.",
};

/** Option labels for SeniorCitizen, which the data stores as 0/1. */
export const VALUE_LABELS = { SeniorCitizen: { 0: "No", 1: "Yes" } };

/** One sentence on how the frozen model uses a field, derived from model.json's field_use. */
export function fieldUseNote(field, spec) {
  const use = spec.field_use[field];
  if (!use) return "";
  const via = use.via_engineered.map((f) => FIELD_LABELS[f].toLowerCase());
  if (use.direct_weight && via.length) return `Used directly and through ${via.join(" and ")}.`;
  if (use.direct_weight) return "";
  if (via.length) return `Used through ${via.join(" and ")}.`;
  if (field === "PhoneService") return "Weight 0 in this model version; it decides which Multiple lines values are valid.";
  return "Weight 0 in this model version: it does not change the score, but it is part of the required record.";
}
