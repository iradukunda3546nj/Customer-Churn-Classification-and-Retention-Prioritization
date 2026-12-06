// Number formatting for display (en-US grouping). Raw values are kept for downloads.

const intFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

export const int = (v) => intFmt.format(v);
export const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const fixed = (v, digits = 3) => Number(v).toFixed(digits);
export const money = (v) => Number(v).toFixed(2);
export const signed = (v, digits = 2) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;
export const shortHash = (h) => `${h.slice(0, 12)}…`;
export const isoDate = (s) => s.slice(0, 10);

/** Human-readable name of an exported model input, e.g. "cat__Contract_Two year". */
export function featureLabel(name, labels) {
  const [kind, rest] = name.split("__");
  if (kind === "num") return `${labels[rest] || rest} (per standard deviation)`;
  const field = Object.keys(labels).sort((a, b) => b.length - a.length)
    .find((f) => rest === f || rest.startsWith(`${f}_`));
  if (!field) return rest;
  return `${labels[field]}: ${rest.slice(field.length + 1)}`;
}
