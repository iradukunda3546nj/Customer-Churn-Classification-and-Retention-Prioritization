// Text helpers that reproduce Python's string semantics where validation depends on them.

// Characters for which Python's str.isspace() is true. pandas `.str.strip()` removes exactly
// these. JavaScript's String.prototype.trim() differs (it strips U+FEFF but not U+001C-U+001F
// or U+0085), so validation uses pyStrip to accept and reject exactly what Python does.
const PY_SPACE = new Set([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
  0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

export function pyStrip(value) {
  const s = String(value);
  let start = 0;
  let end = s.length;
  while (start < end && PY_SPACE.has(s.charCodeAt(start))) start += 1;
  while (end > start && PY_SPACE.has(s.charCodeAt(end - 1))) end -= 1;
  return s.slice(start, end);
}

// Decimal numbers that pandas.to_numeric accepts and that are finite. pandas also reads
// 'inf'/'Infinity' and overflowing values; src/data.py rejects those, and so do we.
const DECIMAL = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

/** Parse stripped text like pandas.to_numeric. Returns NaN when it is not a finite number. */
export function parseFiniteNumber(text) {
  if (!DECIMAL.test(text)) return NaN;
  const value = Number(text);
  return Number.isFinite(value) ? value : NaN;
}

/** Python repr() of a list of plain strings (the allowed category levels in messages). */
export function pyListRepr(items) {
  return `[${items.map((s) => (s.includes("'") ? `"${s}"` : `'${s}'`)).join(", ")}]`;
}
