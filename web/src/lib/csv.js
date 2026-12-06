// CSV reading/writing for customer files. Reading matches
// pandas.read_csv(path, dtype=str, keep_default_na=False) for well-formed files: every value is
// kept as text, a leading UTF-8 BOM is removed, blank lines are skipped, quoted fields may hold
// commas, doubled quotes and newlines. Unlike pandas, malformed tables (ragged rows, duplicate or
// empty column names) are rejected with a clear message instead of being padded or renamed.

export class CsvFormatError extends Error {}

/** Split CSV text into records of raw string fields, with the line each record starts on. */
function records(text) {
  const out = [];
  let row = [];
  let field = "";
  let quoted = false;
  let hasContent = false; // the current line has any character, comma or quote
  let line = 1;
  let rowLine = 1;
  const finishRow = () => {
    if (hasContent) {
      row.push(field);
      out.push({ fields: row, line: rowLine }); // completely empty lines are skipped, as in pandas
    }
    row = [];
    field = "";
    hasContent = false;
  };
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = false;
      } else {
        if (ch === "\n" || (ch === "\r" && text[i + 1] !== "\n")) line += 1;
        field += ch;
      }
    } else if (ch === '"' && field === "") {
      quoted = true;
      hasContent = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
      hasContent = true;
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i += 1;
      finishRow();
      line += 1;
      rowLine = line;
    } else {
      field += ch;
      hasContent = true;
    }
  }
  if (quoted) throw new CsvFormatError(`a quoted field starting on line ${rowLine} is never closed`);
  finishRow();
  return out;
}

/**
 * Parse CSV text into { columns, rows, lines } where rows are arrays of strings and lines[i] is
 * the 1-based line number of row i in the file (for error messages).
 */
export function parseCsv(text) {
  const clean = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const recs = records(clean);
  if (recs.length === 0) throw new CsvFormatError("the file is empty");
  const columns = recs[0].fields;
  const seen = new Set();
  columns.forEach((c, i) => {
    if (c === "") throw new CsvFormatError(`column ${i + 1} of the header row has no name`);
    if (seen.has(c)) throw new CsvFormatError(`column name '${c}' appears more than once`);
    seen.add(c);
  });
  const rows = [];
  const lines = [];
  for (const { fields, line } of recs.slice(1)) {
    if (fields.length !== columns.length) {
      throw new CsvFormatError(
        `line ${line} has ${fields.length} value(s) but the header has ${columns.length} columns`,
      );
    }
    rows.push(fields);
    lines.push(line);
  }
  return { columns, rows, lines };
}

function quoteField(value) {
  const s = value === null || value === undefined ? "" : String(value);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** Serialise rows (arrays) under a header, "\n" line endings, quoting only where needed. */
export function toCsv(columns, rows) {
  const lines = [columns.map(quoteField).join(",")];
  for (const row of rows) lines.push(row.map(quoteField).join(","));
  return `${lines.join("\n")}\n`;
}
