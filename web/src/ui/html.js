// Tiny safe templating: every interpolated value is HTML-escaped unless it is already a
// SafeHtml fragment built by `html`. Customer files are untrusted, so nothing from them is ever
// inserted as markup.

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

export class SafeHtml {
  constructor(text) {
    this.text = text;
  }

  toString() {
    return this.text;
  }
}

export const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (c) => ESCAPES[c]);

function part(value) {
  if (value === null || value === undefined || value === false) return "";
  if (value instanceof SafeHtml) return value.text;
  if (Array.isArray(value)) return value.map(part).join("");
  return escapeHtml(value);
}

/** Tagged template: html`<p>${userText}</p>` escapes userText. */
export function html(strings, ...values) {
  let out = strings[0];
  values.forEach((v, i) => { out += part(v) + strings[i + 1]; });
  return new SafeHtml(out);
}

/** Mark a trusted constant (e.g. an inline SVG icon from this codebase) as markup. */
export const trusted = (text) => new SafeHtml(text);

/** Replace an element's content with a SafeHtml fragment. */
export function mount(el, fragment) {
  if (!(fragment instanceof SafeHtml)) throw new Error("mount() needs an html`` fragment");
  el.innerHTML = fragment.text;
  applyGeometry(el);
}

/**
 * Bars and markers carry their geometry as data attributes (data-w, data-x as fractions 0-1),
 * applied through the CSSOM so the strict Content-Security-Policy (no inline styles) holds.
 */
export function applyGeometry(root) {
  root.querySelectorAll("[data-w]").forEach((el) => { el.style.width = `${Number(el.dataset.w) * 100}%`; });
  root.querySelectorAll("[data-x]").forEach((el) => { el.style.left = `${Number(el.dataset.x) * 100}%`; });
}
