// Accessible charts built from HTML/SVG. Every chart has an accessible name, keyboard-focusable
// marks with the same tooltip as hover, value labels, and a data-table view, so no value is
// reachable by colour or hover alone.

import { html, trusted } from "./html.js";

let tooltipEl = null;

/** One shared tooltip, driven by [data-tip] marks on hover and keyboard focus. */
export function initTooltips() {
  if (tooltipEl) return;
  tooltipEl = document.createElement("div");
  tooltipEl.className = "tooltip";
  tooltipEl.setAttribute("role", "tooltip");
  tooltipEl.hidden = true;
  document.body.append(tooltipEl);
  const show = (target) => {
    tooltipEl.textContent = target.dataset.tip;
    tooltipEl.hidden = false;
    const r = target.getBoundingClientRect();
    const t = tooltipEl.getBoundingClientRect();
    const left = Math.min(Math.max(8, r.left + r.width / 2 - t.width / 2), window.innerWidth - t.width - 8);
    const top = r.top - t.height - 8 < 8 ? r.bottom + 8 : r.top - t.height - 8;
    tooltipEl.style.left = `${left + window.scrollX}px`;
    tooltipEl.style.top = `${top + window.scrollY}px`;
  };
  const hide = () => { tooltipEl.hidden = true; };
  document.addEventListener("pointerover", (e) => {
    const target = e.target.closest?.("[data-tip]");
    if (target) show(target); else hide();
  });
  document.addEventListener("focusin", (e) => {
    const target = e.target.closest?.("[data-tip]");
    if (target) show(target); else hide();
  });
  document.addEventListener("focusout", hide);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
}

/** A collapsible table with the chart's values. */
export function dataTable(caption, headers, rows) {
  return html`<details class="data-table">
    <summary>Show data table</summary>
    <div class="table-scroll" tabindex="0" role="region" aria-label="${caption} (table)"><table>
      <caption class="sr-only">${caption}</caption>
      <thead><tr>${headers.map((h) => html`<th scope="col">${h}</th>`)}</tr></thead>
      <tbody>${rows.map((r) => html`<tr>${r.map((c, i) => (i === 0 ? html`<th scope="row">${c}</th>` : html`<td>${c}</td>`))}</tr>`)}</tbody>
    </table></div>
  </details>`;
}

/**
 * Horizontal bars for one series. items: [{label, value, display, tip}].
 * emphasis "max": the largest bar in the accent colour, others neutral (one story per chart).
 */
export function barChart({ label, items, emphasis = null, max = null }) {
  const top = max ?? Math.max(...items.map((d) => d.value), 0);
  const maxValue = Math.max(...items.map((d) => d.value));
  return html`<div class="bars" role="group" aria-label="${label}">
    ${items.map((d) => {
      const tone = emphasis === "max" && d.value !== maxValue ? "muted" : "accent";
      return html`<div class="bar-row">
        <span class="bar-label">${d.label}</span>
        <span class="bar-track">
          <span class="bar bar-${tone}" data-w="${top > 0 ? (0.82 * d.value) / top : 0}" role="img" tabindex="0" data-tip="${d.tip}" aria-label="${d.tip}"></span>
          <span class="bar-value">${d.display}</span>
        </span>
      </div>`;
    })}
  </div>`;
}

/**
 * Diverging bars around zero: positive values extend right in red ("raises"), negative values
 * extend left in blue ("lowers"). items: [{label, value, display, tip}].
 */
export function divergingChart({ label, items, posLabel, negLabel }) {
  const maxAbs = Math.max(...items.map((d) => Math.abs(d.value)), 1e-12);
  return html`<div class="diverging" role="group" aria-label="${label}">
    <div class="div-legend" aria-hidden="true">
      <span><i class="swatch swatch-neg"></i>${negLabel}</span>
      <span><i class="swatch swatch-pos"></i>${posLabel}</span>
    </div>
    ${items.map((d) => {
      const share = Math.abs(d.value) / maxAbs / 2;
      const side = d.value >= 0 ? "pos" : "neg";
      return html`<div class="div-row">
        <span class="bar-label">${d.label}</span>
        <span class="div-track">
          <span class="div-axis" aria-hidden="true"></span>
          <span class="div-bar div-${side}" data-w="${share}" data-x="${d.value >= 0 ? 0.5 : 0.5 - share}" role="img" tabindex="0" data-tip="${d.tip}" aria-label="${d.tip}"></span>
        </span>
        <span class="div-value">${d.display}</span>
      </div>`;
    })}
  </div>`;
}

/**
 * Reliability diagram: mean predicted risk (x) vs observed churn rate (y) per score decile,
 * with the diagonal of perfect calibration. Drawn at the container's width.
 */
export function calibrationSvg({ predicted, observed, n }, width) {
  const w = Math.max(280, Math.min(width, 640));
  const h = Math.round(w * 0.62);
  const m = { top: 12, right: 16, bottom: 44, left: 52 };
  const top = Math.ceil(Math.max(...predicted, ...observed) * 10) / 10;
  const sx = (v) => m.left + (v / top) * (w - m.left - m.right);
  const sy = (v) => h - m.bottom - (v / top) * (h - m.top - m.bottom);
  const ticks = Array.from({ length: Math.round(top * 10) + 1 }, (_, i) => i / 10).filter((_, i, a) => a.length <= 6 || i % 2 === 0);
  const grid = ticks.map((t) => `<line class="grid" x1="${m.left}" x2="${w - m.right}" y1="${sy(t)}" y2="${sy(t)}"/>`
    + `<text class="tick" x="${m.left - 8}" y="${sy(t) + 4}" text-anchor="end">${Math.round(t * 100)}%</text>`
    + `<text class="tick" x="${sx(t)}" y="${h - m.bottom + 18}" text-anchor="middle">${Math.round(t * 100)}%</text>`).join("");
  const pts = predicted.map((p, i) => [sx(p), sy(observed[i])]);
  const path = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");
  const dots = pts.map(([x, y], i) => {
    const tip = `Decile ${i + 1} (${n[i]} customers): mean predicted ${(predicted[i] * 100).toFixed(1)}%, observed ${(observed[i] * 100).toFixed(1)}%`;
    return `<circle class="dot" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" role="img" tabindex="0" data-tip="${tip}" aria-label="${tip}"/>`;
  }).join("");
  return trusted(`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="group" aria-label="Calibration on held-out test customers: predicted risk against observed churn rate by score decile">
    ${grid}
    <line class="ref" x1="${sx(0)}" y1="${sy(0)}" x2="${sx(top)}" y2="${sy(top)}"/>
    <text class="ref-label" x="${sx(top * 0.62)}" y="${sy(top * 0.62) - 8}" text-anchor="end">perfect calibration</text>
    <path class="line" d="${path}"/>
    ${dots}
    <text class="axis-title" x="${(m.left + w - m.right) / 2}" y="${h - 6}" text-anchor="middle">Mean predicted churn risk (decile)</text>
    <text class="axis-title" transform="translate(14 ${(m.top + h - m.bottom) / 2}) rotate(-90)" text-anchor="middle">Observed churn rate</text>
  </svg>`);
}

/** Render an SVG chart at its container's width, and again when the width changes. */
export function responsiveSvg(el, draw) {
  let last = 0;
  const render = () => {
    const width = Math.floor(el.clientWidth);
    if (width && width !== last) {
      last = width;
      el.innerHTML = draw(width).text;
    }
  };
  const ro = new ResizeObserver(render);
  ro.observe(el);
  render();
  return () => ro.disconnect();
}
