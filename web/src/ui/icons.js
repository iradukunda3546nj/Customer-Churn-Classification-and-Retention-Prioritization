// Inline SVG icons (stroke = currentColor). Decorative: aria-hidden; text labels carry meaning.
import { trusted } from "./html.js";

const svg = (body, size = 20) => trusted(
  `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">${body}</svg>`,
);

export const icons = {
  dashboard: svg('<path d="M3 10.5 12 3l9 7.5"/><path d="M5 9.5V21h14V9.5"/><path d="M10 21v-6h4v6"/>'),
  predict: svg('<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 3.6-7 8-7"/><path d="m15 18 2 2 4-4"/>'),
  batch: svg('<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/><path d="M12 18v-6"/><path d="m9 15 3-3 3 3"/>'),
  customers: svg('<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6"/><circle cx="17.5" cy="9" r="2.5"/><path d="M17 14c2.6.2 4.5 2.2 4.5 5"/>'),
  model: svg('<path d="m12 3 9 4.5-9 4.5-9-4.5z"/><path d="m3 12 9 4.5 9-4.5"/><path d="m3 16.5 9 4.5 9-4.5"/>'),
  menu: svg('<path d="M4 6h16M4 12h16M4 18h16"/>', 22),
  close: svg('<path d="M6 6l12 12M18 6 6 18"/>', 22),
  info: svg('<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 7.5v.5"/>', 18),
  alert: svg('<path d="M12 3 2 20h20z"/><path d="M12 10v4"/><path d="M12 17v.5"/>', 18),
  check: svg('<path d="m5 12 4.5 4.5L19 7"/>', 16),
  cross: svg('<path d="M6 6l12 12M18 6 6 18"/>', 16),
  flag: svg('<path d="M5 21V4"/><path d="M5 4h11l-2 4 2 4H5"/>', 16),
  download: svg('<path d="M12 4v11"/><path d="m7 10 5 5 5-5"/><path d="M5 20h14"/>', 18),
  upload: svg('<path d="M12 20V9"/><path d="m7 14 5-5 5 5"/><path d="M5 4h14"/>', 28),
  search: svg('<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>', 18),
  users: svg('<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6"/><path d="M16 4.5a3.5 3.5 0 0 1 0 7"/><path d="M21.5 20c0-3-1.8-5.2-4.5-5.8"/>', 26),
  userX: svg('<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6"/><path d="m17 8 4 4M21 8l-4 4"/>', 26),
  target: svg('<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>', 26),
  gauge: svg('<path d="M4 18a8 8 0 1 1 16 0"/><path d="m12 18 4-6"/>', 26),
};

/** Brand mark: a radio mast with signal arcs. */
export const logo = trusted(`<svg class="logo-mark" width="40" height="40" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
  <circle cx="24" cy="15" r="3.5" fill="currentColor" stroke="none"/>
  <path d="M16.5 8.5a10 10 0 0 0 0 13M31.5 8.5a10 10 0 0 1 0 13"/>
  <path d="M11 4a17 17 0 0 0 0 22M37 4a17 17 0 0 1 0 22"/>
  <path d="M24 19 15 44M24 19l9 25M18.5 34h11M20.5 28h7"/>
</svg>`);

/** Faded mast illustration for the bottom of the sidebar (decorative). */
export const towerArt = trusted(`<svg class="tower-art" viewBox="0 0 220 230" fill="none" aria-hidden="true" focusable="false">
  <path class="hill hill-back" d="M0 178c40-22 84-26 124-12s70 14 96-2v66H0z"/>
  <path class="hill hill-front" d="M0 204c46-18 96-16 138-2s60 8 82-2v30H0z"/>
  <g class="mast" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="110" cy="52" r="7"/>
    <path d="M90 34a28 28 0 0 0 0 36M130 34a28 28 0 0 1 0 36"/>
    <path d="M76 22a46 46 0 0 0 0 60M144 22a46 46 0 0 1 0 60"/>
    <path d="M62 10a64 64 0 0 0 0 84M158 10a64 64 0 0 1 0 84"/>
    <path d="M110 59 80 200M110 59l30 141"/>
    <path d="M100 106h20M95 130h30M89 158h42M84 182h52"/>
    <path d="M100 106l25 24M120 106l-25 24M95 130l36 28M125 130l-36 28M89 158l47 24M131 158l-47 24"/>
  </g>
</svg>`);
