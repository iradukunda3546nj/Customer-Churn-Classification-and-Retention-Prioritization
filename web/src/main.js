// App shell: navigation, hash routing, loading and error states.

import "./styles.css";
import { loadModel } from "./data.js";
import { initTooltips } from "./ui/charts.js";
import { html, mount } from "./ui/html.js";
import { icons, logo, towerArt } from "./ui/icons.js";
import { errorState, loadingState } from "./ui/layout.js";
import * as batch from "./views/batch.js";
import * as customers from "./views/customers.js";
import * as dashboard from "./views/dashboard.js";
import * as modelView from "./views/model.js";
import * as predict from "./views/predict.js";

const ROUTES = [
  { path: "/", label: "Dashboard", title: "Dashboard", icon: icons.dashboard, view: dashboard },
  { path: "/predict", label: "Predict churn", title: "Score a customer", icon: icons.predict, view: predict },
  { path: "/batch", label: "Batch scoring", title: "Score a customer file", icon: icons.batch, view: batch },
  { path: "/customers", label: "At-risk customers", title: "At-risk customers (sample)", icon: icons.customers, view: customers },
  { path: "/model", label: "Model & limits", title: "Model & limitations", icon: icons.model, view: modelView },
];
const APP_NAME = "Telecom Churn Risk";

function shell() {
  mount(document.getElementById("app"), html`
    <a class="skip-link" href="#main">Skip to content</a>
    <header class="topbar">
      <button class="icon-btn" id="nav-toggle" aria-controls="sidebar" aria-expanded="false" aria-label="Open navigation">${icons.menu}</button>
      <a class="brand brand-small" href="#/">${logo}<span>Telecom<br>Churn</span></a>
    </header>
    <nav class="sidebar" id="sidebar" aria-label="Main">
      <a class="brand" href="#/">${logo}<span>Telecom<br>Churn</span></a>
      <ul class="nav-list">${ROUTES.map((r) => html`<li><a href="#${r.path}" data-path="${r.path}">${r.icon}<span>${r.label}</span></a></li>`)}</ul>
      <div class="sidebar-art">${towerArt}</div>
    </nav>
    <div class="scrim" id="scrim" hidden></div>
    <main id="main" tabindex="-1">
      <div id="view"></div>
      <footer class="app-footer"><p>Scores are computed in your browser; customer files are not uploaded.
        Model <span id="footer-version">v–</span>. <a href="#/model">Limitations and sources</a>.</p></footer>
    </main>`);
}

function setNav(open) {
  document.body.classList.toggle("nav-open", open);
  const toggle = document.getElementById("nav-toggle");
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  mount(toggle, open ? icons.close : icons.menu);
  document.getElementById("scrim").hidden = !open;
}

let renderToken = 0;

async function route() {
  const path = (location.hash.replace(/^#/, "") || "/").split("?")[0];
  const match = ROUTES.find((r) => r.path === path);
  const view = document.getElementById("view");
  if (!match) {
    mount(view, html`<div class="state state-error" role="alert">${icons.alert}<div><p><strong>Page not found</strong></p>
      <p><a href="#/">Go to the dashboard</a></p></div></div>`);
    return;
  }
  document.title = `${match.title} · ${APP_NAME}`;
  document.querySelectorAll(".nav-list a").forEach((a) => {
    if (a.dataset.path === match.path) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  setNav(false);
  const token = ++renderToken;
  mount(view, loadingState());
  const target = document.createElement("div");
  try {
    await match.view.render(target);
    if (token !== renderToken) return; // the user navigated away meanwhile
    view.replaceChildren(target);
    window.scrollTo(0, 0);
    target.querySelector("h1")?.focus({ preventScroll: true });
  } catch (err) {
    if (token !== renderToken) return;
    console.error(err);
    mount(view, errorState("This page could not be loaded", err.message || "Unexpected error."));
    view.querySelector("[data-action=retry]")?.addEventListener("click", route);
  }
}

shell();
initTooltips();
document.getElementById("nav-toggle").addEventListener("click", () => setNav(!document.body.classList.contains("nav-open")));
document.getElementById("scrim").addEventListener("click", () => setNav(false));
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && document.body.classList.contains("nav-open")) setNav(false); });
window.addEventListener("hashchange", route);
route();
loadModel().then(
  (m) => { document.getElementById("footer-version").textContent = `v${m.info.version}`; },
  () => { document.getElementById("footer-version").textContent = "(model files unavailable)"; },
);
