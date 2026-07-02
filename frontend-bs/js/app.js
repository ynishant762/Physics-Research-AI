/**
 * app.js — bootstraps the single-page app shell.
 * Handles: routing, sidebar active state, project switcher, connection status.
 */
import { wsManager }  from "./websocket.js";
import { projects as projectsApi, health } from "./api.js";
import { HEALTH_INTERVAL_MS } from "./config.js";

// ─── Page registry ────────────────────────────────────────────────────────────
const PAGES = [
  { hash: "research",     module: "/pages/research.js",     title: "Research chat",     subtitle: "Run multi-agent literature review & synthesis" },
  { hash: "papers",       module: "/pages/papers.js",       title: "Papers library",    subtitle: "Browse and manage your saved papers" },
  { hash: "teaching",     module: "/pages/teaching.js",     title: "Teaching agent",    subtitle: "Explain concepts, generate exercises" },
  { hash: "math",         module: "/pages/math.js",         title: "Math solver",       subtitle: "Extract, solve, and simplify equations" },
  { hash: "simulation",   module: "/pages/simulation.js",   title: "Simulation",        subtitle: "Run physics simulations with parameters" },
  { hash: "verification", module: "/pages/verification.js", title: "Verification",      subtitle: "Verify claims and derivations against literature" },
  { hash: "hypotheses",   module: "/pages/hypotheses.js",   title: "Hypotheses",        subtitle: "Generate and explore research hypotheses" },
  { hash: "notebook",     module: "/pages/notebook.js",     title: "Notebook",          subtitle: "Persistent research notes and observations" },
  { hash: "dashboard",    module: "/pages/dashboard.js",    title: "Dashboard",         subtitle: "System health, agents, and model metrics" },
  { hash: "upload",       module: "/pages/upload.js",       title: "Upload",            subtitle: "Add papers and experimental data" },
];

const DEFAULT_HASH = "research";

// ─── State ────────────────────────────────────────────────────────────────────
export let currentProjectId = null;
const projectChangeListeners = [];

export function onProjectChange(cb) { projectChangeListeners.push(cb); }
export function setProject(id) {
  currentProjectId = id;
  projectChangeListeners.forEach(cb => cb(id));
}

// ─── Router ───────────────────────────────────────────────────────────────────
let currentPage = null;

async function navigate(hash) {
  const page = PAGES.find(p => p.hash === hash) || PAGES[0];
  if (currentPage === page.hash) return;
  currentPage = page.hash;

  // Update active nav link
  document.querySelectorAll(".nav-link[data-page]").forEach(el => {
    el.classList.toggle("active", el.dataset.page === page.hash);
  });

  // Update topbar
  document.getElementById("page-title").textContent    = page.title;
  document.getElementById("page-subtitle").textContent = page.subtitle;

  // Load page module
  const content = document.getElementById("page-content");
  content.innerHTML = `<div class="d-flex justify-content-center align-items-center" style="height:200px">
    <div class="spinner-border text-accent" role="status"></div>
  </div>`;

  try {
    const mod = await import(page.module);
    if (mod.render) {
      content.innerHTML = "";
      mod.render(content, { projectId: currentProjectId });
    }
  } catch (err) {
    content.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>Failed to load page: ${err.message}</div>`;
    console.error(err);
  }
}

// ─── Project switcher ─────────────────────────────────────────────────────────
async function loadProjects() {
  const sel = document.getElementById("project-select");
  if (!sel) return;
  try {
    const list = await projectsApi.list();
    sel.innerHTML = `<option value="">— no project selected —</option>` +
      list.map(p => `<option value="${p.id}">${escHtml(p.name)}</option>`).join("");
    if (list.length > 0) {
      sel.value = list[0].id;
      setProject(list[0].id);
    }
  } catch {
    sel.innerHTML = `<option value="">Error loading projects</option>`;
  }
}

function setupProjectSwitcher() {
  const sel = document.getElementById("project-select");
  if (!sel) return;
  sel.addEventListener("change", () => {
    setProject(sel.value || null);
    // Re-render current page with new project
    const hash = location.hash.slice(1) || DEFAULT_HASH;
    currentPage = null; // force re-render
    navigate(hash);
  });

  document.getElementById("new-project-btn")?.addEventListener("click", () => {
    showNewProjectModal();
  });
}

function showNewProjectModal() {
  const modalEl = document.getElementById("newProjectModal");
  if (!modalEl) return;
  const modal = new bootstrap.Modal(modalEl);
  modal.show();

  document.getElementById("createProjectBtn").onclick = async () => {
    const name  = document.getElementById("newProjectName").value.trim();
    const topic = document.getElementById("newProjectTopic").value.trim();
    if (!name) return;
    try {
      await projectsApi.create(name, topic);
      modal.hide();
      await loadProjects();
    } catch (err) {
      document.getElementById("newProjectError").textContent = err.message;
      document.getElementById("newProjectError").style.display = "block";
    }
  };
}

// ─── Connection status ────────────────────────────────────────────────────────
function updateStatusDot(state) {
  const dot  = document.getElementById("status-dot");
  const text = document.getElementById("status-text");
  if (!dot || !text) return;
  dot.className  = `status-dot ${state}`;
  text.textContent = state === "connected" ? "Connected" :
                     state === "offline"   ? "Offline"   : "Disconnected";
}

function startHealthCheck() {
  async function ping() {
    try {
      await health.simple();
      updateStatusDot("connected");
    } catch {
      updateStatusDot("offline");
    }
  }
  ping();
  setInterval(ping, HEALTH_INTERVAL_MS);
}

// ─── Mobile offcanvas sidebar ─────────────────────────────────────────────────
function setupMobileNav() {
  document.getElementById("hamburger")?.addEventListener("click", () => {
    const oc = bootstrap.Offcanvas.getOrCreateInstance(
      document.getElementById("mobileSidebar")
    );
    oc.show();
  });
}

// ─── Init ─────────────────────────────────────────────────────────────────────
export async function init() {
  // WebSocket
  wsManager.on("__connected__",    () => updateStatusDot("connected"));
  wsManager.on("__disconnected__", () => updateStatusDot("disconnected"));
  wsManager.on("__error__",        () => updateStatusDot("offline"));
  wsManager.connect();

  // Projects
  await loadProjects();
  setupProjectSwitcher();

  // Health check (REST ping for precise status)
  startHealthCheck();

  // Mobile
  setupMobileNav();

  // Route on hash change
  window.addEventListener("hashchange", () => {
    navigate(location.hash.slice(1) || DEFAULT_HASH);
  });

  // Initial route
  navigate(location.hash.slice(1) || DEFAULT_HASH);
}

// ─── Helpers (exported for pages) ────────────────────────────────────────────
export function escHtml(str = "") {
  return String(str).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

export function showError(container, msg) {
  const div = document.createElement("div");
  div.className = "inline-error mt-3";
  div.innerHTML = `<i class="bi bi-exclamation-triangle"></i>${escHtml(msg)}`;
  container.appendChild(div);
}

export function skeletonCards(n = 3) {
  return Array.from({ length: n }, () =>
    `<div class="col"><div class="skeleton skeleton-card"></div></div>`
  ).join("");
}
