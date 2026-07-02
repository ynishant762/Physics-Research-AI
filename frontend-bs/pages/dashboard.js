/**
 * Dashboard page — system health, agent cards, model analytics, recent logs.
 */
import { dashboard as dashApi } from "../js/api.js";
import { escHtml }              from "../js/app.js";

export async function render(container) {
  container.innerHTML = `
<div class="d-flex flex-column gap-4">

  <!-- Overview metrics -->
  <div class="row g-3" id="overview-row">
    ${metricSkeletons(4)}
  </div>

  <!-- Agents + Models -->
  <div class="row g-4">
    <div class="col-lg-6">
      <h6 style="font-size:.85rem;margin-bottom:12px"><i class="bi bi-robot me-2 text-accent"></i>Agent performance</h6>
      <div id="agents-grid" class="row g-2">${cardSkeletons(4)}</div>
    </div>
    <div class="col-lg-6">
      <h6 style="font-size:.85rem;margin-bottom:12px"><i class="bi bi-cpu me-2 text-accent"></i>Model analytics</h6>
      <div id="models-grid" class="row g-2">${cardSkeletons(3)}</div>
    </div>
  </div>

  <!-- Workflow timeline + Logs -->
  <div class="row g-4">
    <div class="col-lg-6">
      <h6 style="font-size:.85rem;margin-bottom:12px"><i class="bi bi-activity me-2 text-accent"></i>Recent workflows</h6>
      <div id="workflows-list"></div>
    </div>
    <div class="col-lg-6">
      <div class="d-flex align-items-center justify-content-between mb-2">
        <h6 style="font-size:.85rem;margin:0"><i class="bi bi-terminal me-2 text-accent"></i>Recent logs</h6>
        <button class="btn btn-sm btn-outline-primary" id="btn-refresh-logs">
          <i class="bi bi-arrow-clockwise"></i>
        </button>
      </div>
      <div id="logs-panel" style="height:280px;overflow-y:auto;font-family:monospace;font-size:.75rem;background:var(--surface-2);border-radius:var(--radius);padding:12px"></div>
    </div>
  </div>

</div>`;

  // Load all sections in parallel
  await Promise.all([
    loadOverview(container),
    loadAgents(container),
    loadModels(container),
    loadWorkflows(container),
    loadLogs(container),
  ]);

  container.querySelector("#btn-refresh-logs").addEventListener("click", () => loadLogs(container));
}

async function loadOverview(container) {
  const row = container.querySelector("#overview-row");
  try {
    const r = await dashApi.overview();
    row.innerHTML = [
      metric("CPU usage",    `${(r.cpu_percent || 0).toFixed(1)}%`,   "bi-cpu",           pctColor(r.cpu_percent)),
      metric("Memory",       `${(r.memory_percent || 0).toFixed(1)}%`,"bi-memory",         pctColor(r.memory_percent)),
      metric("Cache entries", String(r.cache_size   ?? "—"),          "bi-lightning",      "text-accent"),
      metric("DB tables",    String(r.db_tables     ?? "—"),           "bi-database",       "text-accent"),
    ].join("");
  } catch (err) {
    row.innerHTML = `<div class="col-12"><div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div></div>`;
  }
}

async function loadAgents(container) {
  const grid = container.querySelector("#agents-grid");
  try {
    const r = await dashApi.agents();
    const agents = r.agents || r || [];
    if (!agents.length) {
      grid.innerHTML = `<div class="col-12 text-secondary" style="font-size:.82rem">No agent data available.</div>`;
      return;
    }
    grid.innerHTML = agents.map(a => `
      <div class="col-6">
        <div class="card p-3">
          <div class="d-flex align-items-center gap-2 mb-1">
            <i class="bi bi-robot text-accent" style="font-size:.9rem"></i>
            <span style="font-size:.8rem;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(a.name || a.agent_name || "Agent")}</span>
          </div>
          ${a.avg_latency_ms != null ? `
          <div class="d-flex justify-content-between" style="font-size:.72rem">
            <span class="text-secondary">Avg latency</span>
            <span>${Math.round(a.avg_latency_ms)} ms</span>
          </div>` : ""}
          ${a.success_rate != null ? `
          <div class="mt-1">
            <div class="progress" style="height:3px;background:var(--surface-2)">
              <div class="progress-bar" style="width:${Math.round((a.success_rate||0)*100)}%;background:var(--success)"></div>
            </div>
            <div class="d-flex justify-content-between mt-1" style="font-size:.68rem;color:var(--text-secondary)">
              <span>Success rate</span><span>${Math.round((a.success_rate||0)*100)}%</span>
            </div>
          </div>` : ""}
        </div>
      </div>`).join("");
  } catch (err) {
    grid.innerHTML = `<div class="col-12"><div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div></div>`;
  }
}

async function loadModels(container) {
  const grid = container.querySelector("#models-grid");
  try {
    const r = await dashApi.models();
    const models = r.models || r || [];
    if (!models.length) {
      grid.innerHTML = `<div class="col-12 text-secondary" style="font-size:.82rem">No model data available.</div>`;
      return;
    }
    grid.innerHTML = models.map(m => `
      <div class="col-12">
        <div class="card p-3">
          <div class="d-flex align-items-center justify-content-between">
            <span style="font-size:.83rem;font-weight:500">${escHtml(m.name || m.model_name || "Model")}</span>
            <span class="badge-accent" style="font-size:.7rem">${escHtml(m.capability || "")}</span>
          </div>
          ${m.total_requests != null ? `
          <div class="d-flex gap-4 mt-2" style="font-size:.72rem;color:var(--text-secondary)">
            <span>${m.total_requests} requests</span>
            ${m.avg_latency_ms != null ? `<span>${Math.round(m.avg_latency_ms)} ms avg</span>` : ""}
          </div>` : ""}
        </div>
      </div>`).join("");
  } catch (err) {
    grid.innerHTML = `<div class="col-12"><div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div></div>`;
  }
}

async function loadWorkflows(container) {
  const list = container.querySelector("#workflows-list");
  try {
    const r = await dashApi.workflows();
    const wfs = r.workflows || r || [];
    if (!wfs.length) {
      list.innerHTML = `<p class="text-secondary" style="font-size:.82rem">No recent workflows.</p>`;
      return;
    }
    list.innerHTML = wfs.slice(0, 8).map(w => `
      <div class="d-flex align-items-center gap-3 mb-2 p-2" style="background:var(--surface-2);border-radius:var(--radius-sm)">
        <i class="bi bi-diagram-3 text-accent" style="font-size:.9rem;flex-shrink:0"></i>
        <div style="flex:1;min-width:0">
          <p style="font-size:.8rem;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(w.name || w.workflow_type || w.id || "Workflow")}</p>
          <p class="text-secondary mb-0" style="font-size:.72rem">${formatDate(w.created_at)}</p>
        </div>
        <span class="${statusClass(w.status)}" style="font-size:.7rem;padding:2px 8px;border-radius:12px">${escHtml(w.status || "")}</span>
      </div>`).join("");
  } catch (err) {
    list.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
  }
}

async function loadLogs(container) {
  const panel = container.querySelector("#logs-panel");
  panel.textContent = "Loading logs…";
  try {
    const r    = await dashApi.logs(50);
    const logs = r.logs || r || [];
    if (!logs.length) { panel.textContent = "No logs."; return; }
    panel.innerHTML = logs.map(l => {
      const level = (l.level || "info").toLowerCase();
      const color = level === "error" ? "var(--danger)" : level === "warning" ? "var(--warning)" : "var(--text-secondary)";
      return `<div style="color:${color};margin-bottom:2px">
        <span style="opacity:.5">${formatDate(l.timestamp)} </span>
        <span style="font-weight:600">[${escHtml(level.toUpperCase())}]</span>
        ${escHtml(l.message || JSON.stringify(l))}
      </div>`;
    }).join("");
    panel.scrollTop = panel.scrollHeight;
  } catch (err) {
    panel.innerHTML = `<span style="color:var(--danger)">${escHtml(err.message)}</span>`;
  }
}

// ─── Templates ────────────────────────────────────────────────────────────────
function metric(label, value, icon, cls = "text-accent") {
  return `<div class="col-6 col-md-3">
    <div class="card p-3 text-center">
      <i class="bi ${icon} ${cls}" style="font-size:1.5rem;margin-bottom:8px"></i>
      <p style="font-size:1.3rem;font-weight:700;margin:0;color:var(--text-primary)">${value}</p>
      <p class="text-secondary mb-0" style="font-size:.75rem">${label}</p>
    </div>
  </div>`;
}

function metricSkeletons(n) {
  return Array.from({length:n}, ()=>
    `<div class="col-6 col-md-3"><div class="skeleton" style="height:100px;border-radius:var(--radius)"></div></div>`
  ).join("");
}
function cardSkeletons(n) {
  return Array.from({length:n}, ()=>
    `<div class="col-6"><div class="skeleton" style="height:80px;border-radius:var(--radius)"></div></div>`
  ).join("");
}

function statusClass(s) {
  const m = { completed:"badge-pass", failed:"badge-fail", running:"badge-running", cancelled:"badge-uncertain" };
  return m[(s||"").toLowerCase()] || "badge-accent";
}

function pctColor(pct) {
  if (!pct) return "text-accent";
  if (pct > 80) return "text-danger";
  if (pct > 60) return "text-warning";
  return "text-success";
}

function formatDate(iso) {
  if (!iso) return "";
  return new Date(iso).toLocaleString(undefined, { month:"short", day:"numeric", hour:"2-digit", minute:"2-digit" });
}

// polyfill badge classes into DOM (reuse from main.css, defined already)
// text-danger, text-warning, text-success are Bootstrap builtins — they'll work fine
