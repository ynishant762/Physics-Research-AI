/**
 * Physics Engine Simulation page — integrated with TOOL_REGISTRY.
 * Loads tools from /api/physics/tools, generates param forms, displays PhysicsResult.
 */
import { physics } from "../js/api.js";
import { escHtml } from "../js/app.js";

let chartInstance = null;

const CATEGORY_LABELS = {
  "numerical_methods/ode_solvers":    "ODE Solvers",
  "numerical_methods/root_finding":   "Root Finding",
  "numerical_methods/linear_algebra": "Linear Algebra",
  "numerical_methods/integration":    "Integration",
  "simulations/mechanics":            "Classical Mechanics",
  "simulations/nbody":                "N-Body / Orbital",
  "simulations/waves_pde":            "Waves & PDE",
  "simulations/quantum":              "Quantum",
  "simulations/statistical":          "Statistical",
  "computational_physics/pde":        "Computational PDE",
  "computational_physics/fem":        "Finite Element",
  "computational_physics/md":         "Molecular Dynamics",
  "computational_physics/monte_carlo":"Monte Carlo",
  "advanced/gravity":                 "Advanced Gravity",
  "advanced/galaxy":                  "Galaxy Formation",
  "advanced/fluids":                  "Fluid Dynamics",
  "advanced/electromagnetics":        "Electromagnetics",
  "advanced/quantum_computing":       "Quantum Computing",
};

export async function render(container) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Left: catalog + params -->
  <div class="col-lg-4">

    <!-- Search + category filter -->
    <div class="mb-3">
      <input type="text" class="form-control mb-2" id="sim-search" placeholder="Search tools…">
      <select class="form-select" id="sim-category">
        <option value="">All categories</option>
      </select>
    </div>

    <!-- Tool catalog -->
    <div id="sim-catalog" class="d-flex flex-column gap-2">
      <div class="skeleton" style="height:52px"></div>
      <div class="skeleton" style="height:52px"></div>
      <div class="skeleton" style="height:52px"></div>
      <div class="skeleton" style="height:52px"></div>
    </div>

    <!-- Parameter panel -->
    <div id="param-panel" style="display:none">
      <hr class="divider mt-3">
      <h6 style="font-size:.85rem;margin-bottom:12px" id="param-title">Parameters</h6>
      <div id="param-inputs"></div>
      <button class="btn btn-primary w-100 mt-3" id="btn-run">
        <i class="bi bi-play-fill me-1"></i>Run simulation
      </button>
    </div>

    <div id="sim-error" class="mt-3"></div>
  </div>

  <!-- Right: results -->
  <div class="col-lg-8">
    <div id="sim-output">
      <div class="empty-state">
        <div class="empty-icon"><i class="bi bi-cpu"></i></div>
        <h5 class="serif">56 physics tools ready</h5>
        <p>Select a tool from the catalog on the left, configure parameters, and run.</p>
      </div>
    </div>
  </div>

</div>`;

  let allTools    = [];
  let selectedTool = null;

  const errEl   = container.querySelector("#sim-error");
  const output  = container.querySelector("#sim-output");
  const catSel  = container.querySelector("#sim-category");
  const search  = container.querySelector("#sim-search");

  function setError(msg) {
    errEl.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle me-2"></i>${escHtml(msg)}</div>`;
  }
  function clearError() { errEl.innerHTML = ""; }

  // ── Load tools ──────────────────────────────────────────────────────────────
  try {
    const manifest = await physics.tools();
    allTools = Array.isArray(manifest) ? manifest : (manifest.tools || []);

    // Populate category dropdown
    const categories = [...new Set(allTools.map(t => t.category))].sort();
    categories.forEach(cat => {
      const opt = document.createElement("option");
      opt.value = cat;
      opt.textContent = CATEGORY_LABELS[cat] || cat;
      catSel.appendChild(opt);
    });

    renderCatalog(allTools);
  } catch (err) {
    setError("Failed to load tools: " + err.message);
    container.querySelector("#sim-catalog").innerHTML =
      `<div class="text-secondary" style="font-size:.82rem">Could not load physics tools. Is the backend running?</div>`;
  }

  // ── Render catalog ──────────────────────────────────────────────────────────
  function renderCatalog(tools) {
    const catalog = container.querySelector("#sim-catalog");
    if (!tools.length) {
      catalog.innerHTML = `<p class="text-secondary" style="font-size:.82rem">No tools match.</p>`;
      return;
    }
    catalog.innerHTML = tools.map(t => `
      <div class="card p-3 card-hover" data-tool="${escHtml(t.name)}" style="cursor:pointer;transition:border-color 150ms,background 150ms">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
          <span style="font-size:.88rem;font-weight:500">${escHtml(t.name)}</span>
          <span class="badge-accent" style="font-size:.68rem;white-space:nowrap">${escHtml(CATEGORY_LABELS[t.category] || t.category)}</span>
        </div>
        <span class="text-secondary" style="font-size:.75rem;margin-top:2px">${escHtml((t.description || "").slice(0, 80))}${(t.description||"").length>80?"…":""}</span>
      </div>`).join("");

    catalog.querySelectorAll("[data-tool]").forEach(el => {
      el.addEventListener("click", () => selectTool(el.dataset.tool));
    });

    // Re-highlight selected if still visible
    if (selectedTool) highlightTool(catalog, selectedTool.name);
  }

  function highlightTool(catalog, name) {
    catalog.querySelectorAll("[data-tool]").forEach(el => {
      const active = el.dataset.tool === name;
      el.style.borderColor = active ? "var(--accent)" : "";
      el.style.background  = active ? "var(--accent-dim)" : "";
    });
  }

  function selectTool(name) {
    const tool = allTools.find(t => t.name === name);
    if (!tool) return;
    selectedTool = tool;
    clearError();

    const catalog = container.querySelector("#sim-catalog");
    highlightTool(catalog, name);

    container.querySelector("#param-title").textContent = tool.name;
    renderParams(tool);
    container.querySelector("#param-panel").style.display = "";
  }

  // ── Parameter form ───────────────────────────────────────────────────────────
  function renderParams(tool) {
    const inputs  = container.querySelector("#param-inputs");
    const schema  = tool.parameters || {};
    const entries = Object.entries(schema);

    if (!entries.length) {
      inputs.innerHTML = `<p class="text-secondary" style="font-size:.82rem">No configurable parameters.</p>`;
      return;
    }

    inputs.innerHTML = entries.map(([key, def]) => {
      const label  = key.replace(/_/g, " ");
      const defVal = def.default ?? "";
      const unit   = def.unit || "";
      const dtype  = def.type || "number";
      const isStr  = dtype === "str" || dtype === "string";
      const isBool = dtype === "bool" || dtype === "boolean";

      if (isBool) {
        return `
        <div class="param-row">
          <div>
            <div class="param-label">${escHtml(label)}</div>
            ${def.description ? `<div style="font-size:.7rem;color:var(--text-secondary)">${escHtml(def.description)}</div>` : ""}
          </div>
          <select class="form-select" style="width:100px;padding:4px 8px;font-size:.85rem" data-param="${escHtml(key)}">
            <option value="true"  ${defVal===true||defVal==="true"?"selected":""}>True</option>
            <option value="false" ${defVal===false||defVal==="false"?"selected":""}>False</option>
          </select>
        </div>`;
      }
      if (isStr) {
        return `
        <div class="param-row">
          <div>
            <div class="param-label">${escHtml(label)}${unit?` <span style="font-size:.72rem">(${escHtml(unit)})</span>`:""}
            </div>
            ${def.description ? `<div style="font-size:.7rem;color:var(--text-secondary)">${escHtml(def.description)}</div>` : ""}
          </div>
          <input type="text" class="form-control" style="width:120px;padding:4px 8px;font-size:.85rem"
            data-param="${escHtml(key)}" value="${escHtml(String(defVal))}">
        </div>`;
      }
      return `
      <div class="param-row">
        <div>
          <div class="param-label">${escHtml(label)}${unit?` <span style="font-size:.72rem">(${escHtml(unit)})</span>`:""}
          </div>
          ${def.description ? `<div style="font-size:.7rem;color:var(--text-secondary)">${escHtml(def.description)}</div>` : ""}
        </div>
        <input type="number" class="form-control" style="width:110px;padding:4px 8px;font-size:.85rem"
          data-param="${escHtml(key)}" value="${escHtml(String(defVal))}" step="any">
      </div>`;
    }).join("");
  }

  function collectParams() {
    const params = {};
    container.querySelectorAll("[data-param]").forEach(inp => {
      const key = inp.dataset.param;
      const raw = inp.value;
      if (inp.tagName === "SELECT") {
        params[key] = raw === "true";
      } else if (inp.type === "number") {
        const v = parseFloat(raw);
        params[key] = isNaN(v) ? raw : v;
      } else {
        params[key] = raw;
      }
    });
    return params;
  }

  // ── Run simulation ──────────────────────────────────────────────────────────
  container.querySelector("#btn-run").addEventListener("click", async () => {
    if (!selectedTool) return;
    clearError();
    output.innerHTML = `
      <div class="d-flex align-items-center gap-3 p-5">
        <div class="spinner-border" style="color:var(--accent);width:1.4rem;height:1.4rem"></div>
        <span class="text-secondary" style="font-size:.88rem">Running <strong>${escHtml(selectedTool.name)}</strong>…</span>
      </div>`;
    try {
      const r = await physics.simulate(selectedTool.name, collectParams());
      renderResults(r);
    } catch (err) {
      output.innerHTML = `<div class="inline-error p-4"><i class="bi bi-exclamation-triangle me-2"></i>${escHtml(err.message)}</div>`;
    }
  });

  // ── Result renderer ──────────────────────────────────────────────────────────
  function renderResults(r) {
    if (chartInstance) { chartInstance.destroy(); chartInstance = null; }

    const name    = r.name    || (selectedTool ? selectedTool.name : "Result");
    const latex   = r.equation_latex   || "";
    const acc     = r.accuracy_statement || "";
    const err     = r.error_vs_analytical;
    const conv    = r.convergence || null;
    const assumes = r.assumptions || [];
    const result  = r.result || {};

    // Build series for charting from result dict
    const seriesData = extractSeries(result);

    output.innerHTML = `
      <!-- Header -->
      <div class="d-flex align-items-center gap-2 mb-4 flex-wrap">
        <h5 style="margin:0;font-size:1rem">${escHtml(name)}</h5>
        ${conv ? `<span class="badge-accent" style="font-size:.72rem">${conv.converged ? "Converged" : "Did not converge"}</span>` : ""}
      </div>

      <!-- Equation -->
      ${latex ? `
      <div class="card p-3 mb-4" style="background:var(--bg-surface-2)">
        <div class="text-secondary" style="font-size:.72rem;margin-bottom:6px">Governing equation</div>
        <code style="font-size:.9rem;white-space:pre-wrap;color:var(--accent)">${escHtml(latex)}</code>
      </div>` : ""}

      <!-- Metric row -->
      <div class="row g-3 mb-4">
        ${err != null ? `
        <div class="col-sm-4">
          <div class="card p-3 text-center">
            <span class="text-secondary" style="font-size:.7rem">Error vs analytical</span>
            <span style="font-size:1.05rem;font-weight:700;color:var(--accent)">${typeof err === "number" ? err.toExponential(3) : escHtml(String(err))}</span>
          </div>
        </div>` : ""}
        ${conv && conv.iterations != null ? `
        <div class="col-sm-4">
          <div class="card p-3 text-center">
            <span class="text-secondary" style="font-size:.7rem">Iterations</span>
            <span style="font-size:1.05rem;font-weight:700;color:var(--accent)">${conv.iterations}</span>
          </div>
        </div>` : ""}
        ${conv && conv.final_residual != null ? `
        <div class="col-sm-4">
          <div class="card p-3 text-center">
            <span class="text-secondary" style="font-size:.7rem">Final residual</span>
            <span style="font-size:1.05rem;font-weight:700;color:var(--accent)">${Number(conv.final_residual).toExponential(3)}</span>
          </div>
        </div>` : ""}
      </div>

      <!-- Chart -->
      ${seriesData.length ? `
      <div class="card p-3 mb-4">
        <canvas id="sim-chart" style="max-height:320px"></canvas>
      </div>` : ""}

      <!-- Scalar result fields -->
      ${renderScalars(result)}

      <!-- Accuracy statement -->
      ${acc ? `
      <div class="card p-3 mb-3" style="background:var(--bg-surface-2)">
        <div class="text-secondary" style="font-size:.72rem;margin-bottom:4px">Accuracy</div>
        <p style="margin:0;font-size:.84rem">${escHtml(acc)}</p>
      </div>` : ""}

      <!-- Assumptions -->
      ${assumes.length ? `
      <div class="mb-3">
        <div class="text-secondary" style="font-size:.72rem;margin-bottom:6px">Assumptions</div>
        <ul style="margin:0;padding-left:18px;font-size:.82rem;color:var(--text-secondary)">
          ${assumes.map(a => `<li>${escHtml(String(a))}</li>`).join("")}
        </ul>
      </div>` : ""}

      <!-- Downloads -->
      ${r.plot_path || r.animation_path || r.csv_path ? `
      <div class="d-flex gap-2 flex-wrap mt-3">
        ${r.plot_path      ? `<a class="btn btn-sm btn-outline-primary" href="${escHtml(r.plot_path)}" target="_blank"><i class="bi bi-image me-1"></i>Plot</a>` : ""}
        ${r.animation_path ? `<a class="btn btn-sm btn-outline-primary" href="${escHtml(r.animation_path)}" target="_blank"><i class="bi bi-film me-1"></i>Animation</a>` : ""}
        ${r.csv_path       ? `<a class="btn btn-sm btn-outline-primary" href="${escHtml(r.csv_path)}" target="_blank"><i class="bi bi-filetype-csv me-1"></i>CSV</a>` : ""}
      </div>` : ""}`;

    if (seriesData.length) drawChart(seriesData);
  }

  function extractSeries(result) {
    const series = [];
    const t = result.t || result.time || result.x;
    if (!t || !Array.isArray(t)) return series;

    const candidates = ["y", "positions", "solution", "u", "psi", "magnetization"];
    for (const key of candidates) {
      const v = result[key];
      if (Array.isArray(v)) {
        if (Array.isArray(v[0])) {
          // 2D array: v[component][time]
          v.slice(0, 4).forEach((row, i) => {
            series.push({ label: `${key}[${i}]`, x: t, y: row });
          });
        } else {
          series.push({ label: key, x: t, y: v });
        }
        break;
      }
    }
    return series;
  }

  function renderScalars(result) {
    const scalars = {};
    for (const [k, v] of Object.entries(result)) {
      if (typeof v === "number" || (typeof v === "string" && !Array.isArray(v))) {
        scalars[k] = v;
      }
    }
    if (!Object.keys(scalars).length) return "";
    return `
    <div class="row g-2 mb-4">
      ${Object.entries(scalars).slice(0, 8).map(([k, v]) => `
      <div class="col-6 col-md-3">
        <div class="card p-3 text-center">
          <span class="text-secondary" style="font-size:.68rem">${escHtml(k.replace(/_/g," "))}</span>
          <span style="font-size:.9rem;font-weight:600;color:var(--accent)">${typeof v === "number" ? (Math.abs(v) > 1e4 || (Math.abs(v) < 1e-3 && v!==0) ? v.toExponential(3) : v.toPrecision(4)) : escHtml(String(v))}</span>
        </div>
      </div>`).join("")}
    </div>`;
  }

  function drawChart(seriesData) {
    if (!window.Chart) {
      const s = document.createElement("script");
      s.src = "https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js";
      s.onload = () => drawChart(seriesData);
      document.head.appendChild(s);
      return;
    }
    const canvas = document.getElementById("sim-chart");
    if (!canvas) return;

    const COLORS = ["#d97b3f","#4caf80","#f0a040","#a78bfa","#f05555","#60c8e8"];

    chartInstance = new Chart(canvas, {
      type: "line",
      data: {
        datasets: seriesData.map((s, i) => ({
          label:           s.label,
          data:            (s.y || []).map((y, j) => ({ x: (s.x || [])[j] ?? j, y })),
          borderColor:     COLORS[i % COLORS.length],
          backgroundColor: COLORS[i % COLORS.length] + "22",
          borderWidth:     2,
          pointRadius:     0,
          tension:         0.3,
        })),
      },
      options: {
        responsive: true,
        animation:  false,
        plugins: {
          legend: { labels: { color: "#9c9188", font: { size: 11 } } },
        },
        scales: {
          x: {
            type:  "linear",
            ticks: { color: "#9c9188" },
            grid:  { color: "rgba(255,255,255,.04)" },
          },
          y: {
            ticks: { color: "#9c9188" },
            grid:  { color: "rgba(255,255,255,.04)" },
          },
        },
      },
    });
  }

  // ── Filters ─────────────────────────────────────────────────────────────────
  function applyFilters() {
    const cat = catSel.value;
    const q   = search.value.trim().toLowerCase();
    const filtered = allTools.filter(t =>
      (!cat || t.category === cat) &&
      (!q   || t.name.toLowerCase().includes(q) || (t.description||"").toLowerCase().includes(q))
    );
    renderCatalog(filtered);
  }

  catSel.addEventListener("change", applyFilters);
  search.addEventListener("input",  applyFilters);
}
