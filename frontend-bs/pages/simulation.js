/**
 * Simulation page — catalog browser, parameter input, results visualization.
 * Renders results as a line chart when series data is present (Chart.js via CDN).
 */
import { simulation as simApi } from "../js/api.js";
import { escHtml }              from "../js/app.js";

let chartInstance = null;

export async function render(container) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Left: catalog + params -->
  <div class="col-lg-4">

    <!-- Category filter -->
    <div class="mb-3">
      <label class="form-label" for="sim-category">Category</label>
      <select class="form-select" id="sim-category">
        <option value="">All categories</option>
        <option value="classical">Classical mechanics</option>
        <option value="quantum">Quantum</option>
        <option value="waves">Waves</option>
        <option value="thermodynamics">Thermodynamics</option>
      </select>
    </div>

    <!-- Simulation selector -->
    <div class="mb-3">
      <label class="form-label">Select simulation</label>
      <div id="sim-catalog" class="d-flex flex-column gap-2">
        <div class="skeleton" style="height:48px"></div>
        <div class="skeleton" style="height:48px"></div>
        <div class="skeleton" style="height:48px"></div>
      </div>
    </div>

    <!-- Parameter panel -->
    <div id="param-panel" style="display:none">
      <hr class="divider">
      <h6 style="font-size:.85rem;margin-bottom:12px">Parameters</h6>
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
        <div class="empty-icon"><i class="bi bi-graph-up"></i></div>
        <h5 class="serif">Choose a simulation</h5>
        <p>Select a simulation from the catalog, set parameters, and press run.</p>
      </div>
    </div>
  </div>

</div>`;

  let selectedSim  = null;
  let simSchema    = null;

  const errEl  = container.querySelector("#sim-error");
  const output = container.querySelector("#sim-output");

  function setError(msg) {
    errEl.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(msg)}</div>`;
  }
  function clearError() { errEl.innerHTML = ""; }

  // Load catalog
  async function loadCatalog(category) {
    const catalog = container.querySelector("#sim-catalog");
    catalog.innerHTML = `<div class="d-flex align-items-center gap-2 text-secondary" style="font-size:.82rem">
      <div class="spinner-border" style="width:.9rem;height:.9rem"></div> Loading…
    </div>`;
    try {
      const r = await simApi.catalog(category || undefined);
      const sims = r.simulations || [];
      if (!sims.length) {
        catalog.innerHTML = `<p class="text-secondary" style="font-size:.82rem">No simulations found.</p>`;
        return;
      }
      catalog.innerHTML = sims.map(s => `
        <div class="card p-3 card-hover" data-sim="${escHtml(s.name)}" style="cursor:pointer">
          <span style="font-size:.88rem;font-weight:500">${escHtml(s.display_name || s.name)}</span>
          <span class="text-secondary" style="font-size:.75rem">${escHtml(s.description || "")}</span>
        </div>`).join("");
      catalog.querySelectorAll("[data-sim]").forEach(el => {
        el.addEventListener("click", () => selectSim(el.dataset.sim, catalog));
      });
    } catch (err) { setError(err.message); }
  }

  async function selectSim(name, catalog) {
    // Highlight
    catalog.querySelectorAll("[data-sim]").forEach(el => {
      el.style.borderColor = el.dataset.sim === name ? "var(--accent)" : "";
      el.style.background  = el.dataset.sim === name ? "var(--accent-dim)" : "";
    });
    selectedSim = name;
    container.querySelector("#param-panel").style.display = "none";
    clearError();

    try {
      const meta = await simApi.catalogItem(name);
      simSchema  = meta;
      renderParams(meta);
      container.querySelector("#param-panel").style.display = "";
    } catch (err) { setError(err.message); }
  }

  function renderParams(meta) {
    const inputs = container.querySelector("#param-inputs");
    const schema = meta.parameter_schema || meta.params || {};

    if (!Object.keys(schema).length) {
      inputs.innerHTML = `<p class="text-secondary" style="font-size:.82rem">No configurable parameters.</p>`;
      return;
    }

    inputs.innerHTML = Object.entries(schema).map(([key, def]) => {
      const label   = def.title || key;
      const defVal  = def.default ?? "";
      const unit    = def.unit || "";
      return `
      <div class="param-row">
        <div>
          <div class="param-label">${escHtml(label)}${unit ? ` <span style="font-size:.72rem;color:var(--text-secondary)">(${escHtml(unit)})</span>` : ""}</div>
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
      const v = parseFloat(inp.value);
      params[inp.dataset.param] = isNaN(v) ? inp.value : v;
    });
    return params;
  }

  container.querySelector("#btn-run").addEventListener("click", async () => {
    if (!selectedSim) return; clearError();
    output.innerHTML = `<div class="d-flex align-items-center gap-3 p-4">
      <div class="spinner-border text-accent" style="width:1.2rem;height:1.2rem"></div>
      <span class="text-secondary" style="font-size:.85rem">Running simulation…</span>
    </div>`;
    try {
      const r = await simApi.run(selectedSim, collectParams());
      renderResults(r);
    } catch (err) {
      output.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  });

  function renderResults(r) {
    if (chartInstance) { chartInstance.destroy(); chartInstance = null; }

    const series  = r.series  || [];
    const scalars = r.scalars || {};
    const meta    = r.meta    || {};

    output.innerHTML = `
      <div class="d-flex align-items-center justify-content-between mb-3">
        <h6 style="margin:0">${escHtml(meta.simulation_name || selectedSim)}</h6>
        <span class="badge-accent">${escHtml(meta.time_unit || "")}</span>
      </div>
      ${series.length ? `<canvas id="sim-chart" style="max-height:340px"></canvas>` : ""}
      ${Object.keys(scalars).length ? `
      <div class="mt-4">
        <h6 style="font-size:.82rem;color:var(--text-secondary)">Scalar results</h6>
        <div class="row g-2 mt-1">
          ${Object.entries(scalars).map(([k, v]) => `
          <div class="col-6 col-md-4">
            <div class="card p-3 text-center">
              <span class="text-secondary" style="font-size:.72rem">${escHtml(k)}</span>
              <span style="font-size:1rem;font-weight:600;color:var(--accent)">${typeof v === "number" ? v.toPrecision(4) : escHtml(String(v))}</span>
            </div>
          </div>`).join("")}
        </div>
      </div>` : ""}
      ${meta.error_estimate ? `<p class="text-secondary mt-3" style="font-size:.78rem">Error estimate: ${escHtml(String(meta.error_estimate))}</p>` : ""}`;

    if (series.length) drawChart(series, meta);
  }

  function drawChart(series, meta) {
    // Lazy-load Chart.js
    if (!window.Chart) {
      const script = document.createElement("script");
      script.src = "https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js";
      script.onload = () => drawChart(series, meta);
      document.head.appendChild(script);
      return;
    }

    const canvas = document.getElementById("sim-chart");
    if (!canvas) return;

    const colors = ["#6c8aff","#4caf80","#f0a040","#f05555","#a78bfa"];

    chartInstance = new Chart(canvas, {
      type: "line",
      data: {
        datasets: series.map((s, i) => ({
          label:           s.label || s.name || `Series ${i+1}`,
          data:            (s.y || []).map((y, j) => ({ x: (s.x||[])[j] ?? j, y })),
          borderColor:     colors[i % colors.length],
          backgroundColor: colors[i % colors.length] + "22",
          borderWidth:     2,
          pointRadius:     0,
          tension:         0.3,
        })),
      },
      options: {
        responsive: true,
        animation:  false,
        plugins: {
          legend: { labels: { color: "#8b90a0", font: { size: 11 } } },
        },
        scales: {
          x: {
            type: "linear",
            title: { display: !!meta.time_unit, text: meta.time_unit || "t", color: "#8b90a0" },
            ticks: { color: "#8b90a0" },
            grid:  { color: "rgba(255,255,255,.04)" },
          },
          y: {
            ticks: { color: "#8b90a0" },
            grid:  { color: "rgba(255,255,255,.04)" },
          },
        },
      },
    });
  }

  // Category filter
  container.querySelector("#sim-category").addEventListener("change", e => loadCatalog(e.target.value));

  // Initial load
  await loadCatalog("");
}
