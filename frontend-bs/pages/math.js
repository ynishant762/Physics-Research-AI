/**
 * Math Solver page — text input / image upload, extract, solve, simplify.
 */
import { math as mathApi } from "../js/api.js";
import { escHtml }         from "../js/app.js";

export function render(container) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Left: input panel -->
  <div class="col-lg-5">

    <!-- Tabs: text / image -->
    <ul class="nav nav-tabs mb-3" id="math-tabs">
      <li class="nav-item"><button class="nav-link active" data-tab="text">Text input</button></li>
      <li class="nav-item"><button class="nav-link"        data-tab="image">Image upload</button></li>
    </ul>

    <!-- Text tab -->
    <div id="tab-text">
      <label class="form-label">Equation or text containing equations</label>
      <textarea class="form-control font-monospace" id="math-input" rows="5"
        placeholder="e.g.  E = mc^2  or paste a paragraph with LaTeX…"></textarea>
      <div class="d-flex gap-2 mt-3 flex-wrap">
        <button class="btn btn-primary btn-sm"         id="btn-extract">
          <i class="bi bi-box-arrow-in-down me-1"></i>Extract
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-simplify">
          <i class="bi bi-arrows-collapse me-1"></i>Simplify
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-expand">
          <i class="bi bi-arrows-expand me-1"></i>Expand
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-factor">
          <i class="bi bi-scissors me-1"></i>Factor
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-symbols">
          <i class="bi bi-alphabet me-1"></i>Symbols
        </button>
      </div>

      <!-- Solve row -->
      <hr class="divider">
      <div class="d-flex gap-2 align-items-end">
        <div style="flex:1">
          <label class="form-label">Solve for variable</label>
          <input type="text" class="form-control" id="solve-var" placeholder="x, y, E …">
        </div>
        <button class="btn btn-outline-primary btn-sm mb-0" id="btn-solve" style="height:38px">
          <i class="bi bi-play me-1"></i>Solve
        </button>
      </div>
    </div>

    <!-- Image tab -->
    <div id="tab-image" style="display:none">
      <div class="drop-zone" id="math-drop">
        <i class="bi bi-image"></i>
        <p class="mb-1" style="font-size:.9rem">Drop an image or click to upload</p>
        <p class="text-secondary" style="font-size:.78rem">PNG, JPEG supported</p>
        <input type="file" id="math-file" accept="image/*" style="display:none">
      </div>
      <div id="image-preview" class="mt-3" style="display:none">
        <img id="preview-img" style="max-width:100%;border-radius:var(--radius-sm)">
      </div>
      <button class="btn btn-primary btn-sm mt-3 w-100" id="btn-extract-image" style="display:none">
        <i class="bi bi-search me-1"></i>Extract equations from image
      </button>
    </div>

    <div id="math-error" class="mt-3"></div>
  </div>

  <!-- Right: output -->
  <div class="col-lg-7">
    <div id="math-output">
      <div class="empty-state">
        <div class="empty-icon"><i class="bi bi-calculator"></i></div>
        <h5 class="serif">Enter an equation to begin</h5>
        <p>Extract equations from text, solve symbolically, simplify, expand, or factor LaTeX expressions.</p>
      </div>
    </div>
  </div>

</div>`;

  const output = container.querySelector("#math-output");
  const errEl  = container.querySelector("#math-error");

  function clearError() { errEl.innerHTML = ""; }
  function showError(msg) {
    errEl.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(msg)}</div>`;
  }
  function setLoading() {
    output.innerHTML = `<div class="d-flex align-items-center gap-3 p-3">
      <div class="spinner-border text-accent" style="width:1.2rem;height:1.2rem"></div>
      <span class="text-secondary" style="font-size:.85rem">Processing…</span>
    </div>`;
  }
  function getInput() { return container.querySelector("#math-input").value.trim(); }

  // Tabs
  container.querySelectorAll("#math-tabs .nav-link").forEach(btn => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("#math-tabs .nav-link").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      container.querySelector("#tab-text").style.display  = btn.dataset.tab === "text"  ? "" : "none";
      container.querySelector("#tab-image").style.display = btn.dataset.tab === "image" ? "" : "none";
    });
  });

  // Extract from text
  container.querySelector("#btn-extract").addEventListener("click", async () => {
    const text = getInput(); if (!text) return; clearError(); setLoading();
    try {
      const r = await mathApi.extract(text);
      renderEquationList(r.equations || [], r.count || 0);
    } catch (err) { showError(err.message); }
  });

  // Simplify
  container.querySelector("#btn-simplify").addEventListener("click", async () => {
    const latex = getInput(); if (!latex) return; clearError(); setLoading();
    try {
      const r = await mathApi.simplify(latex);
      renderSingle("Simplified", r.simplified, r.equivalent_form);
    } catch (err) { showError(err.message); }
  });

  // Expand
  container.querySelector("#btn-expand").addEventListener("click", async () => {
    const latex = getInput(); if (!latex) return; clearError(); setLoading();
    try {
      const r = await mathApi.expand(latex);
      renderSingle("Expanded", r.expanded);
    } catch (err) { showError(err.message); }
  });

  // Factor
  container.querySelector("#btn-factor").addEventListener("click", async () => {
    const latex = getInput(); if (!latex) return; clearError(); setLoading();
    try {
      const r = await mathApi.factor(latex);
      renderSingle("Factored", r.factored);
    } catch (err) { showError(err.message); }
  });

  // Symbols
  container.querySelector("#btn-symbols").addEventListener("click", async () => {
    const latex = getInput(); if (!latex) return; clearError(); setLoading();
    try {
      const r = await mathApi.symbols(latex);
      output.innerHTML = `
        <div class="card p-4">
          <h6 style="font-size:.85rem;color:var(--text-secondary)">Free symbols</h6>
          <div class="d-flex flex-wrap gap-2 mt-2">
            ${(r.symbols || []).map(s => `<code class="badge-accent">${escHtml(s)}</code>`).join("") || "<span class='text-secondary' style='font-size:.85rem'>None found</span>"}
          </div>
        </div>`;
    } catch (err) { showError(err.message); }
  });

  // Solve
  container.querySelector("#btn-solve").addEventListener("click", async () => {
    const equation = getInput();
    const variable = container.querySelector("#solve-var").value.trim();
    if (!equation || !variable) { showError("Enter both an equation and a variable to solve for."); return; }
    clearError(); setLoading();
    try {
      const r = await mathApi.solve(equation, variable);
      output.innerHTML = `
        <div class="card p-4">
          <h6 style="font-size:.85rem;color:var(--text-secondary)">Solutions for <code>${escHtml(variable)}</code></h6>
          ${r.solutions?.length
            ? r.solutions.map((s, i) => `
              <div class="mt-3 p-3" style="background:var(--surface-2);border-radius:var(--radius-sm)">
                <span class="badge-accent mb-2 d-inline-block">Solution ${i+1}</span>
                <pre style="margin:0;font-size:.9rem"><code>${escHtml(String(s))}</code></pre>
              </div>`).join("")
            : `<p class="text-secondary mt-2" style="font-size:.85rem">No solutions found.</p>`}
        </div>`;
    } catch (err) { showError(err.message); }
  });

  // Image drop zone
  const dropZone = container.querySelector("#math-drop");
  const fileInput = container.querySelector("#math-file");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("drag-over"); });
  dropZone.addEventListener("dragleave", ()=> dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", e => {
    e.preventDefault(); dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) handleImageFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => { if (fileInput.files[0]) handleImageFile(fileInput.files[0]); });

  function handleImageFile(file) {
    const preview = container.querySelector("#image-preview");
    const img     = container.querySelector("#preview-img");
    const btn     = container.querySelector("#btn-extract-image");
    img.src = URL.createObjectURL(file);
    preview.style.display = "";
    btn.style.display = "";
    btn._file = file;
  }

  container.querySelector("#btn-extract-image").addEventListener("click", async function() {
    if (!this._file) return; clearError(); setLoading();
    try {
      const r = await mathApi.extractFromImage(this._file);
      renderEquationList(r.equations || [], r.equations?.length || 0);
    } catch (err) { showError(err.message); }
  });

  // ─── Output renderers ──────────────────────────────────────────────────────
  function renderEquationList(equations, count) {
    if (!count) {
      output.innerHTML = `<div class="card p-4 text-secondary" style="font-size:.85rem">No equations found in the input.</div>`;
      return;
    }
    output.innerHTML = `
      <div class="d-flex align-items-center gap-2 mb-3">
        <h6 style="margin:0">Extracted equations</h6>
        <span class="badge-accent">${count}</span>
      </div>
      <div class="d-flex flex-column gap-2">
        ${equations.map((eq, i) => `
        <div class="card p-3">
          <div class="d-flex align-items-start gap-3">
            <span class="badge-accent">${i+1}</span>
            <div>
              <pre style="margin:0;font-size:.88rem"><code>${escHtml(typeof eq === "string" ? eq : eq.latex || eq.raw || JSON.stringify(eq))}</code></pre>
              ${eq.type ? `<span class="text-secondary" style="font-size:.75rem">${escHtml(eq.type)}</span>` : ""}
            </div>
          </div>
          <div class="d-flex gap-2 mt-2">
            <button class="btn btn-sm btn-outline-primary" onclick="fillInput(this)"
              data-eq="${escHtml(typeof eq === "string" ? eq : eq.latex || "")}">
              <i class="bi bi-arrow-up-left"></i> Use this
            </button>
          </div>
        </div>`).join("")}
      </div>`;

    // Wire "use this" buttons
    container.querySelectorAll("[data-eq]").forEach(btn => {
      btn.addEventListener("click", () => {
        container.querySelector("#math-input").value = btn.dataset.eq;
        container.querySelector("#math-tabs .nav-link").click(); // switch to text tab
      });
    });
  }

  function renderSingle(label, result, alternate) {
    output.innerHTML = `
      <div class="card p-4">
        <h6 style="font-size:.85rem;color:var(--text-secondary)">${label}</h6>
        <pre class="mt-2" style="font-size:.95rem"><code>${escHtml(String(result ?? "—"))}</code></pre>
        ${alternate ? `<p class="text-secondary mt-2 mb-0" style="font-size:.82rem">Equivalent: <code>${escHtml(String(alternate))}</code></p>` : ""}
      </div>`;
  }
}
