/**
 * Hypotheses page — generate and browse research hypotheses.
 */
import { discovery as discoveryApi } from "../js/api.js";
import { escHtml }                   from "../js/app.js";

export async function render(container) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Generator panel -->
  <div class="col-lg-4">
    <div class="card p-4">
      <h6 style="font-size:.88rem;margin-bottom:16px"><i class="bi bi-lightbulb me-2 text-accent"></i>Generate hypothesis</h6>
      <div class="mb-3">
        <label class="form-label">Concept A</label>
        <input type="text" class="form-control" id="concept-a" placeholder="e.g. superconductivity">
      </div>
      <div class="mb-3">
        <label class="form-label">Concept B</label>
        <input type="text" class="form-control" id="concept-b" placeholder="e.g. topological insulators">
      </div>
      <div class="mb-3">
        <label class="form-label">Context <span class="text-secondary">(optional)</span></label>
        <textarea class="form-control" id="hyp-context" rows="2" placeholder="e.g. low-temperature physics"></textarea>
      </div>
      <div class="form-check form-switch mb-3">
        <input class="form-check-input" type="checkbox" id="save-hyp" checked>
        <label class="form-check-label" for="save-hyp" style="font-size:.85rem;color:var(--text-secondary)">Save to library</label>
      </div>
      <button class="btn btn-primary w-100" id="btn-generate">
        <i class="bi bi-stars me-2"></i>Generate
      </button>
      <div id="gen-error" class="mt-3"></div>
    </div>

    <!-- Frontiers shortcut -->
    <div class="card p-3 mt-3">
      <h6 style="font-size:.82rem;margin-bottom:8px"><i class="bi bi-compass me-2 text-accent"></i>Research frontiers</h6>
      <p class="text-secondary mb-2" style="font-size:.78rem">Explore pre-seeded research frontiers to spark ideas.</p>
      <button class="btn btn-outline-primary btn-sm w-100" id="btn-frontiers">Load frontiers</button>
      <div id="frontiers-list" class="mt-2"></div>
    </div>
  </div>

  <!-- Hypotheses list -->
  <div class="col-lg-8">
    <div class="d-flex align-items-center justify-content-between mb-3">
      <h6 style="margin:0">Hypothesis library</h6>
      <div class="d-flex gap-2">
        <select class="form-select form-select-sm" id="hyp-filter" style="width:160px">
          <option value="">All statuses</option>
          <option value="pending">Pending</option>
          <option value="exploring">Exploring</option>
          <option value="validated">Validated</option>
          <option value="rejected">Rejected</option>
        </select>
        <button class="btn btn-sm btn-outline-primary" id="btn-refresh">
          <i class="bi bi-arrow-clockwise"></i>
        </button>
      </div>
    </div>
    <div id="hyp-list"></div>
  </div>

</div>`;

  const errEl = container.querySelector("#gen-error");
  function setError(msg) { errEl.innerHTML = `<div class="inline-error mt-1"><i class="bi bi-exclamation-triangle"></i>${escHtml(msg)}</div>`; }
  function clearError() { errEl.innerHTML = ""; }

  async function loadHypotheses(status) {
    const list = container.querySelector("#hyp-list");
    list.innerHTML = `<div class="skeleton mb-2" style="height:80px"></div>`.repeat(3);
    try {
      const hyps = await discoveryApi.hypotheses(status || undefined, 50);
      if (!hyps.length) {
        list.innerHTML = `<div class="empty-state">
          <div class="empty-icon"><i class="bi bi-lightbulb"></i></div>
          <h5 class="serif">No hypotheses yet</h5>
          <p>Generate your first hypothesis using the panel on the left.</p>
        </div>`;
        return;
      }
      list.innerHTML = hyps.map(h => hypothesisCard(h)).join("");
      // Expand/collapse
      list.querySelectorAll(".hyp-card-header").forEach(hdr => {
        hdr.addEventListener("click", () => hdr.closest(".hyp-card").classList.toggle("expanded"));
      });
    } catch (err) {
      list.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  }

  container.querySelector("#btn-generate").addEventListener("click", async () => {
    const a       = container.querySelector("#concept-a").value.trim();
    const b       = container.querySelector("#concept-b").value.trim();
    const context = container.querySelector("#hyp-context").value.trim();
    const save    = container.querySelector("#save-hyp").checked;
    if (!a || !b) { setError("Enter both concepts."); return; }
    clearError();

    const btn = container.querySelector("#btn-generate");
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Generating…`;

    try {
      const r = await discoveryApi.generate(a, b, context || "", save);
      // Prepend a freshly generated card
      const list = container.querySelector("#hyp-list");
      const empty = list.querySelector(".empty-state");
      if (empty) empty.remove();
      const div = document.createElement("div");
      div.innerHTML = hypothesisCard(r);
      list.prepend(div.firstElementChild);
      div.querySelector(".hyp-card-header")?.addEventListener("click", e => e.currentTarget.closest(".hyp-card").classList.toggle("expanded"));
    } catch (err) { setError(err.message); }
    finally {
      btn.disabled = false;
      btn.innerHTML = `<i class="bi bi-stars me-2"></i>Generate`;
    }
  });

  container.querySelector("#btn-refresh").addEventListener("click", () => {
    loadHypotheses(container.querySelector("#hyp-filter").value);
  });

  container.querySelector("#hyp-filter").addEventListener("change", e => loadHypotheses(e.target.value));

  container.querySelector("#btn-frontiers").addEventListener("click", async () => {
    const frontiersList = container.querySelector("#frontiers-list");
    frontiersList.innerHTML = `<div class="spinner-border spinner-border-sm text-accent mt-2"></div>`;
    try {
      const r = await discoveryApi.frontiers();
      const frontiers = r.frontiers || r || [];
      frontiersList.innerHTML = (Array.isArray(frontiers) ? frontiers : []).slice(0, 6).map(f => `
        <div class="badge-accent d-block mt-1 cursor-pointer" style="cursor:pointer"
          onclick="document.getElementById('concept-a').value='${escHtml(typeof f === 'string' ? f : f.area || f.name || '')}'"
        >${escHtml(typeof f === "string" ? f : f.area || f.name || JSON.stringify(f))}</div>
      `).join("") || `<p class="text-secondary" style="font-size:.78rem">No frontiers found.</p>`;
    } catch {
      frontiersList.innerHTML = `<p class="text-secondary" style="font-size:.78rem">Could not load frontiers.</p>`;
    }
  });

  await loadHypotheses();
}

function statusBadge(status) {
  const map = {
    pending:   "badge-running",
    exploring: "badge-running",
    validated: "badge-pass",
    rejected:  "badge-fail",
  };
  return `<span class="${map[status] || "badge-accent"}" style="font-size:.7rem;padding:2px 8px;border-radius:12px">
    ${escHtml(status || "new")}
  </span>`;
}

function scoreBar(label, val) {
  if (val == null) return "";
  const pct = Math.round((val || 0) * 100);
  return `<div class="mb-1" style="font-size:.75rem">
    <div class="d-flex justify-content-between"><span class="text-secondary">${label}</span><span>${pct}%</span></div>
    <div class="progress" style="height:4px;background:var(--surface-2)">
      <div class="progress-bar" style="width:${pct}%;background:var(--accent)"></div>
    </div>
  </div>`;
}

function hypothesisCard(h) {
  const text = h.text || h.hypothesis || h.content || JSON.stringify(h);
  return `
  <div class="hyp-card mb-3">
    <div class="hyp-card-header">
      <i class="bi bi-lightbulb text-accent mt-1" style="flex-shrink:0"></i>
      <div style="flex:1;min-width:0">
        <p style="margin:0;font-size:.88rem;line-height:1.5">${escHtml(text)}</p>
        <div class="d-flex gap-2 mt-2">${statusBadge(h.status)}</div>
      </div>
      <i class="bi bi-chevron-down text-secondary" style="flex-shrink:0;font-size:.8rem;margin-top:4px"></i>
    </div>
    <div class="hyp-card-body">
      ${scoreBar("Novelty",      h.novelty_score)}
      ${scoreBar("Feasibility",  h.feasibility_score)}
      ${scoreBar("Impact",       h.impact_score)}
      ${h.supporting_papers?.length ? `
      <hr class="divider">
      <p class="text-secondary mb-1" style="font-size:.75rem">Supporting papers</p>
      <div class="d-flex flex-wrap gap-1">
        ${h.supporting_papers.map(p => `<span class="badge-accent" style="font-size:.7rem">${escHtml(typeof p === "string" ? p : p.title || JSON.stringify(p))}</span>`).join("")}
      </div>` : ""}
      ${h.contradicting_papers?.length ? `
      <hr class="divider">
      <p class="text-secondary mb-1" style="font-size:.75rem">Contradicting papers</p>
      <div class="d-flex flex-wrap gap-1">
        ${h.contradicting_papers.map(p => `<span style="background:rgba(240,85,85,.12);color:var(--danger);border-radius:12px;padding:2px 8px;font-size:.7rem">${escHtml(typeof p === "string" ? p : p.title || JSON.stringify(p))}</span>`).join("")}
      </div>` : ""}
    </div>
  </div>`;
}
