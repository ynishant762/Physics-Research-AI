/**
 * Teaching Agent page — explain concepts, generate exercises, show learning paths.
 */
import { teaching as teachingApi } from "../js/api.js";
import { escHtml }                 from "../js/app.js";

export function render(container) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Left: concept input + tabs -->
  <div class="col-lg-7">
    <div class="card p-4 mb-4">
      <div class="d-flex gap-3 align-items-end">
        <div style="flex:1">
          <label class="form-label" for="concept-input">Physics concept</label>
          <input type="text" class="form-control" id="concept-input"
            placeholder="e.g. quantum tunnelling, Hamiltonian mechanics">
        </div>
        <div>
          <label class="form-label" for="level-select">Level</label>
          <select class="form-select" id="level-select" style="width:140px">
            <option value="beginner">Beginner</option>
            <option value="intermediate" selected>Intermediate</option>
            <option value="advanced">Advanced</option>
            <option value="expert">Expert</option>
          </select>
        </div>
      </div>
      <div class="d-flex gap-2 mt-3 flex-wrap">
        <button class="btn btn-primary btn-sm" id="btn-explain">
          <i class="bi bi-chat-text me-1"></i>Explain
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-analogy">
          <i class="bi bi-arrow-left-right me-1"></i>Analogy
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-exercises">
          <i class="bi bi-pencil me-1"></i>Exercises
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-questions">
          <i class="bi bi-question-circle me-1"></i>Socratic questions
        </button>
        <button class="btn btn-outline-primary btn-sm" id="btn-path">
          <i class="bi bi-signpost me-1"></i>Learning path
        </button>
      </div>
    </div>

    <!-- Output -->
    <div id="teaching-output">
      <div class="empty-state">
        <div class="empty-icon"><i class="bi bi-mortarboard"></i></div>
        <h5 class="serif">Enter a concept to begin</h5>
        <p>The teaching agent will explain, analogise, and generate exercises tailored to your level.</p>
      </div>
    </div>
  </div>

  <!-- Right: prerequisites + related -->
  <div class="col-lg-5">
    <div class="card p-3 mb-3">
      <h6 style="font-size:.85rem;margin-bottom:12px"><i class="bi bi-diagram-2 me-2 text-accent"></i>Prerequisites</h6>
      <div id="prereq-list">
        <p class="text-secondary" style="font-size:.82rem">Enter a concept to see prerequisites.</p>
      </div>
    </div>
    <div class="card p-3">
      <h6 style="font-size:.85rem;margin-bottom:12px"><i class="bi bi-share me-2 text-accent"></i>Related concepts</h6>
      <div id="related-list">
        <p class="text-secondary" style="font-size:.82rem">Enter a concept to see related topics.</p>
      </div>
    </div>
  </div>

</div>`;

  function getConcept() { return container.querySelector("#concept-input").value.trim(); }
  function getLevel()   { return container.querySelector("#level-select").value; }
  const output = container.querySelector("#teaching-output");

  function setLoading() {
    output.innerHTML = `<div class="d-flex align-items-center gap-3 p-3">
      <div class="spinner-border text-accent" style="width:1.2rem;height:1.2rem"></div>
      <span class="text-secondary" style="font-size:.85rem">Generating…</span>
    </div>`;
  }

  function setError(msg) {
    output.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(msg)}</div>`;
  }

  container.querySelector("#btn-explain").addEventListener("click", async () => {
    const concept = getConcept();
    if (!concept) return;
    setLoading();
    loadSideInfo(concept);
    try {
      const r = await teachingApi.explain(concept, getLevel());
      output.innerHTML = `
        <div class="card p-4">
          <h6 style="font-size:.88rem;color:var(--text-secondary)">Explanation — ${escHtml(concept)}</h6>
          <p style="font-size:.9rem;line-height:1.75;white-space:pre-wrap">${escHtml(r.explanation || "")}</p>
          ${r.key_points?.length ? `
          <hr class="divider">
          <h6 style="font-size:.82rem">Key points</h6>
          <ul style="font-size:.85rem;color:var(--text-secondary);padding-left:1.2em">
            ${r.key_points.map(k => `<li>${escHtml(k)}</li>`).join("")}
          </ul>` : ""}
          ${r.analogy ? `
          <hr class="divider">
          <h6 style="font-size:.82rem"><i class="bi bi-arrow-left-right me-1 text-accent"></i>Analogy</h6>
          <p style="font-size:.85rem;color:var(--text-secondary)">${escHtml(r.analogy)}</p>` : ""}
          ${r.misconceptions?.length ? `
          <hr class="divider">
          <h6 style="font-size:.82rem"><i class="bi bi-exclamation-circle me-1 text-warning"></i>Common misconceptions</h6>
          <ul style="font-size:.85rem;color:var(--text-secondary);padding-left:1.2em">
            ${r.misconceptions.map(m => `<li>${escHtml(m)}</li>`).join("")}
          </ul>` : ""}
        </div>`;
    } catch (err) { setError(err.message); }
  });

  container.querySelector("#btn-analogy").addEventListener("click", async () => {
    const concept = getConcept();
    if (!concept) return;
    setLoading();
    try {
      const r = await teachingApi.analogy(concept);
      output.innerHTML = `
        <div class="card p-4">
          <h6 style="font-size:.88rem;color:var(--text-secondary)">Analogy — ${escHtml(concept)}</h6>
          <p style="font-size:.9rem;line-height:1.75">${escHtml(r.analogy || "")}</p>
          ${r.explanation ? `<hr class="divider"><p style="font-size:.85rem;color:var(--text-secondary)">${escHtml(r.explanation)}</p>` : ""}
        </div>`;
    } catch (err) { setError(err.message); }
  });

  container.querySelector("#btn-exercises").addEventListener("click", async () => {
    const concept = getConcept();
    if (!concept) return;
    setLoading();
    try {
      const r = await teachingApi.exercises(concept, getLevel(), 3);
      output.innerHTML = `<div class="d-flex flex-column gap-3">
        ${(r || []).map((ex, i) => `
        <div class="card p-4">
          <h6 style="font-size:.85rem">Exercise ${i + 1}</h6>
          <p style="font-size:.88rem">${escHtml(ex.problem || "")}</p>
          ${ex.hints?.length ? `
          <details class="mt-2">
            <summary style="font-size:.8rem;color:var(--accent);cursor:pointer">Show hints</summary>
            <ul style="font-size:.82rem;color:var(--text-secondary);margin-top:8px">
              ${ex.hints.map(h => `<li>${escHtml(h)}</li>`).join("")}
            </ul>
          </details>` : ""}
          ${ex.solution ? `
          <details class="mt-2">
            <summary style="font-size:.8rem;color:var(--text-secondary);cursor:pointer">Show solution</summary>
            <p style="font-size:.85rem;margin-top:8px;color:var(--text-secondary)">${escHtml(ex.solution)}</p>
          </details>` : ""}
        </div>`).join("")}
      </div>`;
    } catch (err) { setError(err.message); }
  });

  container.querySelector("#btn-questions").addEventListener("click", async () => {
    const concept = getConcept();
    if (!concept) return;
    setLoading();
    try {
      const r = await teachingApi.questions(concept, 5);
      output.innerHTML = `
        <div class="card p-4">
          <h6 style="font-size:.88rem;color:var(--text-secondary)">Socratic questions — ${escHtml(concept)}</h6>
          <ol style="font-size:.88rem;line-height:2;padding-left:1.2em;color:var(--text-primary)">
            ${(r || []).map(q => `<li>${escHtml(q)}</li>`).join("")}
          </ol>
        </div>`;
    } catch (err) { setError(err.message); }
  });

  container.querySelector("#btn-path").addEventListener("click", async () => {
    const concept = getConcept();
    if (!concept) return;
    setLoading();
    try {
      const r = await teachingApi.learningPath(concept, getLevel() === "expert" ? "advanced" : getLevel());
      output.innerHTML = `
        <div class="card p-4">
          <h6 style="font-size:.88rem;color:var(--text-secondary)">Learning path to ${escHtml(concept)}</h6>
          <div class="d-flex flex-column gap-3 mt-3">
            ${(r.steps || []).map((step, i) => `
            <div style="display:flex;gap:12px;align-items:flex-start">
              <div style="width:24px;height:24px;border-radius:50%;background:var(--accent-dim);color:var(--accent);display:flex;align-items:center;justify-content:center;font-size:.75rem;font-weight:700;flex-shrink:0">${i+1}</div>
              <div>
                <div class="d-flex flex-wrap gap-1 mb-1">${(step.concepts||[]).map(c=>`<span class="badge-accent">${escHtml(c)}</span>`).join("")}</div>
                ${step.duration ? `<span class="text-secondary" style="font-size:.75rem">${escHtml(step.duration)}</span>` : ""}
              </div>
            </div>`).join("")}
          </div>
        </div>`;
    } catch (err) { setError(err.message); }
  });

  async function loadSideInfo(concept) {
    const prereq  = container.querySelector("#prereq-list");
    const related = container.querySelector("#related-list");
    prereq.innerHTML  = `<div class="skeleton" style="height:60px"></div>`;
    related.innerHTML = `<div class="skeleton" style="height:60px"></div>`;

    try {
      const p = await teachingApi.prerequisites(concept);
      prereq.innerHTML = (p.prerequisites || []).map(tier => `
        <div class="mb-2">
          <div class="badge-accent mb-1 d-inline-block">${escHtml(tier.tier || "")}</div>
          <div class="d-flex flex-wrap gap-1">
            ${(tier.concepts||[]).map(c => `<span class="badge-accent">${escHtml(c)}</span>`).join("")}
          </div>
        </div>`).join("") || `<p class="text-secondary" style="font-size:.82rem">None found.</p>`;
    } catch {
      prereq.innerHTML = `<p class="text-secondary" style="font-size:.82rem">Could not load.</p>`;
    }

    try {
      const r = await teachingApi.related(concept);
      related.innerHTML = (r.related || []).map(item =>
        `<div class="d-flex justify-content-between align-items-center mb-1" style="font-size:.82rem">
          <span>${escHtml(typeof item === "string" ? item : item.concept || "")}</span>
          ${item.relationship ? `<span class="text-secondary" style="font-size:.72rem">${escHtml(item.relationship)}</span>` : ""}
        </div>`
      ).join("") || `<p class="text-secondary" style="font-size:.82rem">None found.</p>`;
    } catch {
      related.innerHTML = `<p class="text-secondary" style="font-size:.82rem">Could not load.</p>`;
    }
  }
}
