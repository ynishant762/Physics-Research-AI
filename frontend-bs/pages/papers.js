/**
 * Papers Library page — list, search, filter, and detail view.
 */
import { papers as papersApi } from "../js/api.js";
import { escHtml }             from "../js/app.js";

export async function render(container, { projectId }) {
  container.innerHTML = `
<div class="d-flex flex-column gap-4">

  <!-- Toolbar -->
  <div class="d-flex gap-3 align-items-center flex-wrap">
    <div class="input-group" style="max-width:360px">
      <span class="input-group-text" style="background:var(--surface-2);border-color:var(--border);color:var(--text-secondary)">
        <i class="bi bi-search"></i>
      </span>
      <input type="text" class="form-control" id="paper-search" placeholder="Search title or abstract…">
    </div>
    <select class="form-select" id="paper-source" style="max-width:180px">
      <option value="">All sources</option>
      <option value="arxiv">arXiv</option>
      <option value="upload">Uploaded</option>
    </select>
    <div class="ms-auto d-flex gap-2">
      <button class="btn btn-sm btn-outline-primary" id="view-grid" title="Grid view"><i class="bi bi-grid"></i></button>
      <button class="btn btn-sm btn-outline-primary" id="view-list" title="List view"><i class="bi bi-list-ul"></i></button>
    </div>
  </div>

  <!-- Paper count -->
  <p class="text-secondary mb-0" id="paper-count" style="font-size:.83rem"></p>

  <!-- Paper list/grid -->
  <div id="papers-container"></div>

</div>

<!-- Paper detail modal -->
<div class="modal fade" id="paperModal" tabindex="-1">
  <div class="modal-dialog modal-lg modal-dialog-scrollable">
    <div class="modal-content">
      <div class="modal-header">
        <h5 class="modal-title" id="paper-modal-title" style="font-size:.95rem;line-height:1.4"></h5>
        <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
      </div>
      <div class="modal-body" id="paper-modal-body"></div>
    </div>
  </div>
</div>`;

  let allPapers  = [];
  let viewMode   = "grid";

  async function loadPapers() {
    const source = container.querySelector("#paper-source").value;
    container.querySelector("#papers-container").innerHTML =
      `<div class="row g-3">${skeletons(6)}</div>`;
    try {
      allPapers = await papersApi.list(projectId, source || undefined, 100);
      renderPapers(allPapers);
    } catch (err) {
      container.querySelector("#papers-container").innerHTML =
        `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  }

  function renderPapers(list) {
    const count = container.querySelector("#paper-count");
    count.textContent = `${list.length} paper${list.length !== 1 ? "s" : ""}`;

    if (!list.length) {
      container.querySelector("#papers-container").innerHTML = `
        <div class="empty-state">
          <div class="empty-icon"><i class="bi bi-journals"></i></div>
          <h5 class="serif">No papers yet</h5>
          <p>Upload papers or run a literature review to populate your library.</p>
          <a href="#upload" class="btn btn-sm btn-primary mt-2">Upload a paper</a>
        </div>`;
      return;
    }

    if (viewMode === "grid") {
      container.querySelector("#papers-container").innerHTML =
        `<div class="row g-3">${list.map(paperCard).join("")}</div>`;
    } else {
      container.querySelector("#papers-container").innerHTML =
        `<div class="d-flex flex-column gap-2">${list.map(paperRow).join("")}</div>`;
    }

    container.querySelectorAll("[data-paper-id]").forEach(el => {
      el.addEventListener("click", () => openPaper(el.dataset.paperId));
    });
  }

  function filterPapers() {
    const q = container.querySelector("#paper-search").value.toLowerCase();
    const filtered = q
      ? allPapers.filter(p =>
          (p.title || "").toLowerCase().includes(q) ||
          (p.abstract || "").toLowerCase().includes(q))
      : allPapers;
    renderPapers(filtered);
  }

  async function openPaper(id) {
    const modal = new bootstrap.Modal(document.getElementById("paperModal"));
    document.getElementById("paper-modal-body").innerHTML =
      `<div class="text-center py-4"><div class="spinner-border text-accent" style="width:1.5rem;height:1.5rem"></div></div>`;
    modal.show();
    try {
      const p = await papersApi.get(id);
      document.getElementById("paper-modal-title").textContent = p.title || "Paper";
      document.getElementById("paper-modal-body").innerHTML = `
        <div class="mb-3 d-flex gap-2 flex-wrap">
          ${p.year   ? `<span class="badge-accent">${p.year}</span>` : ""}
          ${p.source ? `<span class="badge-accent">${escHtml(p.source)}</span>` : ""}
          ${p.doi    ? `<a href="https://doi.org/${p.doi}" target="_blank" class="badge-accent text-decoration-none">DOI</a>` : ""}
          ${p.arxiv_id ? `<a href="https://arxiv.org/abs/${p.arxiv_id}" target="_blank" class="badge-accent text-decoration-none">arXiv</a>` : ""}
        </div>
        <p class="text-secondary" style="font-size:.82rem">${escHtml((p.authors || []).join(", "))}</p>
        <hr class="divider">
        <h6 style="font-size:.85rem;color:var(--text-secondary)">Abstract</h6>
        <p style="font-size:.88rem;line-height:1.7">${escHtml(p.abstract || "—")}</p>
        ${p.extracted_concepts?.length ? `
        <hr class="divider">
        <h6 style="font-size:.85rem;color:var(--text-secondary)">Extracted concepts</h6>
        <div class="d-flex flex-wrap gap-2">${p.extracted_concepts.map(c => `<span class="badge-accent">${escHtml(c)}</span>`).join("")}</div>
        ` : ""}`;
    } catch (err) {
      document.getElementById("paper-modal-body").innerHTML =
        `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  }

  // Events
  container.querySelector("#paper-search").addEventListener("input", filterPapers);
  container.querySelector("#paper-source").addEventListener("change", loadPapers);
  container.querySelector("#view-grid").addEventListener("click", () => { viewMode = "grid"; renderPapers(allPapers); });
  container.querySelector("#view-list").addEventListener("click", () => { viewMode = "list"; renderPapers(allPapers); });

  await loadPapers();
}

// ─── Templates ────────────────────────────────────────────────────────────────
function paperCard(p) {
  const year = p.year ? `<span class="badge-accent">${p.year}</span>` : "";
  const src  = p.source ? `<span class="badge-accent">${escHtml(p.source)}</span>` : "";
  return `
  <div class="col-md-6 col-xl-4">
    <div class="card card-hover h-100 p-3" data-paper-id="${p.id}" style="cursor:pointer">
      <div class="d-flex gap-2 mb-2">${year}${src}</div>
      <h6 style="font-size:.88rem;line-height:1.4" class="mb-1">${escHtml(p.title || "Untitled")}</h6>
      <p class="text-secondary mb-0" style="font-size:.75rem">${escHtml((p.authors || []).slice(0,3).join(", "))}${p.authors?.length > 3 ? " et al." : ""}</p>
      <p class="text-secondary mt-2 mb-0" style="font-size:.78rem;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden">
        ${escHtml(p.abstract || "")}
      </p>
    </div>
  </div>`;
}

function paperRow(p) {
  return `
  <div class="d-flex align-items-start gap-3 p-3 card card-hover" data-paper-id="${p.id}" style="cursor:pointer">
    <i class="bi bi-file-earmark-text text-accent mt-1" style="font-size:1.2rem;flex-shrink:0"></i>
    <div style="min-width:0">
      <h6 style="font-size:.88rem;margin:0 0 3px">${escHtml(p.title || "Untitled")}</h6>
      <span class="text-secondary" style="font-size:.75rem">${escHtml((p.authors || []).join(", "))} ${p.year ? `· ${p.year}` : ""}</span>
    </div>
    <span class="badge-accent ms-auto flex-shrink-0">${escHtml(p.source || "")}</span>
  </div>`;
}

function skeletons(n) {
  return Array.from({ length: n }, () =>
    `<div class="col-md-6 col-xl-4"><div class="skeleton" style="height:140px;border-radius:var(--radius)"></div></div>`
  ).join("");
}
