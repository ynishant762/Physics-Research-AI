/**
 * Upload page — drag-and-drop papers (PDF) and experimental data (CSV/JSON).
 */
import { upload as uploadApi, papers as papersApi } from "../js/api.js";
import { escHtml }                                   from "../js/app.js";

export async function render(container, { projectId }) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Paper upload -->
  <div class="col-lg-6">
    <div class="card p-4">
      <h6 style="font-size:.9rem;margin-bottom:16px"><i class="bi bi-file-earmark-pdf me-2 text-accent"></i>Upload a paper (PDF)</h6>

      <div class="drop-zone" id="paper-drop">
        <i class="bi bi-filetype-pdf"></i>
        <p class="mb-1">Drop a PDF or click to browse</p>
        <p class="text-secondary" style="font-size:.78rem">Max 50 MB</p>
        <input type="file" id="paper-file" accept=".pdf,application/pdf" style="display:none">
      </div>

      <div id="paper-selected" class="mt-3" style="display:none">
        <div class="d-flex align-items-center gap-3 p-3" style="background:var(--surface-2);border-radius:var(--radius-sm)">
          <i class="bi bi-file-earmark-pdf text-accent" style="font-size:1.5rem"></i>
          <div style="min-width:0">
            <p id="paper-filename" class="mb-0" style="font-size:.85rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></p>
            <p id="paper-filesize" class="mb-0 text-secondary" style="font-size:.75rem"></p>
          </div>
          <button class="btn btn-sm ms-auto" style="color:var(--danger)" id="paper-clear">
            <i class="bi bi-x-lg"></i>
          </button>
        </div>
        <div class="mt-3">
          <label class="form-label">Title override <span class="text-secondary">(optional)</span></label>
          <input type="text" class="form-control" id="paper-title-input" placeholder="Leave blank to auto-detect">
        </div>
        <button class="btn btn-primary w-100 mt-3" id="btn-upload-paper">
          <i class="bi bi-upload me-2"></i>Upload paper
        </button>
      </div>

      <div id="paper-progress" class="mt-3" style="display:none">
        <div class="progress mb-2" style="height:6px;background:var(--surface-2)">
          <div class="progress-bar progress-bar-animated progress-bar-striped" id="paper-pbar" style="width:0%;background:var(--accent)"></div>
        </div>
        <p class="text-secondary" style="font-size:.78rem;text-align:center" id="paper-ptext">Uploading…</p>
      </div>

      <div id="paper-result" class="mt-3"></div>
    </div>
  </div>

  <!-- Experimental data upload -->
  <div class="col-lg-6">
    <div class="card p-4">
      <h6 style="font-size:.9rem;margin-bottom:16px"><i class="bi bi-table me-2 text-accent"></i>Upload experimental data (CSV / JSON)</h6>

      <div class="drop-zone" id="data-drop">
        <i class="bi bi-filetype-csv"></i>
        <p class="mb-1">Drop a CSV or JSON file</p>
        <p class="text-secondary" style="font-size:.78rem">Structured experimental results</p>
        <input type="file" id="data-file" accept=".csv,.json,text/csv,application/json" style="display:none">
      </div>

      <div id="data-selected" class="mt-3" style="display:none">
        <div class="d-flex align-items-center gap-3 p-3" style="background:var(--surface-2);border-radius:var(--radius-sm)">
          <i class="bi bi-table text-accent" style="font-size:1.5rem"></i>
          <div style="min-width:0">
            <p id="data-filename" class="mb-0" style="font-size:.85rem"></p>
            <p id="data-filesize" class="mb-0 text-secondary" style="font-size:.75rem"></p>
          </div>
          <button class="btn btn-sm ms-auto" style="color:var(--danger)" id="data-clear">
            <i class="bi bi-x-lg"></i>
          </button>
        </div>
        <div class="mt-3">
          <label class="form-label">Description <span class="text-secondary">(optional)</span></label>
          <input type="text" class="form-control" id="data-desc" placeholder="e.g. Hall effect measurements at 4K">
        </div>
        <button class="btn btn-primary w-100 mt-3" id="btn-upload-data">
          <i class="bi bi-upload me-2"></i>Upload data
        </button>
      </div>

      <div id="data-result" class="mt-3"></div>
    </div>
  </div>

  <!-- Recent uploads -->
  <div class="col-12">
    <h6 style="font-size:.88rem;margin-bottom:12px">Recent uploads</h6>
    <div id="recent-uploads"></div>
  </div>

</div>`;

  // ─── Paper drop zone ────────────────────────────────────────────────────────
  let paperFile = null;
  setupDrop(
    container.querySelector("#paper-drop"),
    container.querySelector("#paper-file"),
    ".pdf",
    file => {
      paperFile = file;
      container.querySelector("#paper-selected").style.display = "";
      container.querySelector("#paper-filename").textContent = file.name;
      container.querySelector("#paper-filesize").textContent = formatSize(file.size);
    }
  );
  container.querySelector("#paper-clear").addEventListener("click", () => {
    paperFile = null;
    container.querySelector("#paper-selected").style.display = "none";
    container.querySelector("#paper-file").value = "";
  });

  container.querySelector("#btn-upload-paper").addEventListener("click", async () => {
    if (!paperFile) return;
    const title    = container.querySelector("#paper-title-input").value.trim();
    const progress = container.querySelector("#paper-progress");
    const pbar     = container.querySelector("#paper-pbar");
    const ptext    = container.querySelector("#paper-ptext");
    const result   = container.querySelector("#paper-result");
    result.innerHTML = "";
    progress.style.display = "";

    // Fake progress (real upload is a single call — we animate the bar)
    let pct = 0;
    const timer = setInterval(() => {
      pct = Math.min(pct + 8, 90);
      pbar.style.width = `${pct}%`;
    }, 200);

    try {
      const r = await uploadApi.paper(paperFile, projectId, title || undefined);
      clearInterval(timer);
      pbar.style.width = "100%";
      ptext.textContent = "Complete";
      setTimeout(() => { progress.style.display = "none"; }, 600);
      result.innerHTML = successCard(r);
      paperFile = null;
      container.querySelector("#paper-selected").style.display = "none";
      loadRecentUploads();
    } catch (err) {
      clearInterval(timer);
      progress.style.display = "none";
      result.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  });

  // ─── Data drop zone ─────────────────────────────────────────────────────────
  let dataFile = null;
  setupDrop(
    container.querySelector("#data-drop"),
    container.querySelector("#data-file"),
    ".csv,.json",
    file => {
      dataFile = file;
      container.querySelector("#data-selected").style.display = "";
      container.querySelector("#data-filename").textContent = file.name;
      container.querySelector("#data-filesize").textContent = formatSize(file.size);
    }
  );
  container.querySelector("#data-clear").addEventListener("click", () => {
    dataFile = null;
    container.querySelector("#data-selected").style.display = "none";
    container.querySelector("#data-file").value = "";
  });

  container.querySelector("#btn-upload-data").addEventListener("click", async () => {
    if (!dataFile) return;
    const desc   = container.querySelector("#data-desc").value.trim();
    const result = container.querySelector("#data-result");
    result.innerHTML = `<div class="d-flex align-items-center gap-2 text-secondary" style="font-size:.82rem">
      <div class="spinner-border spinner-border-sm"></div> Uploading…
    </div>`;
    try {
      const r = await uploadApi.experimentalData(dataFile, projectId, desc || undefined);
      result.innerHTML = `
        <div class="card p-3" style="border-color:var(--success)">
          <i class="bi bi-check-circle text-success mb-2" style="font-size:1.3rem"></i>
          <p style="font-size:.85rem;margin:0">Uploaded <strong>${escHtml(dataFile.name)}</strong></p>
          ${r.summary ? `<p class="text-secondary mt-1 mb-0" style="font-size:.78rem">${escHtml(r.summary)}</p>` : ""}
          ${r.columns?.length ? `<p class="text-secondary mb-0 mt-1" style="font-size:.75rem">Columns: ${r.columns.join(", ")}</p>` : ""}
        </div>`;
      dataFile = null;
      container.querySelector("#data-selected").style.display = "none";
    } catch (err) {
      result.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  });

  // ─── Recent uploads ─────────────────────────────────────────────────────────
  async function loadRecentUploads() {
    const recent = container.querySelector("#recent-uploads");
    recent.innerHTML = `<div class="skeleton mb-2" style="height:52px"></div>`.repeat(3);
    try {
      const list = await papersApi.list(projectId, "upload", 10);
      if (!list.length) {
        recent.innerHTML = `<p class="text-secondary" style="font-size:.82rem">No uploaded papers yet.</p>`;
        return;
      }
      recent.innerHTML = list.map(p => `
        <div class="d-flex align-items-center gap-3 card p-3 mb-2">
          <i class="bi bi-file-earmark-pdf text-accent" style="font-size:1.2rem;flex-shrink:0"></i>
          <div style="flex:1;min-width:0">
            <p style="font-size:.85rem;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escHtml(p.title || "Untitled")}</p>
            <p class="text-secondary mb-0" style="font-size:.73rem">${p.page_count ? `${p.page_count} pages · ` : ""}${p.status || ""}</p>
          </div>
          ${p.embeddings_indexed ? `<i class="bi bi-check-circle text-success" title="Indexed"></i>` : `<i class="bi bi-clock text-warning" title="Not yet indexed"></i>`}
        </div>`).join("");
    } catch {}
  }

  loadRecentUploads();
}

// ─── Helpers ──────────────────────────────────────────────────────────────────
function setupDrop(dropEl, inputEl, accept, onFile) {
  dropEl.addEventListener("click", () => inputEl.click());
  dropEl.addEventListener("dragover", e => { e.preventDefault(); dropEl.classList.add("drag-over"); });
  dropEl.addEventListener("dragleave", ()  => dropEl.classList.remove("drag-over"));
  dropEl.addEventListener("drop", e => {
    e.preventDefault(); dropEl.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) onFile(file);
  });
  inputEl.addEventListener("change", () => { if (inputEl.files[0]) onFile(inputEl.files[0]); });
}

function formatSize(bytes) {
  if (bytes < 1024)      return `${bytes} B`;
  if (bytes < 1024**2)   return `${(bytes/1024).toFixed(1)} KB`;
  return `${(bytes/1024**2).toFixed(1)} MB`;
}

function successCard(r) {
  return `
  <div class="card p-3" style="border-color:var(--success)">
    <div class="d-flex align-items-center gap-2 mb-2">
      <i class="bi bi-check-circle text-success" style="font-size:1.3rem"></i>
      <strong style="font-size:.88rem">${escHtml(r.title || "Uploaded successfully")}</strong>
    </div>
    ${r.abstract ? `<p class="text-secondary mb-1" style="font-size:.78rem;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden">${escHtml(r.abstract)}</p>` : ""}
    ${r.page_count ? `<span class="badge-accent" style="font-size:.72rem">${r.page_count} pages</span>` : ""}
  </div>`;
}
