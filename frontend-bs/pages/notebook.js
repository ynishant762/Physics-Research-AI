/**
 * Notebook page — persistent research notes, equations, observations.
 */
import { notebook as notebookApi } from "../js/api.js";
import { escHtml }                 from "../js/app.js";

let entries      = [];
let selectedId   = null;
let entryTypes   = [];

export async function render(container, { projectId }) {
  container.innerHTML = `
<div style="display:flex;gap:0;height:calc(100vh - 112px);overflow:hidden">

  <!-- Sidebar: entry list -->
  <div style="width:280px;flex-shrink:0;border-right:1px solid var(--border);display:flex;flex-direction:column">

    <!-- Toolbar -->
    <div style="padding:12px;border-bottom:1px solid var(--border);display:flex;gap:8px">
      <input type="text" class="form-control form-control-sm" id="nb-search" placeholder="Search notes…" style="flex:1">
      <button class="btn btn-sm btn-primary" id="btn-new-entry" title="New entry">
        <i class="bi bi-plus-lg"></i>
      </button>
    </div>

    <!-- Filter -->
    <div style="padding:8px 12px;border-bottom:1px solid var(--border)">
      <select class="form-select form-select-sm" id="nb-type-filter">
        <option value="">All types</option>
      </select>
    </div>

    <!-- List -->
    <div id="nb-list" style="flex:1;overflow-y:auto;padding:8px"></div>

  </div>

  <!-- Editor / viewer -->
  <div style="flex:1;display:flex;flex-direction:column;overflow:hidden">

    <div id="nb-editor" style="flex:1;overflow-y:auto;padding:24px">
      <div class="empty-state">
        <div class="empty-icon"><i class="bi bi-pencil-square"></i></div>
        <h5 class="serif">Your research notebook</h5>
        <p>Select an entry to view it, or press + to create a new note, equation, or observation.</p>
      </div>
    </div>

  </div>

</div>

<!-- New / Edit entry modal -->
<div class="modal fade" id="entryModal" tabindex="-1">
  <div class="modal-dialog modal-lg modal-dialog-centered">
    <div class="modal-content">
      <div class="modal-header">
        <h5 class="modal-title" id="entry-modal-title" style="font-size:.95rem">New entry</h5>
        <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
      </div>
      <div class="modal-body">
        <div class="row g-3">
          <div class="col-md-8">
            <label class="form-label">Title <span class="text-secondary">(optional)</span></label>
            <input type="text" class="form-control" id="entry-title" placeholder="e.g. Observation on wave function collapse">
          </div>
          <div class="col-md-4">
            <label class="form-label">Type</label>
            <select class="form-select" id="entry-type">
              <option value="note">Note</option>
              <option value="equation">Equation</option>
              <option value="hypothesis">Hypothesis</option>
              <option value="observation">Observation</option>
              <option value="todo">To-do</option>
            </select>
          </div>
          <div class="col-12">
            <label class="form-label">Content</label>
            <textarea class="form-control" id="entry-content" rows="8"
              placeholder="Your notes, equations (use LaTeX), or observations…"></textarea>
          </div>
          <div class="col-12">
            <label class="form-label">Tags <span class="text-secondary">(comma-separated)</span></label>
            <input type="text" class="form-control" id="entry-tags" placeholder="quantum, superconductivity, experiment">
          </div>
        </div>
        <div id="entry-error" class="mt-3"></div>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn btn-sm btn-outline-primary" data-bs-dismiss="modal">Cancel</button>
        <button type="button" class="btn btn-sm btn-primary" id="btn-save-entry">Save entry</button>
      </div>
    </div>
  </div>
</div>`;

  // Load entry types for filter
  try {
    const types = await notebookApi.types();
    entryTypes = types.types || types || [];
    const filter = container.querySelector("#nb-type-filter");
    filter.innerHTML = `<option value="">All types</option>` +
      entryTypes.map(t => `<option value="${escHtml(t)}">${escHtml(t)}</option>`).join("");
  } catch {}

  async function loadEntries(query, type) {
    const list = container.querySelector("#nb-list");
    list.innerHTML = `<div class="skeleton mb-2" style="height:52px"></div>`.repeat(4);
    try {
      const data = await notebookApi.list(projectId, query, type, 100);
      entries = data.entries || data || [];
      renderList();
    } catch (err) {
      list.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
    }
  }

  function renderList() {
    const list = container.querySelector("#nb-list");
    if (!entries.length) {
      list.innerHTML = `<p class="text-secondary text-center" style="font-size:.8rem;padding:16px">No entries found.</p>`;
      return;
    }
    list.innerHTML = entries.map(e => `
      <div class="p-2 mb-1 card-hover" data-entry-id="${e.id}"
        style="border-radius:var(--radius-sm);cursor:pointer;padding:10px!important;${selectedId===e.id?'background:var(--accent-dim);':''}">
        <div class="d-flex align-items-center gap-2">
          <i class="bi ${typeIcon(e.entry_type)} text-accent" style="font-size:.85rem;flex-shrink:0"></i>
          <span style="font-size:.83rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:${selectedId===e.id?'600':'400'}">
            ${escHtml(e.title || e.content?.slice(0,40) || "Untitled")}
          </span>
        </div>
        <div class="d-flex gap-2 mt-1">
          <span class="text-secondary" style="font-size:.7rem">${formatDate(e.created_at)}</span>
          ${(e.tags || []).slice(0,2).map(t => `<span class="badge-accent" style="font-size:.66rem;padding:1px 6px">${escHtml(t)}</span>`).join("")}
        </div>
      </div>`).join("");

    list.querySelectorAll("[data-entry-id]").forEach(el => {
      el.addEventListener("click", () => viewEntry(el.dataset.entryId));
    });
  }

  function viewEntry(id) {
    selectedId = id;
    renderList(); // update highlight
    const entry = entries.find(e => String(e.id) === String(id));
    if (!entry) return;
    const editor = container.querySelector("#nb-editor");
    editor.innerHTML = `
      <div class="d-flex align-items-start justify-content-between mb-4">
        <div>
          <h5 style="font-size:1.05rem;margin:0 0 4px">${escHtml(entry.title || "Untitled")}</h5>
          <div class="d-flex gap-2 flex-wrap">
            <span class="badge-accent" style="font-size:.72rem">${escHtml(entry.entry_type || "note")}</span>
            <span class="text-secondary" style="font-size:.75rem">${formatDate(entry.created_at)}</span>
            ${(entry.tags || []).map(t => `<span class="badge-accent" style="font-size:.7rem">${escHtml(t)}</span>`).join("")}
          </div>
        </div>
        <div class="d-flex gap-2">
          <button class="btn btn-sm btn-outline-primary" id="btn-edit-entry">
            <i class="bi bi-pencil me-1"></i>Edit
          </button>
          <button class="btn btn-sm" style="color:var(--danger);border:1px solid var(--danger);border-radius:var(--radius-sm)" id="btn-delete-entry">
            <i class="bi bi-trash"></i>
          </button>
        </div>
      </div>
      <hr class="divider">
      <div style="white-space:pre-wrap;font-size:.9rem;line-height:1.8;color:var(--text-primary)">${escHtml(entry.content || "")}</div>`;

    editor.querySelector("#btn-edit-entry").addEventListener("click", () => openEntryModal(entry));
    editor.querySelector("#btn-delete-entry").addEventListener("click", () => deleteEntry(id));
  }

  async function deleteEntry(id) {
    if (!confirm("Delete this entry?")) return;
    try {
      await notebookApi.delete(id);
      selectedId = null;
      container.querySelector("#nb-editor").innerHTML = `<div class="empty-state">
        <div class="empty-icon"><i class="bi bi-pencil-square"></i></div>
        <h5 class="serif">Entry deleted</h5>
        <p>Select another entry or create a new one.</p>
      </div>`;
      await loadEntries();
    } catch (err) {
      alert(err.message);
    }
  }

  function openEntryModal(existing = null) {
    const modal = new bootstrap.Modal(document.getElementById("entryModal"));
    document.getElementById("entry-modal-title").textContent = existing ? "Edit entry" : "New entry";
    document.getElementById("entry-title").value   = existing?.title   || "";
    document.getElementById("entry-type").value    = existing?.entry_type || "note";
    document.getElementById("entry-content").value = existing?.content || "";
    document.getElementById("entry-tags").value    = (existing?.tags || []).join(", ");
    document.getElementById("entry-error").innerHTML = "";
    modal.show();

    document.getElementById("btn-save-entry").onclick = async () => {
      const title   = document.getElementById("entry-title").value.trim();
      const type    = document.getElementById("entry-type").value;
      const content = document.getElementById("entry-content").value.trim();
      const tags    = document.getElementById("entry-tags").value.split(",").map(t => t.trim()).filter(Boolean);
      if (!content) { document.getElementById("entry-error").innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>Content is required.</div>`; return; }

      try {
        if (existing) {
          await notebookApi.update(existing.id, { content, tags });
        } else {
          await notebookApi.create({ title, entry_type: type, content, project_id: projectId, tags });
        }
        modal.hide();
        await loadEntries();
        if (selectedId) viewEntry(selectedId);
      } catch (err) {
        document.getElementById("entry-error").innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(err.message)}</div>`;
      }
    };
  }

  container.querySelector("#btn-new-entry").addEventListener("click", () => openEntryModal());
  container.querySelector("#nb-search").addEventListener("input", e => loadEntries(e.target.value, container.querySelector("#nb-type-filter").value));
  container.querySelector("#nb-type-filter").addEventListener("change", e => loadEntries(container.querySelector("#nb-search").value, e.target.value));

  await loadEntries();
}

function typeIcon(type) {
  const map = { note:"bi-sticky", equation:"bi-calculator", hypothesis:"bi-lightbulb", observation:"bi-eye", todo:"bi-check2-square" };
  return map[type] || "bi-file-text";
}

function formatDate(iso) {
  if (!iso) return "";
  return new Date(iso).toLocaleDateString(undefined, { month:"short", day:"numeric", year:"numeric" });
}
