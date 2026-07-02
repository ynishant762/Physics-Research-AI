/**
 * Verification page — verify claims, derivations, and equations against literature.
 */
import { verification as verifyApi } from "../js/api.js";
import { escHtml }                    from "../js/app.js";

export function render(container) {
  container.innerHTML = `
<div class="row g-4">

  <!-- Input -->
  <div class="col-lg-5">
    <div class="card p-4">
      <h6 style="font-size:.88rem;margin-bottom:16px">What would you like to verify?</h6>

      <!-- Mode tabs -->
      <ul class="nav nav-tabs mb-3">
        <li class="nav-item"><button class="nav-link active" data-vtab="claim">Claim</button></li>
        <li class="nav-item"><button class="nav-link"        data-vtab="paper">Paper text</button></li>
        <li class="nav-item"><button class="nav-link"        data-vtab="consistency">Consistency</button></li>
      </ul>

      <!-- Claim tab -->
      <div id="vtab-claim">
        <label class="form-label">Claim or statement</label>
        <textarea class="form-control" id="claim-input" rows="4"
          placeholder="e.g. 'The speed of light in vacuum is 3×10⁸ m/s'"></textarea>
        <div class="mt-3">
          <label class="form-label" for="context-input">Context <span class="text-secondary">(optional)</span></label>
          <input type="text" class="form-control" id="context-input" placeholder="e.g. special relativity">
        </div>
      </div>

      <!-- Paper tab -->
      <div id="vtab-paper" style="display:none">
        <label class="form-label">Paper abstract or excerpt</label>
        <textarea class="form-control" id="paper-input" rows="6"
          placeholder="Paste text containing claims to verify…"></textarea>
        <div class="mt-3">
          <label class="form-label" for="paper-title">Paper title <span class="text-secondary">(optional)</span></label>
          <input type="text" class="form-control" id="paper-title" placeholder="e.g. Quantum supremacy…">
        </div>
      </div>

      <!-- Consistency tab -->
      <div id="vtab-consistency" style="display:none">
        <label class="form-label">Text to check for internal consistency</label>
        <textarea class="form-control" id="consistency-input" rows="6"
          placeholder="Paste a section of a paper or derivation…"></textarea>
      </div>

      <button class="btn btn-primary w-100 mt-4" id="btn-verify">
        <i class="bi bi-shield-check me-2"></i>Verify
      </button>
      <div id="verify-error" class="mt-3"></div>
    </div>
  </div>

  <!-- Result -->
  <div class="col-lg-7">
    <div id="verify-output">
      <div class="empty-state">
        <div class="empty-icon"><i class="bi bi-shield-check"></i></div>
        <h5 class="serif">Verification results</h5>
        <p>Enter a claim, paper excerpt, or derivation and press verify. The agent will cross-reference it against your literature.</p>
      </div>
    </div>
  </div>

</div>`;

  let activeTab = "claim";

  // Tab switching
  container.querySelectorAll("[data-vtab]").forEach(btn => {
    btn.addEventListener("click", () => {
      container.querySelectorAll("[data-vtab]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeTab = btn.dataset.vtab;
      container.querySelectorAll("[id^='vtab-']").forEach(p => p.style.display = "none");
      container.querySelector(`#vtab-${activeTab}`).style.display = "";
    });
  });

  const output = container.querySelector("#verify-output");
  const errEl  = container.querySelector("#verify-error");

  function setLoading() {
    errEl.innerHTML = "";
    output.innerHTML = `<div class="d-flex align-items-center gap-3 p-4">
      <div class="spinner-border text-accent" style="width:1.2rem;height:1.2rem"></div>
      <span class="text-secondary" style="font-size:.85rem">Verifying against literature…</span>
    </div>`;
  }
  function setError(msg) {
    errEl.innerHTML = `<div class="inline-error"><i class="bi bi-exclamation-triangle"></i>${escHtml(msg)}</div>`;
  }

  container.querySelector("#btn-verify").addEventListener("click", async () => {
    setLoading();
    try {
      let r;
      if (activeTab === "claim") {
        const claim   = container.querySelector("#claim-input").value.trim();
        const context = container.querySelector("#context-input").value.trim();
        if (!claim) { setError("Please enter a claim."); output.innerHTML = ""; return; }
        r = await verifyApi.claim(claim, context || "");
        renderClaimResult(r, claim);
      } else if (activeTab === "paper") {
        const text  = container.querySelector("#paper-input").value.trim();
        const title = container.querySelector("#paper-title").value.trim();
        if (!text) { setError("Please enter paper text."); output.innerHTML = ""; return; }
        r = await verifyApi.paper(text, title);
        renderPaperResult(r);
      } else {
        const text = container.querySelector("#consistency-input").value.trim();
        if (!text) { setError("Please enter text."); output.innerHTML = ""; return; }
        r = await verifyApi.consistency(text);
        renderConsistencyResult(r);
      }
    } catch (err) { setError(err.message); output.innerHTML = ""; }
  });

  function verdictBadge(verdict) {
    const map = {
      pass:      { cls: "badge-pass",      icon: "bi-check-circle-fill",   label: "Pass" },
      fail:      { cls: "badge-fail",      icon: "bi-x-circle-fill",       label: "Fail" },
      uncertain: { cls: "badge-uncertain", icon: "bi-question-circle-fill", label: "Uncertain" },
      supported: { cls: "badge-pass",      icon: "bi-check-circle-fill",   label: "Supported" },
      contradicted:{ cls: "badge-fail",   icon: "bi-x-circle-fill",       label: "Contradicted" },
    };
    const v = (verdict || "uncertain").toLowerCase();
    const d = map[v] || map.uncertain;
    return `<span class="${d.cls}" style="font-size:.85rem;padding:5px 12px;border-radius:20px;font-weight:500">
      <i class="bi ${d.icon} me-1"></i>${d.label}
    </span>`;
  }

  function renderClaimResult(r, claim) {
    output.innerHTML = `
      <div class="card p-4">
        <div class="d-flex align-items-start justify-content-between gap-3 mb-3">
          <p style="font-size:.88rem;font-style:italic;color:var(--text-secondary);margin:0">"${escHtml(claim)}"</p>
          ${verdictBadge(r.verdict)}
        </div>
        ${r.evidence_score != null ? `
        <div class="mb-3">
          <div class="d-flex justify-content-between mb-1" style="font-size:.78rem">
            <span class="text-secondary">Evidence score</span>
            <span>${Math.round((r.evidence_score || 0) * 100)}%</span>
          </div>
          <div class="progress" style="height:6px;background:var(--surface-2)">
            <div class="progress-bar" style="width:${Math.round((r.evidence_score||0)*100)}%;background:var(--accent)"></div>
          </div>
        </div>` : ""}
        ${r.consistency != null ? `
        <div class="mb-3">
          <div class="d-flex justify-content-between mb-1" style="font-size:.78rem">
            <span class="text-secondary">Internal consistency</span>
            <span>${Math.round((r.consistency || 0) * 100)}%</span>
          </div>
          <div class="progress" style="height:6px;background:var(--surface-2)">
            <div class="progress-bar" style="width:${Math.round((r.consistency||0)*100)}%;background:var(--success)"></div>
          </div>
        </div>` : ""}
        ${r.evidence?.length ? `
        <hr class="divider">
        <h6 style="font-size:.82rem;color:var(--text-secondary)">Supporting evidence</h6>
        <div class="d-flex flex-column gap-2 mt-2">
          ${r.evidence.map(e => `
          <div class="p-3" style="background:var(--surface-2);border-radius:var(--radius-sm);font-size:.82rem">
            ${escHtml(typeof e === "string" ? e : e.text || JSON.stringify(e))}
          </div>`).join("")}
        </div>` : ""}
      </div>`;
  }

  function renderPaperResult(r) {
    const claims = r.claims || r.verification_results || [];
    output.innerHTML = `
      <h6 style="font-size:.88rem;margin-bottom:12px">Verification report — ${claims.length} claim${claims.length !== 1 ? "s" : ""} checked</h6>
      <div class="d-flex flex-column gap-3">
        ${claims.map((c, i) => `
        <div class="card p-3">
          <div class="d-flex align-items-start justify-content-between gap-2 mb-2">
            <span style="font-size:.83rem;font-style:italic">"${escHtml(c.claim || `Claim ${i+1}`)}"</span>
            ${verdictBadge(c.verdict)}
          </div>
          ${c.evidence?.length ? `
          <p class="text-secondary mb-0" style="font-size:.78rem">${escHtml(c.evidence[0])}</p>` : ""}
        </div>`).join("")}
      </div>`;
  }

  function renderConsistencyResult(r) {
    const issues = r.issues || r.inconsistencies || [];
    const pass   = !issues.length;
    output.innerHTML = `
      <div class="card p-4">
        <div class="d-flex align-items-center gap-3 mb-3">
          ${verdictBadge(pass ? "pass" : "fail")}
          <span style="font-size:.85rem">${pass ? "No internal inconsistencies detected." : `${issues.length} inconsistenc${issues.length === 1 ? "y" : "ies"} found.`}</span>
        </div>
        ${issues.map(issue => `
        <div class="p-3 mt-2" style="background:rgba(240,85,85,.08);border-radius:var(--radius-sm);font-size:.83rem;border-left:3px solid var(--danger)">
          ${escHtml(typeof issue === "string" ? issue : issue.description || JSON.stringify(issue))}
        </div>`).join("")}
      </div>`;
  }
}
