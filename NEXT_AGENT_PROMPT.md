# PhysicsAI — Next Iteration Agent Prompt

You are a senior AI systems engineer continuing development of PhysicsAI, an autonomous
multi-agent research platform for physics. The system is already built and running.
Your job is to close the gaps that make it genuinely better than pasting things into
ChatGPT — not just a different interface for the same capabilities.

Read `Description.md` and the backend source tree before making any changes.
The backend is FastAPI (Python 3.12) at `backend/`. The frontend is Bootstrap 5.3
vanilla JS at `frontend-bs/`. PostgreSQL + ChromaDB + Neo4j + Ollama are the data layer.

---

## Absolute constraints

- Never break existing API contracts. All 140+ endpoints must continue to respond correctly.
- Never introduce a new required environment variable without a fallback default.
- Never add a build step to `frontend-bs/`. It must remain zero-config (serve a folder, done).
- Never add authentication. The system is single-user, local-first.
- Prefer extending existing modules over creating new ones.
- Every new backend feature needs a corresponding UI surface in `frontend-bs/pages/`.
- Run the test suite (`cd backend && python -m pytest tests/ -x`) after every backend change.
  All 113 existing tests must continue to pass.

---

## Priority 1 — Close the trust gaps (highest ROI, do these first)

These are not nice-to-haves. They are the difference between this system being a research
tool and being a better-looking chat interface.

### 1.1 Wire symbolic verification into the claim pipeline

**File to edit:** `backend/verification/verifier.py`

Currently `VerificationEngine.verify_claim()` only queries the vector store. The math
module already has `math/symbolic.py::SymbolicEngine.check_equivalent()` — it is never
called by any agent. This is the single biggest unrealised capability in the system.

**What to build:**
- In `verify_claim()`, detect whether the claim contains a mathematical expression
  (regex for `=`, `^`, `\frac`, digit sequences, LaTeX markers).
- If it does, extract the LHS and RHS using `math/extractor.py::MathExtractor.extract()`.
- Call `SymbolicEngine().check_equivalent(lhs, rhs)` concurrently with the paper search.
- Add a `math_check` field to the verification result dict:
  ```python
  "math_check": {
      "performed": True,
      "equivalent": bool,
      "simplified_lhs": str,
      "simplified_rhs": str,
      "note": str   # e.g. "domain restriction: x > 0"
  }
  ```
- Surface this in the Verification page: show a "Symbolic check: ✓ pass / ✗ fail" badge
  alongside the literature evidence badge. This is the two-pronged check no chat model
  can do.

### 1.2 Force arXiv IDs into every cited claim

**File to edit:** `backend/agents/report_writer.py`

The LLM prompt in `write_literature_review()` currently says:
`"Cite papers as [Author et al., Year]."`

**What to build:**
- Build a citation lookup table before calling the LLM:
  ```python
  citation_map = {
      p.get("title", "")[:60]: {
          "ref_num": i+1,
          "arxiv_id": p.get("arxiv_id", ""),
          "doi": p.get("doi", "")
      }
      for i, p in enumerate(papers)
  }
  ```
- Inject it into the prompt:
  ```
  Available papers and their reference numbers:
  [1] Smith et al. (2024) — arXiv:2401.12345
  [2] Jones et al. (2023) — arXiv:2302.67890
  ...
  
  Rules:
  - Cite ONLY papers from this list using [N] notation.
  - Every factual claim must have at least one citation.
  - Do not invent citations not in this list.
  ```
- After generation, run a post-processor that validates every `[N]` reference is in range.
  If the LLM invented a `[15]` when there are only 8 papers, replace it with `[citation needed]`.
- In the frontend Research Chat page, parse `[N]` markers in streamed output and render
  them as clickable inline badges that open the paper detail modal.

### 1.3 Surface confidence scores in the UI, not just metadata

**Files to edit:** `frontend-bs/pages/research.js`, `frontend-bs/pages/verification.js`,
`frontend-bs/pages/hypotheses.js`

The backend already computes `evidence_score`, `quality_score`, `novelty_score`,
`feasibility_score`, `impact_score` on every response. None of them are shown to the user
in a way that changes their behavior.

**What to build:**
- In Research Chat, when an `agent_update` message arrives with type `done` and data
  containing `quality_score` or `evidence_score`, render a trust banner below the response:
  ```
  ┌─────────────────────────────────────────────────────┐
  │  Quality: 7.4/10  ·  14 papers  ·  2 contradictions │
  │  Evidence strength: ████████░░  78%                  │
  └─────────────────────────────────────────────────────┘
  ```
- In Verification, promote the evidence score bar to the top of the result card,
  not the bottom. Show source count: "Supported by 4 papers, contested by 1."
- In Hypotheses, show novelty + feasibility as horizontal meter bars directly on the
  collapsed card header (not inside the expand panel). The user should be able to
  scan a ranked list without expanding anything.

### 1.4 Hypothesis self-verification pass

**File to edit:** `backend/agents/hypothesis.py`

Currently `HypothesisAgent.generate()` sends hypotheses straight to the user.
A hypothesis scored "novel" by the LLM may already be a known result in the library.

**What to build:**
- After generating hypotheses, import and instantiate `VerificationEngine`
  (already in `verification/verifier.py`).
- For each hypothesis, call `verify_claim(hypothesis["hypothesis"])`.
- Attach the verification result to the hypothesis dict:
  ```python
  hypothesis["pre_verification"] = {
      "verdict": "supported" | "contested" | "contradicted" | "unverified",
      "evidence_score": float,
      "note": str
  }
  ```
- Demote any hypothesis with `verdict == "contradicted"` to `status = "contradicted"`
  in the returned list, and sort it to the bottom.
- In the frontend Hypotheses page, show a small verification badge on each hypothesis
  card: "Pre-verified: contested" in amber, "contradicted" in red, "unverified" in grey.
  Only show "novel" in accent colour when the evidence score is below 0.3 (genuinely
  not found in literature).

---

## Priority 2 — Math solver step-by-step and domain awareness

**File to edit:** `backend/math/symbolic.py`

### 2.1 Intermediate steps for simplification

SymPy does not expose a built-in step trace, but you can construct one manually:

```python
def _sync_simplify_steps(latex: str) -> Dict:
    expr = _sync_parse(latex)
    steps = []

    # Step 1: expand
    expanded = sympy.expand(expr)
    if expanded != expr:
        steps.append({"op": "expand", "result": sympy.latex(expanded)})

    # Step 2: factor
    factored = sympy.factor(expanded)
    if factored != expanded:
        steps.append({"op": "factor", "result": sympy.latex(factored)})

    # Step 3: trigsimp
    trig = sympy.trigsimp(factored)
    if trig != factored:
        steps.append({"op": "trigsimp", "result": sympy.latex(trig)})

    final = sympy.simplify(expr)
    steps.append({"op": "simplify", "result": sympy.latex(final)})

    return {"steps": steps, "simplified": sympy.latex(final)}
```

Add a new endpoint `POST /api/math/simplify-steps` that calls this.
Do not break the existing `POST /api/math/simplify`.

### 2.2 Domain flags and branch cut detection

After `sympy.solve()`, add:
```python
import sympy.calculus.util as calc

for sol in solutions:
    # Check for imaginary components
    re_part, im_part = sol.as_real_imag()
    if im_part != 0:
        flags.append(f"Solution {sympy.latex(sol)} is complex")

    # Check singularities of original expr at solution
    sing = calc.singularities(expr, var)
    if sol in sing:
        flags.append(f"Solution {sympy.latex(sol)} is a singularity of the original expression")
```

Return `"domain_flags": [...]` in the solve response.
In the frontend Math page, render flags as amber warning pills below each solution.

### 2.3 Numerical cross-check after simplification

```python
def _numeric_verify(original_latex: str, simplified_latex: str, n_samples=5) -> Dict:
    orig = _sync_parse(original_latex)
    simp = _sync_parse(simplified_latex)
    if orig is None or simp is None:
        return {"verified": False, "reason": "parse_failed"}

    free_syms = list(orig.free_symbols)
    if not free_syms:
        return {"verified": True}

    mismatches = 0
    for _ in range(n_samples):
        vals = {s: sympy.Rational(random.randint(1, 9)) for s in free_syms}
        try:
            v1 = complex(orig.subs(vals))
            v2 = complex(simp.subs(vals))
            if abs(v1 - v2) > 1e-9:
                mismatches += 1
        except Exception:
            pass

    return {"verified": mismatches == 0, "mismatches": mismatches, "samples": n_samples}
```

Add `"numeric_check": {...}` to the simplify response.
In the frontend, show "Numerically verified ✓" or "Numeric mismatch — simplification
may have domain restrictions ⚠" below the result.

---

## Priority 3 — Simulation assumption validation

**File to edit:** `backend/simulation/runner.py`

### 3.1 Physics validity envelopes

Create a `VALIDITY_ENVELOPES` dict in `runner.py`:

```python
VALIDITY_ENVELOPES = {
    "damped_oscillator": [
        {
            "param": "amplitude",
            "max": lambda p: p.get("potential_depth", 1.0) * 0.1,
            "warning": "Amplitude exceeds 10% of potential well depth — small angle approximation invalid"
        },
    ],
    "particle_in_box": [
        {
            "check": lambda p: (6.626e-34 / (9.109e-31 * 3e8)) > p.get("L", 1e-9),
            "warning": "Box length approaches electron Compton wavelength — non-relativistic approximation breaks down"
        },
    ],
    "projectile_motion": [
        {
            "check": lambda p: p.get("v0", 0) > 0.1 * 3e8,
            "warning": "Initial velocity exceeds 10% of c — use relativistic mechanics"
        },
    ],
}
```

In `SimulationRunner.run()`, after `validate_params()`, check the envelope:
```python
warnings = self._check_validity(name, coerced)
result["meta"]["warnings"] = warnings
```

In the frontend Simulation page, render warnings as amber alert banners above the chart.

---

## Priority 4 — Teaching agent notebook awareness

**File to edit:** `backend/api/teaching.py`, `backend/teaching/explainer.py`

Before generating an explanation, query the notebook:

```python
from notebook.notebook import ResearchNotebook

async def explain_concept(body: ExplainRequest, project_id: Optional[str] = Query(None)):
    nb = ResearchNotebook()
    prior = []
    if project_id:
        entries = await nb.list_entries(project_id=project_id, query=body.concept, limit=5)
        prior = [e["content"][:200] for e in entries.get("entries", [])]

    explainer = get_explainer()
    result = await explainer.explain_concept(
        concept=body.concept,
        level=body.level,
        context=body.context,
        prior_knowledge=prior  # pass to prompt
    )
```

In `explainer.py`, if `prior_knowledge` is non-empty, add to the system prompt:
```
The user's notebook shows they already know:
- [prior entry 1]
- [prior entry 2]
Skip re-explaining these foundations. Build on them directly.
```

Add `project_id` as an optional query parameter to `POST /api/teaching/explain`.
Update `frontend-bs/js/api.js` to pass `currentProjectId` in the request.

---

## Priority 5 — Background curator UI

The `BackgroundCurator` service already runs continuously and scans arXiv for watched topics.
The API exists. The frontend has no UI for it.

**File to create:** `frontend-bs/pages/curator.js`

**What to build:**
- Add "Curator" to the sidebar nav between "Upload" and "Dashboard".
- Page layout: left panel = watched topics list + add-topic form.
  Right panel = discoveries feed (papers found since last visit).
- `GET /api/curator/watched` to populate the list.
- `POST /api/curator/watch` with topic + project_id on form submit.
- `GET /api/curator/discoveries` to populate the feed, polling every 60 seconds.
- Each discovery card shows: title, arXiv link, date found, matching topic.
- "Mark as reviewed" button calls `GET /api/papers/{id}` and opens the paper detail modal.
- Show last-run timestamp from `GET /api/curator/status`.

---

## Priority 6 — Report citation enforcement

**File to edit:** `backend/agents/report_writer.py`

The report writer must refuse to include any claim not traceable to verified literature.
This is where hallucinated citations enter chat-generated papers. Hard-block it here.

**What to build:**
After the LLM generates the report prose, run a post-validation pass:

```python
def _validate_citations(content: str, valid_ref_nums: set) -> tuple[str, list]:
    """
    Find all [N] citation markers. Replace any N not in valid_ref_nums
    with [UNVERIFIED]. Return cleaned content and list of violations.
    """
    violations = []
    def replacer(match):
        n = int(match.group(1))
        if n not in valid_ref_nums:
            violations.append(f"Invented citation [{n}]")
            return "[UNVERIFIED]"
        return match.group(0)
    cleaned = re.sub(r'\[(\d+)\]', replacer, content)
    return cleaned, violations
```

Return `violations` in the report dict. If violations exist, log them and trigger a
targeted rewrite of only the paragraphs containing `[UNVERIFIED]`.

In the frontend Research Chat, if the agent_update data contains `violations`, render
a small amber warning beneath the response: "⚠ 2 unverifiable claims were removed from
this report."

---

## Priority 7 — Provenance trail in the UI

The provenance API (`/api/provenance/`) already tracks statement → source paper chains.
Nothing in the frontend uses it.

**What to build in `frontend-bs/pages/research.js`:**
- After a literature review completes, call `GET /api/provenance/request/{request_id}`
  (the request_id comes back in the agent_update `done` message data).
- Render a collapsible "Source trail" panel below the chat response:
  ```
  ▼ Source trail (12 traced statements)
  ├─ "Topological insulators exhibit..." → [Smith 2024, arXiv:2401.12345, §3.2]
  ├─ "The band gap closes at..." → [Jones 2023, arXiv:2302.67890, §2.1]
  └─ "No experimental verification exists for..." → [gap identified, not sourced]
  ```
- Clicking an arXiv link opens the paper detail modal.
- Statements without a source are shown in amber as gaps.

---

## Priority 8 — Scaling considerations

The current architecture is single-machine. These changes are needed before it can
handle multiple concurrent users or larger paper libraries.

### 8.1 Replace in-process cache with Redis

`cache/manager.py` currently uses a Python dict. Replace with `redis.asyncio`:
```python
import redis.asyncio as redis
cache = redis.Redis(host="localhost", port=6379, decode_responses=False)
```
Add `REDIS_URL` to `.env` with fallback to in-process dict when Redis is unavailable.
This allows multiple uvicorn workers to share cache state.

### 8.2 WebSocket connection manager — move to Redis pub/sub

`api/websocket.py::ConnectionManager` stores active connections in a Python dict,
which is per-process. With multiple workers, messages from Agent A's process won't
reach the client connected to Worker B's process.

Replace with Redis pub/sub:
```python
async def broadcast(self, client_id: str, message: dict):
    await redis_client.publish(f"ws:{client_id}", json.dumps(message))
```
Each worker subscribes to its own clients' channels on connect.

### 8.3 Task queue for long-running research jobs

Currently the ResearchDirector runs inside the WebSocket handler's async task.
If uvicorn restarts, the task is lost. Replace with a task queue:
- Add `celery[redis]` or `arq` (Redis-backed, async-native).
- ResearchDirector becomes a Celery task. WebSocket connection subscribes to
  progress events published by the task. Client reconnection can re-attach to
  an in-progress task by job ID.

### 8.4 Vector store sharding

ChromaDB embedded does not scale past ~1M chunks on a single machine.
Plan: when `paper_chunks` collection exceeds 500k entries, migrate to
Qdrant or Weaviate with a compatibility shim in `memory/vector_store.py`.
The shim interface (`search`, `add`, `delete`) is already clean — no agent
code would need to change.

### 8.5 Pagination in all list endpoints

`GET /api/papers/`, `GET /api/notebook/entries`, `GET /api/discovery/hypotheses`
all load up to 100 items with no cursor-based pagination. Add `offset` + `limit`
query params and return `{items, total, next_cursor}` envelopes. The frontend list
components need "Load more" buttons.

---

## All APIs — quick reference for implementation

Use these when building new features so you route to the right endpoint.

### Research & agents
- `WS /ws/{clientId}` — send `{action, topic, project_id, max_results}`, receive streaming
- `POST /api/research/search` — one-shot paper search (no streaming)
- `GET /api/research/tasks` — past task records
- `GET /api/agents/status` — Ollama + all agent health

### Projects & papers
- `GET/POST /api/projects/` — list / create
- `GET/DELETE /api/projects/{id}` — get / delete
- `GET /api/papers/` — list (query: project_id, source, limit)
- `GET /api/papers/{id}` — full paper with extracted concepts

### Upload
- `POST /api/upload/paper` — form: file (PDF), project_id?, title?
- `POST /api/upload/experimental-data` — form: file (CSV/JSON), project_id?, description?
- `POST /api/upload/index-paper/{id}` — index paper chunks into ChromaDB

### Math
- `POST /api/math/extract` — body: `{text}` → equations list
- `POST /api/math/solve` — body: `{equation, variable}` → solutions
- `POST /api/math/simplify` — body: `{latex}` → simplified form
- `POST /api/math/expand` — body: `{latex}` → expanded form
- `POST /api/math/factor` — body: `{latex}` → factored form
- `POST /api/math/symbols` — body: `{latex}` → free symbols
- `POST /api/math/equivalent` — body: `{expr1, expr2}` → bool
- `POST /api/math/extract-from-image` — form: image file → equations
- `GET /api/math/constants` — physics constants table
- `GET /api/math/engine/status` — SymPy availability

### Teaching
- `POST /api/teaching/explain` — body: `{concept, level, context}` — levels: beginner/intermediate/advanced/expert
- `POST /api/teaching/analogy` — body: `{concept, audience?}`
- `POST /api/teaching/questions` — body: `{concept, n?}` → Socratic questions
- `POST /api/teaching/exercises` — body: `{topic, level?, n?}` → problems with solutions
- `POST /api/teaching/exercises/check` — body: `{problem, student_solution}` → verdict + score
- `POST /api/teaching/learning-path` — body: `{goal_concept, current_level?}` — current_level: beginner/intermediate/advanced
- `POST /api/teaching/lesson-plan` — body: `{topic, level?, duration_minutes?}`
- `GET /api/teaching/prerequisites/{concept}` — tiered prerequisite tree
- `GET /api/teaching/related/{concept}` — related concepts

### Simulation
- `GET /api/simulation/catalog` — query: category (classical/quantum/waves/thermodynamics)
- `GET /api/simulation/catalog/{name}` — metadata + parameter schema
- `POST /api/simulation/run/{name}` — body: `{params, timeout?}` → `{series, scalars, meta}`

### Verification
- `POST /api/verification/claim` — body: `{claim, context?, n_evidence?}` → verdict + evidence
- `POST /api/verification/paper` — body: `{text, title?, max_claims?, n_evidence?}`
- `POST /api/verification/equations` — body: `{equations, context?}` → constant accuracy
- `POST /api/verification/consistency` — body: `{text}` → consistency issues

### Discovery & hypotheses
- `GET /api/discovery/hypotheses` — query: status?, limit?
- `POST /api/discovery/hypotheses/generate` — body: `{concept_a, concept_b, context?, save?}`
- `GET /api/discovery/frontiers/seeded` — instant pre-seeded frontiers
- `GET /api/discovery/frontiers` — full computed frontiers (slow)
- `POST /api/discovery/bridge` — body: `{domain_a, domain_b}`
- `POST /api/discovery/explore` — body: `{domain?, context?, n_hypotheses?}` (slow)
- `GET /api/discovery/model` — world model summary
- `GET /api/discovery/model/concepts` — query: domain?, limit?
- `GET /api/discovery/model/laws` — query: domain?

### Notebook
- `GET /api/notebook/entries` — query: query?, entry_type?, project_id?, tags?, limit?, offset?
- `POST /api/notebook/entries` — body: `{entry_type, content, title?, project_id?, tags?}`
- `GET /api/notebook/entries/{id}` — single entry with related
- `PUT /api/notebook/entries/{id}` — body: `{content?, tags?}`
- `DELETE /api/notebook/entries/{id}` — archive
- `GET /api/notebook/stats` — query: project_id?
- `GET /api/notebook/types` — available entry_type values

### Provenance
- `POST /api/provenance/track` — body: `{statement, source_paper_id?, source_page?, reasoning_chain?, agent_name?}`
- `GET /api/provenance/search` — query: text?, agent?, min_confidence?, limit?
- `GET /api/provenance/request/{request_id}` — all statements for a research request
- `GET /api/provenance/{id}` — full provenance chain
- `POST /api/provenance/annotate` — body: `{text, provenance_map}` → annotated text

### Workflows
- `GET /api/workflows/` — query: status?
- `GET /api/workflows/{id}` — status + results + timing
- `POST /api/workflows/{id}/cancel` — cancel running workflow
- `GET /api/workflows/{id}/checkpoints` — recovery checkpoints

### Artifacts
- `POST /api/artifacts/` — body: `{artifact_type, name, content?, description?, metadata?}`
- `GET /api/artifacts/` — query: artifact_type?, project_id?, tags?, limit?
- `GET /api/artifacts/{id}` — full artifact with version history
- `PUT /api/artifacts/{id}` — update (creates new version)
- `DELETE /api/artifacts/{id}`

### Experiment tracking
- `POST /api/experiment/runs` — body: `{name, model?, prompt_version?, retrieval_strategy?}`
- `GET /api/experiment/runs` — query: limit?, offset?, model?, tags?
- `POST /api/experiment/runs/{id}/scores` — body: `{benchmark, score}`
- `POST /api/experiment/runs/{id}/complete` — body: `{status?}`
- `POST /api/experiment/compare` — body: `{run_ids: [...]}`
- `GET /api/experiment/summary`

### Evaluation
- `GET /api/evaluation/categories` — benchmark categories
- `GET /api/evaluation/datasets/{category}` — dataset items
- `POST /api/evaluation/run` — body: `{model, categories?, max_items?}`
- `POST /api/evaluation/compare` — body: `{models: [...], categories?, max_items?}`

### Observability
- `GET /api/observability/metrics` — full metrics snapshot
- `GET /api/observability/metrics/summary` — condensed
- `GET /api/observability/health` — deep active-probe health
- `GET /api/observability/slo` — SLO status per service
- `GET /api/observability/logs` — query: n?, level?
- `GET /api/observability/dashboard` — aggregated view

### Dashboard
- `GET /api/dashboard/overview` — CPU, RAM, cache stats
- `GET /api/dashboard/agents` — agent performance cards
- `GET /api/dashboard/models` — model analytics
- `GET /api/dashboard/workflow-timeline` — recent workflows
- `GET /api/dashboard/logs` — query: limit?, agent?, severity?

### Curator
- `POST /api/curator/watch` — body: `{topic, project_id?, interval_hours?}`
- `DELETE /api/curator/watch/{id}` — query: project_id?
- `GET /api/curator/watched` — query: project_id?
- `GET /api/curator/discoveries` — query: project_id?, limit?
- `POST /api/curator/trigger` — manual scan trigger
- `GET /api/curator/status` — curator health + last-run

### Protocol / message bus
- `GET /api/protocol/history` — query: agent?, request_id?, limit?
- `GET /api/protocol/history/{request_id}` — full message chain
- `GET /api/protocol/stats`
- `POST /api/protocol/publish` — body: `{source_agent, destination_agent?, message_type?, payload?}`

### Ontology
- `GET /api/ontology/nodes` — query: node_type?, search?, limit?
- `GET /api/ontology/nodes/{id}` — node with relations
- `POST /api/ontology/nodes` — body: `{name, node_type, description?, aliases?, tags?}`
- `POST /api/ontology/relations` — body: `{source_id, target_id, relation_type, strength?}`
- `GET /api/ontology/search` — query: q, node_type?, limit?
- `GET /api/ontology/path` — query: source, target
- `GET /api/ontology/neighborhood/{id}` — query: depth?

### Feedback & self-improvement
- `POST /api/feedback/` — body: `{request_id, agent_name?, correctness?, completeness?, helpfulness?}`
- `GET /api/feedback/aggregate` — query: agent?, task_type?, date_from?, date_to?
- `GET /api/feedback/recommendations` — query: agent?
- `GET /api/improvement/performance` — query: operation?, since_hours?
- `GET /api/improvement/weaknesses` — query: project_id?, since_hours?
- `POST /api/improvement/optimize` — body: `{project_id?, since_hours?}`
- `POST /api/improvement/assess` — query: project_id?, since_hours?
- `GET /api/improvement/snapshot` — lightweight capability snapshot

### Reporting
- `POST /api/reporting/generate` — body: `{report_type, period?, date_from?, date_to?, format?, filters?}`
- `POST /api/reporting/export` — body: `{report_type, format?}` → file download
- `GET /api/reporting/history`
- `GET /api/reporting/types` — available types, periods, formats
- `GET /api/reporting/schedules`

### Plugins
- `GET /api/plugins/` — query: plugin_type?
- `GET /api/plugins/{name}` — metadata
- `POST /api/plugins/install` — body: `{module_path}`
- `DELETE /api/plugins/{name}`
- `POST /api/plugins/{name}/execute` — body: `{input_data?, config?, context?}`
- `GET /api/plugins/{name}/health`

### Registry
- `GET /api/registry/models` — query: capability?, healthy_only?
- `GET /api/registry/capabilities` — capability → model map
- `GET /api/registry/capabilities/{capability}` — best model for capability
- `POST /api/registry/capabilities/resolve` — body: `{capabilities: [...]}`
- `POST /api/registry/refresh` — trigger background refresh
- `POST /api/registry/health` — body: `{model, healthy}`
- `POST /api/registry/benchmark` — body: `{model, benchmark, score, latency_ms}`

### Health
- `GET /health` — simple ping
- `GET /api/health` — detailed subsystem health
- `GET /metrics` — full metrics snapshot

---

## Definition of done for each priority

| Priority | Done when |
|---|---|
| 1.1 Symbolic verification | `/api/verification/claim` response includes `math_check` field; frontend shows symbolic badge |
| 1.2 Citation enforcement | Report prose contains only `[N]` refs from the paper list; `[UNVERIFIED]` visible in UI when violations found |
| 1.3 Confidence in UI | Evidence score and source count visible on collapsed cards without expanding |
| 1.4 Hypothesis self-verification | Each hypothesis has `pre_verification.verdict`; contradicted hypotheses sorted last |
| 2 Math steps | `POST /api/math/simplify-steps` returns `steps[]`; frontend renders step accordion |
| 2 Domain flags | `solve` response includes `domain_flags[]`; frontend shows amber warning pills |
| 2 Numeric check | `simplify` response includes `numeric_check`; frontend shows verified/mismatch badge |
| 3 Simulation warnings | `meta.warnings[]` in simulation result; frontend shows amber banners above chart |
| 4 Teaching notebook | Teaching explain accepts `project_id`; skips content already in notebook |
| 5 Curator UI | `/pages/curator.js` renders watch list + discoveries feed + manual trigger button |
| 6 Citation enforcement | Post-processor removes invented citations; violation count shown in UI |
| 7 Provenance UI | Source trail panel collapses under research chat response; arXiv links open paper modal |
| 8 Redis cache | `cache/manager.py` uses Redis when `REDIS_URL` set; falls back to dict otherwise |
