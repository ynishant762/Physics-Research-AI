/**
 * api.js — single entry point for all backend calls.
 * Every fetch routes through `request()` so BASE_URL is a one-line change.
 */
import { BASE_URL } from "./config.js";

async function request(method, path, body = null, isFormData = false) {
  const url = `${BASE_URL}${path}`;
  const opts = {
    method,
    headers: isFormData ? {} : { "Content-Type": "application/json" },
  };
  if (body) opts.body = isFormData ? body : JSON.stringify(body);

  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try { const d = await res.json(); msg = d.detail || d.message || msg; } catch {}
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  if (ct.includes("text/")) return res.text();
  return res.blob();
}

const get  = (path)         => request("GET",  path);
const post = (path, body)   => request("POST", path, body);
const put  = (path, body)   => request("PUT",  path, body);
const del  = (path)         => request("DELETE", path);
const form = (path, fd)     => request("POST", path, fd, true);

// ─── Health ──────────────────────────────────────────────────────────────────
export const health = {
  simple:   () => get("/health"),
  detailed: () => get("/api/health"),
};

// ─── Projects ────────────────────────────────────────────────────────────────
export const projects = {
  list:   ()             => get("/api/projects/"),
  get:    (id)           => get(`/api/projects/${id}`),
  create: (name, topic, description = "") => post("/api/projects/", { name, topic, description }),
  delete: (id)           => del(`/api/projects/${id}`),
};

// ─── Papers ──────────────────────────────────────────────────────────────────
export const papers = {
  list:   (projectId, source, limit = 50) => {
    const p = new URLSearchParams();
    if (projectId) p.set("project_id", projectId);
    if (source)    p.set("source", source);
    p.set("limit", limit);
    return get(`/api/papers/?${p}`);
  },
  get: (id) => get(`/api/papers/${id}`),
};

// ─── Research ────────────────────────────────────────────────────────────────
export const research = {
  search: (query, projectId, maxResults = 20) =>
    post("/api/research/search", { query, project_id: projectId, max_results: maxResults }),
  tasks: (projectId, limit = 20) => {
    const p = new URLSearchParams({ limit });
    if (projectId) p.set("project_id", projectId);
    return get(`/api/research/tasks?${p}`);
  },
  agentStatus: () => get("/api/agents/status"),
};

// ─── Upload ──────────────────────────────────────────────────────────────────
export const upload = {
  paper: (file, projectId, title) => {
    const fd = new FormData();
    fd.append("file", file);
    if (projectId) fd.append("project_id", projectId);
    if (title)     fd.append("title", title);
    return form("/api/upload/paper", fd);
  },
  experimentalData: (file, projectId, description) => {
    const fd = new FormData();
    fd.append("file", file);
    if (projectId)   fd.append("project_id", projectId);
    if (description) fd.append("description", description);
    return form("/api/upload/experimental-data", fd);
  },
  indexPaper: (paperId) => post(`/api/upload/index-paper/${paperId}`),
};

// ─── Math ─────────────────────────────────────────────────────────────────────
export const math = {
  extract:         (text)              => post("/api/math/extract", { text }),
  solve:           (equation, variable) => post("/api/math/solve", { equation, variable }),
  simplify:        (latex)             => post("/api/math/simplify", { latex }),
  expand:          (latex)             => post("/api/math/expand", { latex }),
  factor:          (latex)             => post("/api/math/factor", { latex }),
  symbols:         (latex)             => post("/api/math/symbols", { latex }),
  constants:       ()                  => get("/api/math/constants"),
  engineStatus:    ()                  => get("/api/math/engine/status"),
  extractFromImage: (file) => {
    const fd = new FormData();
    fd.append("image", file);
    return form("/api/math/extract-from-image", fd);
  },
};

// ─── Teaching ─────────────────────────────────────────────────────────────────
export const teaching = {
  explain:       (concept, level = "intermediate", context = "") =>
    post("/api/teaching/explain", { concept, level, context }),
  analogy:       (concept, audience = "undergraduate") =>
    post("/api/teaching/analogy", { concept, audience }),
  questions:     (concept, n = 5)  => post("/api/teaching/questions", { concept, n }),
  exercises:     (topic, level = "intermediate", n = 3) =>
    post("/api/teaching/exercises", { topic, level, n }),
  checkExercise: (problem, student_solution) =>
    post("/api/teaching/exercises/check", { problem, student_solution }),
  prerequisites: (concept) => get(`/api/teaching/prerequisites/${encodeURIComponent(concept)}`),
  related:       (concept) => get(`/api/teaching/related/${encodeURIComponent(concept)}`),
  learningPath:  (goal_concept, current_level = "beginner") =>
    post("/api/teaching/learning-path", { goal_concept, current_level }),
};

// ─── Simulation ───────────────────────────────────────────────────────────────
export const simulation = {
  catalog:       (category)      => get(`/api/simulation/catalog${category ? `?category=${category}` : ""}`),
  catalogItem:   (name)          => get(`/api/simulation/catalog/${name}`),
  run:           (name, params)  => post(`/api/simulation/run/${name}`, { params }),
};

// ─── Verification ────────────────────────────────────────────────────────────
// context is a required str (default "") on the backend — never send undefined/null
export const verification = {
  claim:       (claim, context = "", n_evidence = 5) =>
    post("/api/verification/claim", { claim, context, n_evidence }),
  paper:       (text, title = "", max_claims = 10, n_evidence = 3) =>
    post("/api/verification/paper", { text, title, max_claims, n_evidence }),
  equations:   (equations, context = "") =>
    post("/api/verification/equations", { equations, context }),
  consistency: (text) => post("/api/verification/consistency", { text }),
};

// ─── Discovery / Hypotheses ───────────────────────────────────────────────────
// context is required str (default "") — never send undefined
export const discovery = {
  hypotheses: (status, limit) => {
    const p = new URLSearchParams();
    if (status) p.set("status", status);
    if (limit)  p.set("limit", limit);
    return get(`/api/discovery/hypotheses?${p}`);
  },
  generate: (concept_a, concept_b, context = "", save = true) =>
    post("/api/discovery/hypotheses/generate", { concept_a, concept_b, context, save }),
  frontiers: () => get("/api/discovery/frontiers/seeded"),
  explore:   (domain = "", context = "", n_hypotheses = 3) =>
    post("/api/discovery/explore", { domain, context, n_hypotheses }),
};

// ─── Notebook ─────────────────────────────────────────────────────────────────
export const notebook = {
  list:   (projectId, query, entry_type, limit = 50) => {
    const p = new URLSearchParams({ limit });
    if (projectId)  p.set("project_id", projectId);
    if (query)      p.set("query", query);
    if (entry_type) p.set("entry_type", entry_type);
    return get(`/api/notebook/entries?${p}`);
  },
  get:    (id)          => get(`/api/notebook/entries/${id}`),
  create: (entry)       => post("/api/notebook/entries", entry),
  update: (id, updates) => put(`/api/notebook/entries/${id}`, updates),
  delete: (id)          => del(`/api/notebook/entries/${id}`),
  stats:  (projectId)   => get(`/api/notebook/stats${projectId ? `?project_id=${projectId}` : ""}`),
  types:  ()            => get("/api/notebook/types"),
};

// ─── Dashboard ────────────────────────────────────────────────────────────────
export const dashboard = {
  overview:   () => get("/api/dashboard/overview"),
  agents:     () => get("/api/dashboard/agents"),
  models:     () => get("/api/dashboard/models"),
  workflows:  () => get("/api/dashboard/workflow-timeline"),
  logs:       (limit = 50) => get(`/api/dashboard/logs?limit=${limit}`),
};

// ─── Curator ─────────────────────────────────────────────────────────────────
export const curator = {
  watched:     (projectId) => get(`/api/curator/watched${projectId ? `?project_id=${projectId}` : ""}`),
  discoveries: (projectId, limit = 20) => {
    const p = new URLSearchParams({ limit });
    if (projectId) p.set("project_id", projectId);
    return get(`/api/curator/discoveries?${p}`);
  },
  watch:       (topic, projectId) => post("/api/curator/watch", { topic, project_id: projectId }),
  unwatch:     (watchId)          => del(`/api/curator/watch/${watchId}`),
  status:      ()                 => get("/api/curator/status"),
};

// ─── Physics Engine ───────────────────────────────────────────────────────────
export const physics = {
  tools:    ()                          => get("/api/physics/tools"),
  tool:     (name)                      => get(`/api/physics/tools/${encodeURIComponent(name)}`),
  simulate: (query, parameters = {})    => post("/api/physics/simulate", { query, parameters }),
  solve:    (equation_type, parameters) => post("/api/physics/solve", { equation_type, parameters }),
};
