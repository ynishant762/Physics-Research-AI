import client from './client'
import type {
  Project, Paper, ResearchTask, PhysicsTool, SimulationResult,
  AgentStatus, DashboardOverview, Hypothesis, NotebookEntry, Concept, Frontier,
} from '@/types'

// ── Health ─────────────────────────────────────────────────────────────────
export const api = {
  health: {
    simple: () => client.get<{ status: string }>('/health').then(r => r.data),
    detailed: () => client.get('/api/health').then(r => r.data),
  },

  // ── Projects ──────────────────────────────────────────────────────────────
  projects: {
    list: () => client.get<Project[]>('/api/projects/').then(r => r.data),
    get: (id: string) => client.get<Project>(`/api/projects/${id}`).then(r => r.data),
    create: (name: string, topic?: string, description?: string) =>
      client.post<Project>('/api/projects/', { name, topic, description }).then(r => r.data),
    delete: (id: string) => client.delete(`/api/projects/${id}`).then(r => r.data),
  },

  // ── Papers ────────────────────────────────────────────────────────────────
  papers: {
    list: (projectId?: string, source?: string, limit = 50) => {
      const params: Record<string, unknown> = { limit }
      if (projectId) params.project_id = projectId
      if (source) params.source = source
      return client.get<Paper[]>('/api/papers/', { params }).then(r => r.data)
    },
    get: (id: string) => client.get<Paper>(`/api/papers/${id}`).then(r => r.data),
  },

  // ── Research ──────────────────────────────────────────────────────────────
  research: {
    search: (query: string, projectId?: string, maxResults = 10) =>
      client.post<{ papers: Paper[]; count: number }>('/api/research/search', {
        query, project_id: projectId, max_results: maxResults,
      }).then(r => r.data),
    tasks: (projectId?: string, limit = 20) => {
      const params: Record<string, unknown> = { limit }
      if (projectId) params.project_id = projectId
      return client.get<ResearchTask[]>('/api/research/tasks', { params }).then(r => r.data)
    },
    agentStatus: () => client.get('/api/research/status').then(r => r.data),
    graphStats: () => client.get('/api/research/graph/stats').then(r => r.data),
  },

  // ── Physics engine ────────────────────────────────────────────────────────
  physics: {
    tools: () => client.get<PhysicsTool[]>('/api/physics/tools').then(r => r.data),
    tool: (name: string) => client.get<PhysicsTool>(`/api/physics/tools/${encodeURIComponent(name)}`).then(r => r.data),
    simulate: (query: string, parameters: Record<string, unknown> = {}) =>
      client.post<SimulationResult>('/api/physics/simulate', { query, parameters }).then(r => r.data),
    solve: (equation_type: string, parameters: Record<string, unknown> = {}) =>
      client.post('/api/physics/solve', { equation_type, parameters }).then(r => r.data),
  },

  // ── Simulation API ────────────────────────────────────────────────────────
  simulation: {
    catalog: (category?: string) => {
      const params: Record<string, unknown> = {}
      if (category) params.category = category
      return client.get('/api/simulation/catalog', { params }).then(r => r.data)
    },
    run: (name: string, params: Record<string, unknown> = {}, timeout = 30) =>
      client.post(`/api/simulation/run/${encodeURIComponent(name)}`, { params, timeout }).then(r => r.data),
  },

  // ── Math ──────────────────────────────────────────────────────────────────
  math: {
    extract: (text: string, max_equations = 10) =>
      client.post('/api/math/extract', { text, max_equations }).then(r => r.data),
    solve: (equation: string, variable: string) =>
      client.post('/api/math/solve', { equation, variable }).then(r => r.data),
    simplify: (latex: string) => client.post('/api/math/simplify', { latex }).then(r => r.data),
    expand: (latex: string) => client.post('/api/math/expand', { latex }).then(r => r.data),
    factor: (latex: string) => client.post('/api/math/factor', { latex }).then(r => r.data),
    symbols: (latex: string) => client.post('/api/math/symbols', { latex }).then(r => r.data),
    constants: () => client.get('/api/math/constants').then(r => r.data),
    engineStatus: () => client.get('/api/math/engine/status').then(r => r.data),
    extractFromImage: (file: File) => {
      const fd = new FormData(); fd.append('file', file)
      return client.post('/api/math/extract-from-image', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      }).then(r => r.data)
    },
    equivalent: (expr1: string, expr2: string) =>
      client.post('/api/math/equivalent', { expr1, expr2 }).then(r => r.data),
  },

  // ── Teaching ──────────────────────────────────────────────────────────────
  teaching: {
    explain: (concept: string, level = 'intermediate', context?: string) =>
      client.post('/api/teaching/explain', { concept, level, context }).then(r => r.data),
    analogy: (concept: string, audience = 'general') =>
      client.post('/api/teaching/analogy', { concept, audience }).then(r => r.data),
    questions: (concept: string, n = 5) =>
      client.post('/api/teaching/questions', { concept, n }).then(r => r.data),
    exercises: (topic: string, level = 'intermediate', n = 3) =>
      client.post('/api/teaching/exercises', { topic, level, n }).then(r => r.data),
    checkExercise: (problem: string, student_solution: string) =>
      client.post('/api/teaching/exercises/check', { problem, student_solution }).then(r => r.data),
    prerequisites: (concept: string) =>
      client.get(`/api/teaching/prerequisites/${encodeURIComponent(concept)}`).then(r => r.data),
    related: (concept: string) =>
      client.get(`/api/teaching/related/${encodeURIComponent(concept)}`).then(r => r.data),
    learningPath: (goal_concept: string, current_level = 'beginner') =>
      client.post('/api/teaching/learning-path', { goal_concept, current_level }).then(r => r.data),
  },

  // ── Verification ──────────────────────────────────────────────────────────
  verification: {
    claim: (claim: string, context?: string, n_evidence = 5) =>
      client.post('/api/verification/claim', { claim, context, n_evidence }).then(r => r.data),
    paper: (text: string, title?: string, max_claims = 10, n_evidence = 3) =>
      client.post('/api/verification/paper', { text, title, max_claims, n_evidence }).then(r => r.data),
    equations: (equations: string[], context?: string) =>
      client.post('/api/verification/equations', { equations, context }).then(r => r.data),
    consistency: (text: string) =>
      client.post('/api/verification/consistency', { text }).then(r => r.data),
  },

  // ── Discovery / Hypotheses ────────────────────────────────────────────────
  discovery: {
    hypotheses: (status?: string, limit = 20) => {
      const params: Record<string, unknown> = { limit }
      if (status) params.status = status
      return client.get<{ hypotheses: Hypothesis[] }>('/api/discovery/hypotheses', { params }).then(r => r.data)
    },
    generate: (concept_a: string, concept_b: string, context?: string, save = true) =>
      client.post<Hypothesis>('/api/discovery/hypotheses/generate', {
        concept_a, concept_b, context, save,
      }).then(r => r.data),
    frontiers: () => client.get<{ frontiers: Frontier[] }>('/api/discovery/frontiers').then(r => r.data),
    explore: (domain?: string, context?: string, n_hypotheses = 3) =>
      client.post('/api/discovery/explore', { domain, context, n_hypotheses }).then(r => r.data),
    concepts: (domain?: string, limit = 50) => {
      const params: Record<string, unknown> = { limit }
      if (domain) params.domain = domain
      return client.get<{ concepts: Concept[] }>('/api/discovery/model/concepts', { params }).then(r => r.data)
    },
    searchConcepts: (q: string, limit = 20) =>
      client.get('/api/discovery/model/concepts/search', { params: { q, limit } }).then(r => r.data),
    laws: (domain?: string) => {
      const params: Record<string, unknown> = {}
      if (domain) params.domain = domain
      return client.get('/api/discovery/model/laws', { params }).then(r => r.data)
    },
  },

  // ── Notebook ──────────────────────────────────────────────────────────────
  notebook: {
    list: (projectId?: string, query?: string, entry_type?: string, limit = 50) => {
      const params: Record<string, unknown> = { limit }
      if (projectId) params.project_id = projectId
      if (query) params.query = query
      if (entry_type) params.entry_type = entry_type
      return client.get<{ entries: NotebookEntry[]; total: number }>('/api/notebook/entries', { params }).then(r => r.data)
    },
    get: (id: string) => client.get<NotebookEntry>(`/api/notebook/entries/${id}`).then(r => r.data),
    create: (entry: Partial<NotebookEntry> & { content: string; entry_type: string }) =>
      client.post<NotebookEntry>('/api/notebook/entries', entry).then(r => r.data),
    update: (id: string, updates: { content?: string; tags?: string[] }) =>
      client.put<NotebookEntry>(`/api/notebook/entries/${id}`, updates).then(r => r.data),
    delete: (id: string) => client.delete(`/api/notebook/entries/${id}`).then(r => r.data),
    types: () => client.get('/api/notebook/types').then(r => r.data),
    stats: (projectId?: string) => {
      const params: Record<string, unknown> = {}
      if (projectId) params.project_id = projectId
      return client.get('/api/notebook/stats', { params }).then(r => r.data)
    },
  },

  // ── Dashboard ─────────────────────────────────────────────────────────────
  dashboard: {
    overview: () => client.get<DashboardOverview>('/api/dashboard/overview').then(r => r.data),
    agents: () => client.get<{ agents: AgentStatus[]; total: number }>('/api/dashboard/agents').then(r => r.data),
    models: () => client.get('/api/dashboard/models').then(r => r.data),
    workflows: () => client.get('/api/dashboard/workflow-timeline').then(r => r.data),
    logs: (limit = 50) => client.get('/api/dashboard/logs', { params: { limit } }).then(r => r.data),
    knowledgeGraph: () => client.get('/api/dashboard/knowledge-graph').then(r => r.data),
    continuousLearning: () => client.get('/api/dashboard/continuous-learning').then(r => r.data),
  },

  // ── Curator ───────────────────────────────────────────────────────────────
  curator: {
    status: () => client.get('/api/curator/status').then(r => r.data),
    watched: (projectId?: string) => {
      const params: Record<string, unknown> = {}
      if (projectId) params.project_id = projectId
      return client.get('/api/curator/watched', { params }).then(r => r.data)
    },
    discoveries: (projectId?: string, limit = 20) => {
      const params: Record<string, unknown> = { limit }
      if (projectId) params.project_id = projectId
      return client.get('/api/curator/discoveries', { params }).then(r => r.data)
    },
    watch: (topic: string, projectId: string, interval_hours = 6) =>
      client.post('/api/curator/watch', { topic, project_id: projectId, interval_hours }).then(r => r.data),
  },

  // ── Upload ────────────────────────────────────────────────────────────────
  upload: {
    paper: (file: File, projectId?: string, title?: string) => {
      const fd = new FormData()
      fd.append('file', file)
      if (projectId) fd.append('project_id', projectId)
      if (title) fd.append('title', title)
      return client.post('/api/upload/paper', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      }).then(r => r.data)
    },
    experimentalData: (file: File, projectId?: string, description?: string) => {
      const fd = new FormData()
      fd.append('file', file)
      if (projectId) fd.append('project_id', projectId)
      if (description) fd.append('description', description)
      return client.post('/api/upload/experimental-data', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      }).then(r => r.data)
    },
    indexPaper: (paperId: string) =>
      client.post(`/api/upload/index-paper/${paperId}`).then(r => r.data),
  },

  // ── Observability ─────────────────────────────────────────────────────────
  observability: {
    dashboard: () => client.get('/api/observability/dashboard').then(r => r.data),
    slo: () => client.get('/api/observability/slo').then(r => r.data),
    logs: (n = 50, level?: string) => {
      const params: Record<string, unknown> = { n }
      if (level) params.level = level
      return client.get('/api/observability/logs', { params }).then(r => r.data)
    },
  },

  // ── Ingester ──────────────────────────────────────────────────────────────
  ingester: {
    status: () => client.get('/api/ingester/status').then(r => r.data),
    phases: () => client.get('/api/ingester/phases').then(r => r.data),
    trigger: (phase?: string) => client.post('/api/ingester/trigger', { phase }).then(r => r.data),
    stats: () => client.get('/api/ingester/stats').then(r => r.data),
  },

  // ── Knowledge Graph (typed) ───────────────────────────────────────────────
  kg: {
    graph: (domain = '', cluster = '', limit = 400) =>
      client.get('/api/kg/graph', { params: { domain, cluster, limit } }).then(r => r.data),
    build: (text: string, source_ref = 'unknown', domain = '') =>
      client.post('/api/kg/build', { text, source_ref, domain }).then(r => r.data),
    search: (q: string) =>
      client.get('/api/kg/search', { params: { q } }).then(r => r.data),
    node: (id: string) =>
      client.get(`/api/kg/nodes/${encodeURIComponent(id)}`).then(r => r.data),
    deleteNode: (id: string) =>
      client.delete(`/api/kg/nodes/${encodeURIComponent(id)}`).then(r => r.data),
    stats: () =>
      client.get('/api/kg/stats').then(r => r.data),
    seed: () =>
      client.post('/api/kg/seed').then(r => r.data),
  },

  // ── Orchestrator ──────────────────────────────────────────────────────────
  orchestrate: {
    run: (task: string, project_id?: string) =>
      client.post('/api/orchestrate/run', { task, project_id }).then(r => r.data),
    classify: (task: string) =>
      client.post('/api/orchestrate/classify', { task }).then(r => r.data),
  },

  // ── Reproducibility ───────────────────────────────────────────────────────
  reproducibility: {
    list: (limit = 20, offset = 0) =>
      client.get('/api/reproducibility/list', { params: { limit, offset } }).then(r => r.data),
    get: (runId: string) =>
      client.get(`/api/reproducibility/${runId}`).then(r => r.data),
    run: (file: File, title?: string, arxivId?: string) => {
      const fd = new FormData()
      fd.append('file', file)
      if (title) fd.append('title', title)
      if (arxivId) fd.append('arxiv_id', arxivId)
      return client.post('/api/reproducibility/run', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
      }).then(r => r.data)
    },
    runByArxivId: (arxivId: string, title?: string) =>
      client.post('/api/reproducibility/run/json', {
        arxiv_id: arxivId,
        title: title ?? '',
      }).then(r => r.data),
    retry: (runId: string) =>
      client.post(`/api/reproducibility/${runId}/retry`).then(r => r.data),
    delete: (runId: string) =>
      client.delete(`/api/reproducibility/${runId}`).then(r => r.data),
  },
}
