import axios from 'axios'

// Empty baseURL → all requests go to the same origin (Vite dev-server)
// Vite proxies /api → http://localhost:8000 and /ws → ws://localhost:8000
// This completely avoids CORS in development.
const API_URL = import.meta.env.VITE_API_URL || ''

const api = axios.create({ baseURL: API_URL, timeout: 120000 })

// ── Projects ──────────────────────────────────────────────
export const createProject = (data) => api.post('/api/projects/', data).then(r => r.data)
export const listProjects  = ()     => api.get('/api/projects/').then(r => r.data)
export const getProject    = (id)   => api.get(`/api/projects/${id}`).then(r => r.data)
export const deleteProject = (id)   => api.delete(`/api/projects/${id}`).then(r => r.data)

// ── Papers ────────────────────────────────────────────────
export const listPapers  = (params) => api.get('/api/papers/', { params }).then(r => r.data)
export const getPaper    = (id)     => api.get(`/api/papers/${id}`).then(r => r.data)
export const searchPapers = (query, projectId, maxResults = 20) =>
  api.post('/api/research/search', { query, project_id: projectId, max_results: maxResults }).then(r => r.data)

// ── Upload ────────────────────────────────────────────────
export const uploadPaper = (file, projectId, title) => {
  const fd = new FormData()
  fd.append('file', file)
  if (projectId) fd.append('project_id', projectId)
  if (title) fd.append('title', title)
  return api.post('/api/upload/paper', fd).then(r => r.data)
}

export const uploadExperimentalData = (file, projectId, description) => {
  const fd = new FormData()
  fd.append('file', file)
  if (projectId) fd.append('project_id', projectId)
  if (description) fd.append('description', description)
  return api.post('/api/upload/experimental-data', fd).then(r => r.data)
}

export const indexPaper = (paperId) =>
  api.post(`/api/upload/index-paper/${paperId}`).then(r => r.data)

// ── Agent status ──────────────────────────────────────────
export const getAgentStatus = () => api.get('/api/agents/status').then(r => r.data)

// ── Graph stats ───────────────────────────────────────────
export const getGraphStats = () => api.get('/api/research/graph/stats').then(r => r.data)

// ── Teaching ──────────────────────────────────────────────
export const explainConcept = (concept, level) =>
  api.post('/api/teaching/explain', { concept, level }).then(r => r.data)

export const getLessonPlan = (topic, level, duration_minutes = 60) =>
  api.post('/api/teaching/lesson-plan', { topic, level, duration_minutes }).then(r => r.data)

export const generateExercises = (topic, level, n = 3) =>
  api.post('/api/teaching/exercises', { topic, level, n }).then(r => r.data)

export const getSocraticQuestions = (concept, n = 5) =>
  api.post('/api/teaching/questions', { concept, n }).then(r => r.data)

// ── Math ──────────────────────────────────────────────────
export const extractEquations = (text) =>
  api.post('/api/math/extract-equations', { text }).then(r => r.data)

export const extractEquationsFromImage = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return api.post('/api/math/extract-from-image', fd).then(r => r.data)
}

// ── Simulation ────────────────────────────────────────────
export const getSimulationCatalog = (category) =>
  api.get('/api/simulation/catalog', category ? { params: { category } } : {}).then(r => r.data)

export const runSimulation = (name, params) =>
  api.post(`/api/simulation/run/${name}`, { params }).then(r => r.data)

// ── Verification ──────────────────────────────────────────
export const verifyClaim = (claim) =>
  api.post('/api/verification/verify', { claim }).then(r => r.data)

// ── Notebook ──────────────────────────────────────────────
export const getEntries = (projectId) =>
  api.get('/api/notebook/entries', { params: { project_id: projectId } }).then(r => r.data)

export const addEntry = (data) =>
  api.post('/api/notebook/entries', data).then(r => r.data)

// ── Artifacts ─────────────────────────────────────────────
export const getArtifacts = (projectId, type) =>
  api.get('/api/artifacts', { params: { project_id: projectId, type } }).then(r => r.data)

export const getArtifact = (id) =>
  api.get(`/api/artifacts/${id}`).then(r => r.data)

// ── Ontology / Knowledge Graph ────────────────────────────
export const getOntologyStats   = ()       => api.get('/api/ontology/stats').then(r => r.data)
export const searchOntology     = (q)      => api.get('/api/ontology/search', { params: { q } }).then(r => r.data)
export const getOntologyNode    = (id)     => api.get(`/api/ontology/node/${id}`).then(r => r.data)
export const getNeighborhood    = (id)     => api.get(`/api/ontology/neighborhood/${id}`).then(r => r.data)
export const findPath           = (source, target) =>
  api.post('/api/ontology/path', { source, target }).then(r => r.data)

// ── Plugins ───────────────────────────────────────────────
export const getPlugins       = ()   => api.get('/api/plugins').then(r => r.data)
export const getPluginStats   = ()   => api.get('/api/plugins/stats').then(r => r.data)
export const initializePlugin = (id) => api.post(`/api/plugins/${id}/initialize`).then(r => r.data)

// ── Dashboard ─────────────────────────────────────────────
export const getDashboardOverview = () => api.get('/api/dashboard/overview').then(r => r.data)
export const getDashboardAgents   = () => api.get('/api/dashboard/agents').then(r => r.data)
export const getDashboardModels   = () => api.get('/api/dashboard/models').then(r => r.data)
export const getDashboardLogs     = (limit = 50) => api.get(`/api/dashboard/logs?limit=${limit}`).then(r => r.data)

export default api
