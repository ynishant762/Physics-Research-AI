// Core domain types matching the FastAPI backend

export interface Project {
  id: string
  name: string
  topic?: string
  description?: string
  created_at: string
}

export interface Paper {
  id: string
  title: string
  authors: string[]
  abstract: string
  year?: number
  source: string
  doi?: string
  url?: string
  citations?: number
  venue?: string
  extracted_concepts?: string[]
  extracted_methods?: string[]
}

export interface ResearchTask {
  id: string
  task_type: string
  status: string
  created_at: string
  project_id?: string
}

export interface PhysicsTool {
  name: string
  description: string
  equation?: string
  category: string
  parameters: Record<string, ToolParam>
  returns?: string
}

export interface ToolParam {
  type: string
  default?: unknown
  description?: string
  unit?: string
  min?: number
  max?: number
}

export interface SimulationResult {
  name?: string
  function_called?: string
  equation_latex?: string
  accuracy_statement?: string
  error_vs_analytical?: number
  convergence?: { converged: boolean; iterations?: number; final_residual?: number }
  assumptions?: string[]
  result?: Record<string, unknown>
  plot_path?: string
  animation_path?: string
  csv_path?: string
  result_summary?: string
}

export interface AgentStatus {
  name: string
  state: string
  requests_processed: number
  success_rate: number
  avg_latency_ms: number
  health_score: number
}

export interface DashboardOverview {
  uptime_seconds: number
  status: string
  cpu_percent: number
  ram_used_gb: number
  disk_used_gb: number
  cache: Record<string, unknown>
}

export interface Hypothesis {
  id?: string
  hypothesis: string
  confidence?: number
  testability?: string
  novelty?: number
  feasibility?: number
  impact?: number
  status?: string
  concept_a?: string
  concept_b?: string
}

export interface NotebookEntry {
  entry_id: string
  entry_type: string
  title?: string
  content: string
  tags: string[]
  created_at: string
  metadata?: Record<string, unknown>
}

export interface MathResult {
  simplified_latex?: string
  expanded_latex?: string
  factored_latex?: string
  solutions?: string[]
  symbols?: string[]
  equations?: Array<{ latex: string; description?: string }>
}

export interface Concept {
  name: string
  domain: string
  description?: string
  importance?: number
}

export interface Frontier {
  area: string
  description: string
  domains: string[]
  open_questions: string[]
}

export type Theme = 'slate-ion' | 'obsidian-green' | 'graphite-violet' | 'deep-space' | 'cloud-light'

export interface WSMessage {
  type: string
  [key: string]: unknown
}

export interface StreamToken {
  token: string
  done: boolean
}

export interface AgentUpdate {
  agent: string
  message: string
  status: 'thinking' | 'running' | 'done' | 'error'
}
