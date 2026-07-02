import { useState, useEffect, useCallback } from 'react'
import { Activity, Cpu, Database, Zap, BookOpen, AlertTriangle, TrendingUp, Server, RefreshCw } from 'lucide-react'
import api from '../utils/api'

const REFRESH_MS = 10_000

function MetricCard({ title, value, unit = '', icon: Icon, color = 'blue', sub }) {
  return (
    <div className={`metric-card ${color}`}>
      <div className="metric-title">
        {Icon && <Icon size={13} />}
        {title}
      </div>
      <div className="metric-value">
        {value ?? <span style={{ fontSize: 13, color: 'var(--text-muted)' }}>—</span>}
        {value != null && unit && <span>{unit}</span>}
      </div>
      {sub && <div className="metric-sub">{sub}</div>}
    </div>
  )
}

function AgentCard({ agent }) {
  const stateColor = { idle: 'green', running: 'blue', degraded: 'red' }[agent.state] || 'yellow'
  return (
    <div className="card-sm" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
        <span style={{ fontWeight: 600, fontSize: 13, color: 'var(--text-primary)' }}>{agent.name}</span>
        <div className={`status-dot ${stateColor}`} title={agent.state} />
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px 12px', fontSize: 12 }}>
        <span style={{ color: 'var(--text-muted)' }}>Requests</span>
        <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--mono)' }}>{agent.requests_processed}</span>
        <span style={{ color: 'var(--text-muted)' }}>Success</span>
        <span style={{ color: 'var(--green)', fontFamily: 'var(--mono)' }}>{(agent.success_rate * 100).toFixed(0)}%</span>
        <span style={{ color: 'var(--text-muted)' }}>Latency</span>
        <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--mono)' }}>{agent.avg_latency_ms?.toFixed(0) ?? '—'}ms</span>
        <span style={{ color: 'var(--text-muted)' }}>Health</span>
        <span style={{ color: 'var(--accent)', fontFamily: 'var(--mono)' }}>{(agent.health_score * 100).toFixed(0)}%</span>
      </div>
    </div>
  )
}

function ModelRow({ model }) {
  return (
    <tr>
      <td style={{ fontFamily: 'var(--mono)', fontSize: 12, color: 'var(--text-primary)' }}>{model.name}</td>
      <td>
        <span className={`badge ${model.health_status === 'healthy' ? 'badge-green' : 'badge-red'}`}>
          {model.health_status ?? 'unknown'}
        </span>
      </td>
      <td>{model.parameter_count_b?.toFixed(1) ?? '—'}B</td>
      <td style={{ fontFamily: 'var(--mono)' }}>{model.avg_latency_ms?.toFixed(0) ?? '—'}ms</td>
      <td>{model.benchmark_count ?? 0} runs</td>
    </tr>
  )
}

function RecommendationCard({ rec }) {
  const colorMap = { high: 'badge-red', medium: 'badge-yellow', low: 'badge-green' }
  return (
    <div className="card-sm mb-3">
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
        <AlertTriangle size={13} color={rec.priority === 'high' ? 'var(--red)' : rec.priority === 'medium' ? 'var(--yellow)' : 'var(--green)'} />
        <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text-secondary)' }}>{rec.target}</span>
        <span className={`badge ${colorMap[rec.priority] || 'badge-gray'}`} style={{ marginLeft: 'auto' }}>{rec.priority}</span>
      </div>
      <p style={{ fontSize: 13, fontWeight: 500, color: 'var(--text-secondary)', marginBottom: 4 }}>{rec.issue}</p>
      <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>{rec.recommendation}</p>
    </div>
  )
}

export default function DashboardPage() {
  const [overview, setOverview] = useState(null)
  const [agents, setAgents] = useState([])
  const [models, setModels] = useState([])
  const [workflows, setWorkflows] = useState([])
  const [retrieval, setRetrieval] = useState(null)
  const [kg, setKg] = useState(null)
  const [learning, setLearning] = useState(null)
  const [improvement, setImprovement] = useState(null)
  const [logs, setLogs] = useState([])
  const [activeTab, setActiveTab] = useState('overview')
  const [loading, setLoading] = useState(true)
  const [lastRefresh, setLastRefresh] = useState(null)

  const fetchAll = useCallback(async () => {
    try {
      const [ov, ag, mo, wf, ret, kgd, cl, imp, lg] = await Promise.allSettled([
        api.get('/api/dashboard/overview'),
        api.get('/api/dashboard/agents'),
        api.get('/api/dashboard/models'),
        api.get('/api/dashboard/workflow-timeline'),
        api.get('/api/dashboard/retrieval'),
        api.get('/api/dashboard/knowledge-graph'),
        api.get('/api/dashboard/continuous-learning'),
        api.get('/api/dashboard/self-improvement'),
        api.get('/api/dashboard/logs?limit=50'),
      ])
      if (ov.status  === 'fulfilled') setOverview(ov.value.data)
      if (ag.status  === 'fulfilled') setAgents(ag.value.data.agents ?? [])
      if (mo.status  === 'fulfilled') setModels(mo.value.data.models ?? [])
      if (wf.status  === 'fulfilled') setWorkflows(wf.value.data.workflows ?? [])
      if (ret.status === 'fulfilled') setRetrieval(ret.value.data)
      if (kgd.status === 'fulfilled') setKg(kgd.value.data)
      if (cl.status  === 'fulfilled') setLearning(cl.value.data)
      if (imp.status === 'fulfilled') setImprovement(imp.value.data)
      if (lg.status  === 'fulfilled') setLogs(lg.value.data.logs ?? [])
      setLastRefresh(new Date().toLocaleTimeString())
    } catch (e) {
      console.error('Dashboard fetch error', e)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchAll()
    const t = setInterval(fetchAll, REFRESH_MS)
    return () => clearInterval(t)
  }, [fetchAll])

  const tabs = [
    { id: 'overview',     label: 'Overview',         icon: Server },
    { id: 'agents',       label: 'Agents',           icon: Activity },
    { id: 'models',       label: 'Models',           icon: Cpu },
    { id: 'workflows',    label: 'Workflows',        icon: Zap },
    { id: 'retrieval',    label: 'Retrieval',        icon: Database },
    { id: 'learning',     label: 'Learning',         icon: BookOpen },
    { id: 'improvement',  label: 'Self-Improvement', icon: TrendingUp },
    { id: 'logs',         label: 'Logs',             icon: AlertTriangle },
  ]

  if (loading) {
    return (
      <div className="loading-center">
        <RefreshCw size={18} style={{ animation: 'spin 0.8s linear infinite' }} />
        Loading dashboard…
      </div>
    )
  }

  return (
    <div className="page">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 24 }}>
        <div>
          <h1 className="page-title">Mission <span>Control</span></h1>
          <p className="page-subtitle">Scientific AI Operating System Dashboard</p>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, fontSize: 12, color: 'var(--text-muted)' }}>
          {lastRefresh && <span>Updated: {lastRefresh}</span>}
          <button className="btn btn-secondary btn-sm" onClick={fetchAll}>
            <RefreshCw size={12} /> Refresh
          </button>
        </div>
      </div>

      <div className="tabs">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button key={id} className={`tab${activeTab === id ? ' active' : ''}`} onClick={() => setActiveTab(id)}>
            <Icon size={13} />
            {label}
          </button>
        ))}
      </div>

      {/* Overview */}
      {activeTab === 'overview' && (
        <div>
          <div className="grid-4 mb-6">
            <MetricCard title="CPU" value={overview?.cpu_percent?.toFixed(1)} unit="%" icon={Cpu} color="blue" />
            <MetricCard title="RAM Used" value={overview?.ram_used_gb?.toFixed(1)} unit="GB" icon={Server} color="purple"
              sub={`${overview?.ram_percent?.toFixed(0)}% of ${overview?.ram_total_gb?.toFixed(0)}GB`} />
            <MetricCard title="Disk Used" value={overview?.disk_used_gb?.toFixed(1)} unit="GB" icon={Database} color="yellow"
              sub={`${overview?.disk_percent?.toFixed(0)}% of ${overview?.disk_total_gb?.toFixed(0)}GB`} />
            <MetricCard title="Uptime" value={overview ? Math.floor((overview.uptime_seconds || 0) / 60) : null} unit="min" icon={Activity} color="green" />
          </div>
          {overview?.cache && (
            <div className="card">
              <div className="section-label">Cache Statistics</div>
              <div className="grid-3">
                {Object.entries(overview.cache).map(([k, v]) => (
                  <div key={k}>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 3 }}>{k}</div>
                    <div style={{ color: 'var(--text-primary)', fontFamily: 'var(--mono)', fontSize: 13 }}>
                      {typeof v === 'object' ? JSON.stringify(v) : String(v)}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Agents */}
      {activeTab === 'agents' && (
        <div>
          <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 16 }}>
            Live Agent Performance ({agents.length})
          </div>
          <div className="grid-4">
            {agents.map(a => <AgentCard key={a.name} agent={a} />)}
          </div>
        </div>
      )}

      {/* Models */}
      {activeTab === 'models' && (
        <div>
          <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 16 }}>
            Installed Models ({models.length})
          </div>
          {models.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-title">No models registered</div>
              <div className="empty-state-desc">Start Ollama and refresh the registry.</div>
            </div>
          ) : (
            <div className="table-wrapper">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Status</th>
                    <th>Params</th>
                    <th>Avg Latency</th>
                    <th>Benchmarks</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map(m => <ModelRow key={m.name} model={m} />)}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Workflows */}
      {activeTab === 'workflows' && (
        <div>
          <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 16 }}>
            Recent Workflows ({workflows.length})
          </div>
          {workflows.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-title">No workflows executed yet</div>
            </div>
          ) : (
            <div className="space-y">
              {workflows.slice(0, 20).map(wf => (
                <div key={wf.workflow_id} className="card-sm">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                    <span style={{ fontWeight: 600, color: 'var(--text-primary)', fontSize: 13 }}>{wf.name || wf.workflow_id.slice(0, 8)}</span>
                    <span className={`badge ${
                      wf.status === 'completed' ? 'badge-green' :
                      wf.status === 'running'   ? 'badge-accent' :
                      wf.status === 'failed'    ? 'badge-red' : 'badge-gray'
                    }`}>{wf.status}</span>
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 4 }}>
                    <span>Steps: {wf.step_count}</span>
                    <span>Started: {wf.started_at ? new Date(wf.started_at).toLocaleTimeString() : '—'}</span>
                    <span>Errors: {Object.keys(wf.errors || {}).length}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Retrieval */}
      {activeTab === 'retrieval' && retrieval && (
        <div className="grid-3">
          <MetricCard title="Cache Hit Ratio" value={retrieval.cache_hit_ratio != null ? (retrieval.cache_hit_ratio * 100).toFixed(1) : null} unit="%" icon={Database} color="green" />
          <MetricCard title="Vector Latency" value={retrieval.vector_latency_ms?.toFixed(0)} unit="ms" icon={Zap} color="blue" />
          <MetricCard title="Reranker Latency" value={retrieval.reranker_latency_ms?.toFixed(0)} unit="ms" icon={Zap} color="purple" />
          <MetricCard title="Retrieval Failures" value={retrieval.retrieval_failures} icon={AlertTriangle} color="red" />
        </div>
      )}

      {/* Learning */}
      {activeTab === 'learning' && learning && (
        <div className="grid-3">
          <MetricCard title="Papers Discovered" value={learning.papers_discovered} icon={BookOpen} color="blue" />
          <MetricCard title="Papers Processed"  value={learning.papers_processed}  icon={BookOpen} color="green" />
          <MetricCard title="New Hypotheses"    value={learning.new_hypotheses}    icon={TrendingUp} color="purple" />
          <MetricCard title="Equations Extracted" value={learning.extracted_equations} icon={Zap} color="yellow" />
          <MetricCard title="OCR Queue"         value={learning.ocr_queue}         icon={Database} color="blue" />
          <MetricCard title="Failed OCR"        value={learning.failed_ocr}        icon={AlertTriangle} color="red" />
        </div>
      )}

      {/* Self-Improvement */}
      {activeTab === 'improvement' && (
        <div>
          <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 16 }}>
            Optimization Recommendations
          </div>
          {improvement?.recommendations?.length > 0
            ? improvement.recommendations.map((r, i) => <RecommendationCard key={i} rec={r} />)
            : (
              <div className="empty-state">
                <div className="empty-state-title">No recommendations yet</div>
                <div className="empty-state-desc">Submit feedback via POST /api/feedback to populate this view.</div>
              </div>
            )
          }
          {improvement?.feedback_summary && (
            <div className="card" style={{ marginTop: 24 }}>
              <div className="section-label">Feedback Summary</div>
              <div className="grid-3">
                {Object.entries(improvement.feedback_summary).map(([k, v]) => (
                  <div key={k}>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 3 }}>{k.replace(/_/g, ' ')}</div>
                    <div style={{ color: 'var(--text-primary)', fontSize: 13 }}>{v ?? '—'}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Logs */}
      {activeTab === 'logs' && (
        <div>
          <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 16 }}>
            System Logs (last {logs.length})
          </div>
          <div style={{ background: 'var(--bg-input)', border: '1px solid var(--border)', borderRadius: 'var(--radius)', overflow: 'auto', maxHeight: 600, fontFamily: 'var(--mono)', fontSize: 12 }}>
            {logs.length === 0 ? (
              <p style={{ padding: 16, color: 'var(--text-muted)' }}>No logs available.</p>
            ) : (
              logs.map((log, i) => (
                <div key={i} style={{
                  padding: '5px 16px',
                  borderBottom: '1px solid var(--border)',
                  color: (log.level || '').toUpperCase() === 'ERROR' ? 'var(--red)' :
                         (log.level || '').toUpperCase() === 'WARNING' ? 'var(--yellow)' : 'var(--text-secondary)'
                }}>
                  <span style={{ color: 'var(--text-muted)', marginRight: 10 }}>{log.time || log.timestamp || ''}</span>
                  <span style={{ color: 'var(--text-muted)', marginRight: 10 }}>[{(log.level || 'INFO').toUpperCase()}]</span>
                  {log.message || JSON.stringify(log)}
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  )
}
