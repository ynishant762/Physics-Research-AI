import React, { useState, useEffect } from 'react'
import { Package, Download, ChevronDown, ChevronUp, FolderOpen, AlertTriangle } from 'lucide-react'
import { getArtifacts, getArtifact } from '../utils/api'
import { useStore } from '../utils/store'
import toast from 'react-hot-toast'

const ARTIFACT_TYPES = ['all', 'summary', 'equation', 'derivation', 'simulation_graph', 'lesson_plan', 'hypothesis', 'report']

const TYPE_BADGE = {
  summary:          'badge-accent',
  equation:         'badge-cyan',
  derivation:       'badge-purple',
  simulation_graph: 'badge-green',
  lesson_plan:      'badge-yellow',
  hypothesis:       'badge-orange',
  report:           'badge-gray',
}

function ArtifactCard({ artifact, onExpand, expanded }) {
  const handleDownload = (e) => {
    e.stopPropagation()
    const blob = new Blob([artifact.content || JSON.stringify(artifact)], { type: 'text/plain' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `${artifact.name || 'artifact'}.txt`
    a.click()
    toast.success('Downloaded!')
  }

  return (
    <div className="card" style={{ cursor: 'pointer', transition: 'all 0.2s' }} onClick={() => onExpand(artifact.id)}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 10 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <span className={`badge ${TYPE_BADGE[artifact.type] || 'badge-gray'}`}>{artifact.type || 'unknown'}</span>
            {artifact.version && <span style={{ fontSize: 10, color: 'var(--text-muted)', fontFamily: 'var(--mono)' }}>v{artifact.version}</span>}
          </div>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {artifact.name || artifact.id}
          </h3>
          {artifact.created_at && (
            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 3 }}>
              {new Date(artifact.created_at).toLocaleDateString()}
            </div>
          )}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
          <button className="btn-icon" onClick={handleDownload} title="Download">
            <Download size={13} />
          </button>
          <button className="btn-icon" title={expanded ? 'Collapse' : 'Expand'}>
            {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        </div>
      </div>

      {!expanded && artifact.content && (
        <p style={{ fontSize: 12, color: 'var(--text-muted)', overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical' }}>
          {typeof artifact.content === 'string' ? artifact.content : JSON.stringify(artifact.content)}
        </p>
      )}

      {expanded && (
        <div style={{ marginTop: 12, paddingTop: 12, borderTop: '1px solid var(--border)', animation: 'fadeIn 0.2s ease' }}>
          {artifact.description && (
            <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 12 }}>{artifact.description}</p>
          )}
          <div style={{ background: 'var(--bg-input)', borderRadius: 'var(--radius-sm)', padding: '12px 14px', maxHeight: 320, overflowY: 'auto' }}>
            <pre style={{ fontSize: 12, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', fontFamily: 'var(--mono)', lineHeight: 1.7 }}>
              {typeof artifact.content === 'string' ? artifact.content : JSON.stringify(artifact.content, null, 2)}
            </pre>
          </div>

          {artifact.versions?.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <div className="section-label">Version History</div>
              <div className="space-y-sm">
                {artifact.versions.map((v, i) => (
                  <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 12 }}>
                    <span className="agent-badge">v{v.version || i + 1}</span>
                    <span style={{ color: 'var(--text-muted)' }}>{v.created_at ? new Date(v.created_at).toLocaleString() : 'Unknown date'}</span>
                    {v.note && <span style={{ color: 'var(--text-secondary)' }}>{v.note}</span>}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default function ArtifactsPage() {
  const { currentProject } = useStore()
  const [artifacts, setArtifacts] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [filter, setFilter] = useState('all')
  const [expandedId, setExpandedId] = useState(null)
  const [detailLoading, setDetailLoading] = useState(null)

  const load = async () => {
    setLoading(true); setError(null)
    try {
      const data = await getArtifacts(currentProject?.id, filter === 'all' ? undefined : filter)
      setArtifacts(Array.isArray(data) ? data : data.artifacts || [])
    } catch (e) {
      setError(e.message || 'Failed to load artifacts')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [currentProject, filter])

  const handleExpand = async (id) => {
    if (expandedId === id) { setExpandedId(null); return }
    setExpandedId(id)
    const existing = artifacts.find(a => a.id === id)
    if (existing?.content) return
    setDetailLoading(id)
    try {
      const detail = await getArtifact(id)
      setArtifacts(prev => prev.map(a => a.id === id ? { ...a, ...detail } : a))
    } catch {
      // keep without detail
    } finally {
      setDetailLoading(null)
    }
  }

  if (!currentProject) {
    return (
      <div className="page">
        <div className="page-header">
          <h1 className="page-title">Research <span>Artifacts</span></h1>
        </div>
        <div className="card">
          <div className="no-project-state">
            <FolderOpen size={36} className="no-project-state-icon" />
            <div className="no-project-state-title">No project selected</div>
            <div className="no-project-state-desc">Select a project to view its artifacts.</div>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Research <span>Artifacts</span></h1>
        <p className="page-subtitle">{artifacts.length} artifacts in {currentProject.name}</p>
      </div>

      <div style={{ marginBottom: 20 }}>
        <div className="pill-tabs">
          {ARTIFACT_TYPES.map(t => (
            <button key={t} className={`pill-tab${filter === t ? ' active' : ''}`} onClick={() => setFilter(t)}>
              {t}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="error-card mb-4">
          <AlertTriangle size={18} />
          <p>{error}</p>
          <button className="btn btn-secondary btn-sm" onClick={load}>Retry</button>
        </div>
      )}

      {loading ? (
        <div className="grid-auto">
          {[1,2,3,4,5,6].map(i => (
            <div key={i} className="skeleton-card">
              <div className="skeleton-line short" style={{ marginBottom: 10 }} />
              <div className="skeleton-line wide" style={{ marginBottom: 8 }} />
              <div className="skeleton-line mid" />
            </div>
          ))}
        </div>
      ) : artifacts.length === 0 ? (
        <div className="card">
          <div className="empty-state">
            <Package size={36} className="empty-state-icon" />
            <div className="empty-state-title">No artifacts yet</div>
            <div className="empty-state-desc">Artifacts are generated during research runs — summaries, equations, lesson plans, and more.</div>
          </div>
        </div>
      ) : (
        <div className="space-y">
          {artifacts.map(a => (
            <ArtifactCard
              key={a.id}
              artifact={detailLoading === a.id ? { ...a, content: 'Loading...' } : a}
              expanded={expandedId === a.id}
              onExpand={handleExpand}
            />
          ))}
        </div>
      )}
    </div>
  )
}
