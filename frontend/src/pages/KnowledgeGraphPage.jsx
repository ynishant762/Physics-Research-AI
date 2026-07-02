import React, { useState, useEffect } from 'react'
import { Network, Search, ArrowRight, GitBranch, AlertTriangle, RefreshCw } from 'lucide-react'
import { getOntologyStats, searchOntology, getOntologyNode, getNeighborhood, findPath } from '../utils/api'
import toast from 'react-hot-toast'

function NodeCard({ node, onClick, selected }) {
  return (
    <div
      className={`card-sm ${selected ? 'active' : ''}`}
      style={{
        cursor: 'pointer',
        borderColor: selected ? 'var(--accent)' : undefined,
        background: selected ? 'rgba(79,124,255,0.08)' : undefined,
      }}
      onClick={() => onClick(node)}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
        <span className="badge badge-accent" style={{ fontSize: 10 }}>{node.type || 'concept'}</span>
        <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)', flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
          {node.name}
        </span>
      </div>
      {node.description && (
        <p style={{ fontSize: 11, color: 'var(--text-muted)', overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical' }}>
          {node.description}
        </p>
      )}
    </div>
  )
}

export default function KnowledgeGraphPage() {
  const [stats, setStats] = useState(null)
  const [searchQ, setSearchQ] = useState('')
  const [searchResults, setSearchResults] = useState([])
  const [selectedNode, setSelectedNode] = useState(null)
  const [nodeDetail, setNodeDetail] = useState(null)
  const [neighborhood, setNeighborhood] = useState(null)
  const [pathSource, setPathSource] = useState('')
  const [pathTarget, setPathTarget] = useState('')
  const [pathResult, setPathResult] = useState(null)
  const [loadingSearch, setLoadingSearch] = useState(false)
  const [loadingNode, setLoadingNode] = useState(false)
  const [loadingPath, setLoadingPath] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    getOntologyStats().then(setStats).catch(e => setError(e.message))
  }, [])

  const handleSearch = async () => {
    if (!searchQ.trim()) return
    setLoadingSearch(true)
    try {
      const data = await searchOntology(searchQ)
      setSearchResults(data.nodes || data.results || data || [])
    } catch (e) {
      toast.error('Search failed')
    } finally {
      setLoadingSearch(false)
    }
  }

  const handleSelectNode = async (node) => {
    setSelectedNode(node)
    setNodeDetail(null)
    setNeighborhood(null)
    setLoadingNode(true)
    try {
      const [detail, nbh] = await Promise.allSettled([
        getOntologyNode(node.id),
        getNeighborhood(node.id),
      ])
      if (detail.status === 'fulfilled') setNodeDetail(detail.value)
      if (nbh.status === 'fulfilled') setNeighborhood(nbh.value)
    } finally {
      setLoadingNode(false)
    }
  }

  const handleFindPath = async () => {
    if (!pathSource.trim() || !pathTarget.trim()) { toast.error('Enter both source and target'); return }
    setLoadingPath(true); setPathResult(null)
    try {
      const data = await findPath(pathSource, pathTarget)
      setPathResult(data)
    } catch (e) {
      toast.error('Path not found')
    } finally {
      setLoadingPath(false)
    }
  }

  const display = selectedNode ? (nodeDetail || selectedNode) : null
  const relations = display?.relations || neighborhood?.relations || []
  const neighbors = neighborhood?.neighbors || []

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Knowledge <span>Graph</span></h1>
        <p className="page-subtitle">Explore the physics ontology — concepts, relations, and connections</p>
      </div>

      {error && (
        <div className="error-card mb-4">
          <AlertTriangle size={18} />
          <p>{error}</p>
        </div>
      )}

      {/* Stats */}
      {stats && (
        <div className="stats-bar">
          <div className="stat-item">
            <div className="stat-value">{stats.total_nodes?.toLocaleString() || '—'}</div>
            <div className="stat-label">Nodes</div>
          </div>
          <div className="stat-item">
            <div className="stat-value">{stats.total_relations?.toLocaleString() || stats.total_edges?.toLocaleString() || '—'}</div>
            <div className="stat-label">Relations</div>
          </div>
          {stats.node_types && Object.entries(stats.node_types).slice(0, 3).map(([k, v]) => (
            <div key={k} className="stat-item">
              <div className="stat-value" style={{ fontSize: 18 }}>{v}</div>
              <div className="stat-label">{k}</div>
            </div>
          ))}
        </div>
      )}

      <div className="grid-2" style={{ gap: 20 }}>
        {/* Left: Search + results */}
        <div>
          <div className="card mb-4">
            <div className="form-label">Search Concepts</div>
            <div className="form-row">
              <input
                className="input"
                placeholder="Search physics concepts..."
                value={searchQ}
                onChange={e => setSearchQ(e.target.value)}
                onKeyDown={e => e.key === 'Enter' && handleSearch()}
              />
              <button className="btn btn-primary" style={{ flexShrink: 0 }} onClick={handleSearch} disabled={loadingSearch}>
                {loadingSearch ? <RefreshCw size={14} style={{ animation: 'spin 0.8s linear infinite' }} /> : <Search size={14} />}
              </button>
            </div>
          </div>

          <div className="space-y-sm">
            {searchResults.map((node, i) => (
              <NodeCard key={node.id || i} node={node} selected={selectedNode?.id === node.id} onClick={handleSelectNode} />
            ))}
            {!loadingSearch && searchResults.length === 0 && searchQ && (
              <div style={{ textAlign: 'center', padding: 20, color: 'var(--text-muted)', fontSize: 13 }}>No results for "{searchQ}"</div>
            )}
            {!searchQ && searchResults.length === 0 && (
              <div className="card">
                <div className="empty-state" style={{ padding: 30 }}>
                  <Network size={28} className="empty-state-icon" />
                  <div className="empty-state-title">Search to explore</div>
                  <div className="empty-state-desc">Type a physics concept to search the ontology graph.</div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right: Node detail */}
        <div>
          {loadingNode ? (
            <div className="card">
              <div className="skeleton-line wide" style={{ marginBottom: 12, height: 20 }} />
              <div className="skeleton-line mid" style={{ marginBottom: 8 }} />
              <div className="skeleton-line wide" />
            </div>
          ) : display ? (
            <div className="card animate-fadeIn">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
                <Network size={18} color="var(--accent)" />
                <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)' }}>{display.name}</h3>
                {display.type && <span className="badge badge-accent">{display.type}</span>}
              </div>

              {display.description && (
                <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.8, marginBottom: 16 }}>
                  {display.description}
                </p>
              )}

              {relations.length > 0 && (
                <div style={{ marginBottom: 16 }}>
                  <div className="section-label">Relations</div>
                  <div className="space-y-sm">
                    {relations.slice(0, 8).map((rel, i) => (
                      <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, padding: '6px 10px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)' }}>
                        <span style={{ color: 'var(--text-muted)' }}>{rel.type || 'related_to'}</span>
                        <ArrowRight size={10} color="var(--text-muted)" />
                        <span style={{ color: 'var(--accent)', fontWeight: 500 }}>{rel.target_name || rel.target}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {neighbors.length > 0 && (
                <div>
                  <div className="section-label">Neighboring Concepts</div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {neighbors.slice(0, 10).map((n, i) => (
                      <button
                        key={i}
                        className="tag"
                        style={{ cursor: 'pointer', background: 'var(--bg-card)' }}
                        onClick={() => handleSelectNode(n)}
                      >
                        {n.name}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="card">
              <div className="empty-state" style={{ padding: 40 }}>
                <GitBranch size={28} className="empty-state-icon" />
                <div className="empty-state-title">No node selected</div>
                <div className="empty-state-desc">Search and click a concept to see its details and connections.</div>
              </div>
            </div>
          )}

          {/* Path finder */}
          <div className="card" style={{ marginTop: 16 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 14 }}>
              <ArrowRight size={15} color="var(--cyan)" />
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>Explore Path</span>
            </div>
            <div className="form-group">
              <label className="form-label">From concept</label>
              <input className="input" placeholder="e.g. quantum mechanics" value={pathSource} onChange={e => setPathSource(e.target.value)} />
            </div>
            <div className="form-group">
              <label className="form-label">To concept</label>
              <input className="input" placeholder="e.g. general relativity" value={pathTarget} onChange={e => setPathTarget(e.target.value)} />
            </div>
            <button className="btn btn-secondary" onClick={handleFindPath} disabled={loadingPath}>
              {loadingPath ? 'Finding...' : <><ArrowRight size={13} /> Find Path</>}
            </button>

            {pathResult && (
              <div style={{ marginTop: 16 }}>
                {pathResult.path?.length > 0 ? (
                  <div>
                    <div className="section-label">Path Found ({pathResult.path.length} steps)</div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
                      {pathResult.path.map((node, i) => (
                        <React.Fragment key={i}>
                          <span style={{ fontSize: 12, color: 'var(--text-primary)', background: 'var(--bg-surface)', padding: '3px 8px', borderRadius: 6, border: '1px solid var(--border)' }}>
                            {node.name || node}
                          </span>
                          {i < pathResult.path.length - 1 && <ArrowRight size={11} color="var(--text-muted)" />}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 8 }}>No path found between these concepts.</div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
