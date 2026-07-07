import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { AlertTriangle, RefreshCw } from 'lucide-react'

const API_BASE = 'http://localhost:8000'

interface Contradiction {
  id: string
  paper_a_id: string
  paper_b_id: string
  claim_a: string
  claim_b: string
  topic: string | null
  severity: number
  resolved: boolean
  created_at: string | null
}

function SeverityBar({ value }: { value: number }) {
  const pct = Math.round(value * 100)
  const color = pct >= 70 ? '#e85555' : pct >= 40 ? '#e8a31e' : '#4caf7d'
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <div style={{ flex: 1, height: 4, background: 'var(--border)', borderRadius: 2 }}>
        <div style={{ width: `${pct}%`, height: '100%', background: color, borderRadius: 2, transition: 'width 0.3s' }} />
      </div>
      <span style={{ fontSize: '0.72rem', color, fontWeight: 600, minWidth: 28 }}>{pct}%</span>
    </div>
  )
}

export default function Contradictions() {
  const [topicFilter, setTopicFilter] = useState('')
  const [resolvedFilter, setResolvedFilter] = useState<'all' | 'unresolved' | 'resolved'>('all')

  const params = new URLSearchParams({ limit: '100' })
  if (topicFilter) params.set('topic', topicFilter)
  if (resolvedFilter === 'unresolved') params.set('resolved', 'false')
  if (resolvedFilter === 'resolved') params.set('resolved', 'true')

  const { data, isLoading, error, refetch, isFetching } = useQuery({
    queryKey: ['contradictions', topicFilter, resolvedFilter],
    queryFn: () => fetch(`${API_BASE}/api/discovery/contradictions?${params}`).then(r => r.json()),
    retry: 1,
  })

  const contradictions: Contradiction[] = data?.contradictions ?? []

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{ padding: '14px 20px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Contradiction Browser</h2>
            <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Claims detected as mutually contradictory across papers
            </p>
          </div>
          <button className="btn btn-ghost btn-sm" onClick={() => refetch()} disabled={isFetching} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <RefreshCw size={13} className={isFetching ? 'spin' : ''} /> Refresh
          </button>
        </div>
        {/* Filters */}
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <input
            className="form-control"
            style={{ width: 220, height: 32, fontSize: '0.83rem', padding: '4px 10px' }}
            placeholder="Filter by topic…"
            value={topicFilter}
            onChange={e => setTopicFilter(e.target.value)}
          />
          {(['all', 'unresolved', 'resolved'] as const).map(v => (
            <button
              key={v}
              onClick={() => setResolvedFilter(v)}
              style={{
                padding: '4px 12px', borderRadius: 99, fontSize: '0.78rem', fontWeight: 500,
                border: '1px solid', cursor: 'pointer',
                borderColor: resolvedFilter === v ? 'var(--accent)' : 'var(--border)',
                background: resolvedFilter === v ? 'var(--accent-dim)' : 'transparent',
                color: resolvedFilter === v ? 'var(--accent)' : 'var(--text-secondary)',
              }}
            >
              {v.charAt(0).toUpperCase() + v.slice(1)}
            </button>
          ))}
          <span style={{ marginLeft: 'auto', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {contradictions.length} result{contradictions.length !== 1 ? 's' : ''}
          </span>
        </div>
      </div>

      {/* Content */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
        {isLoading ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {[...Array(6)].map((_, i) => <div key={i} className="skeleton" style={{ height: 110, borderRadius: 'var(--radius)' }} />)}
          </div>
        ) : error ? (
          <div className="empty-state"><AlertTriangle size={28} /><p>Failed to load contradictions.</p></div>
        ) : contradictions.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon">⚖</div>
            <h5>No contradictions found</h5>
            <p>The contradiction detector runs every 36 hours.<br />Ingest more papers to surface conflicts.</p>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {contradictions.map(c => (
              <div key={c.id} className="card" style={{ padding: 16 }}>
                <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 12 }}>
                  <div style={{ flex: 1 }}>
                    {c.topic && (
                      <span style={{
                        display: 'inline-block', padding: '1px 8px', borderRadius: 99, marginBottom: 8,
                        background: 'var(--accent-dim)', color: 'var(--accent)', fontSize: '0.72rem', fontWeight: 600,
                      }}>
                        {c.topic}
                      </span>
                    )}
                    <SeverityBar value={c.severity} />
                  </div>
                  <span style={{
                    padding: '2px 8px', borderRadius: 99, fontSize: '0.72rem',
                    background: c.resolved ? 'rgba(76,175,125,0.15)' : 'rgba(232,85,85,0.12)',
                    color: c.resolved ? '#4caf7d' : '#e85555', fontWeight: 600, whiteSpace: 'nowrap',
                  }}>
                    {c.resolved ? 'Resolved' : 'Active'}
                  </span>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                  <div style={{ background: 'var(--bg-card)', borderRadius: 'var(--radius-sm)', padding: '10px 12px', borderLeft: '3px solid var(--accent)' }}>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', marginBottom: 4, fontWeight: 600 }}>PAPER A · {c.paper_a_id.slice(0, 20)}</div>
                    <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>{c.claim_a || '—'}</p>
                  </div>
                  <div style={{ background: 'var(--bg-card)', borderRadius: 'var(--radius-sm)', padding: '10px 12px', borderLeft: '3px solid #e85555' }}>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', marginBottom: 4, fontWeight: 600 }}>PAPER B · {c.paper_b_id.slice(0, 20)}</div>
                    <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>{c.claim_b || '—'}</p>
                  </div>
                </div>

                {c.created_at && (
                  <div style={{ marginTop: 8, fontSize: '0.7rem', color: 'var(--text-muted)', textAlign: 'right' }}>
                    Detected {new Date(c.created_at).toLocaleDateString()}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
