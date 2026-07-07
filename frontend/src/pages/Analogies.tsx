import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link2, RefreshCw } from 'lucide-react'

const API_BASE = 'http://localhost:8000'

interface Analogy {
  concept_a?: string
  concept_b?: string
  domain_a?: string
  domain_b?: string
  description?: string
  strength?: number
  source?: string
}

function StrengthBar({ value }: { value: number }) {
  const pct = Math.round(value * 100)
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <div style={{ flex: 1, height: 4, background: 'var(--border)', borderRadius: 2 }}>
        <div style={{ width: `${pct}%`, height: '100%', background: 'var(--accent)', borderRadius: 2 }} />
      </div>
      <span style={{ fontSize: '0.7rem', color: 'var(--accent)', fontWeight: 600, minWidth: 28 }}>{pct}%</span>
    </div>
  )
}

function AnalogyCard({ a }: { a: Analogy }) {
  return (
    <div className="card" style={{ padding: 16 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 12 }}>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--text-primary)' }}>{a.concept_a ?? '?'}</div>
          {a.domain_a && <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>{a.domain_a}</div>}
        </div>
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
          <Link2 size={16} style={{ color: 'var(--accent)' }} />
          <StrengthBar value={a.strength ?? 0} />
        </div>
        <div style={{ textAlign: 'center' }}>
          <div style={{ fontWeight: 700, fontSize: '0.9rem', color: 'var(--text-primary)' }}>{a.concept_b ?? '?'}</div>
          {a.domain_b && <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>{a.domain_b}</div>}
        </div>
      </div>
      {a.description && (
        <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          {a.description}
        </p>
      )}
      {a.source && (
        <div style={{ marginTop: 8, fontSize: '0.7rem', color: 'var(--text-muted)' }}>
          {a.source === 'seed' ? 'Pre-seeded analogy' : 'Discovered by LLM'}
        </div>
      )}
    </div>
  )
}

export default function Analogies() {
  const [conceptFilter, setConceptFilter] = useState('')

  const params = new URLSearchParams({ limit: '100' })
  if (conceptFilter) params.set('concept', conceptFilter)

  const { data, isLoading, error, refetch, isFetching } = useQuery({
    queryKey: ['analogies', conceptFilter],
    queryFn: () => fetch(`${API_BASE}/api/discovery/analogies?${params}`).then(r => r.json()),
    retry: 1,
  })

  const analogies: Analogy[] = data?.analogies ?? []

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{ padding: '14px 20px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Cross-domain Analogies</h2>
            <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Structural similarities bridging physics sub-fields
            </p>
          </div>
          <button className="btn btn-ghost btn-sm" onClick={() => refetch()} disabled={isFetching} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <RefreshCw size={13} className={isFetching ? 'spin' : ''} /> Refresh
          </button>
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
          <input
            className="form-control"
            style={{ width: 240, height: 32, fontSize: '0.83rem', padding: '4px 10px' }}
            placeholder="Filter by concept…"
            value={conceptFilter}
            onChange={e => setConceptFilter(e.target.value)}
          />
          <span style={{ marginLeft: 'auto', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {analogies.length} analogi{analogies.length !== 1 ? 'es' : 'y'}
          </span>
        </div>
      </div>

      {/* Content */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
        {isLoading ? (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))', gap: 14 }}>
            {[...Array(6)].map((_, i) => <div key={i} className="skeleton" style={{ height: 130, borderRadius: 'var(--radius)' }} />)}
          </div>
        ) : error ? (
          <div className="empty-state"><RefreshCw size={24} /><p>Failed to load analogies.</p></div>
        ) : analogies.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon"><Link2 size={28} /></div>
            <h5>No analogies found</h5>
            <p>20 seed analogies are loaded on startup.<br />Check that Neo4j is running and the app has started successfully.</p>
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(340px, 1fr))', gap: 14 }}>
            {analogies.map((a, i) => <AnalogyCard key={i} a={a} />)}
          </div>
        )}
      </div>
    </div>
  )
}
