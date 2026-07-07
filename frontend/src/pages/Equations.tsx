import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { RefreshCw, Sigma } from 'lucide-react'
import KatexRenderer from '@/components/ui/KatexRenderer'

const API_BASE = 'http://localhost:8000'

const DOMAINS = ['', 'quantum', 'classical', 'thermodynamics', 'electromagnetism', 'relativity', 'optics', 'fluid dynamics', 'statistical mechanics']
const EQ_TYPES = ['', 'wave', 'field', 'conservation', 'eigenvalue', 'differential', 'algebraic']

interface Equation {
  id: string
  paper_id: string
  latex: string
  domain: string | null
  equation_type: string | null
  complexity: number
  variables: Record<string, string>
  context: string
}

function ComplexityDot({ value }: { value: number }) {
  const filled = Math.round(value * 5)
  return (
    <div style={{ display: 'flex', gap: 3 }}>
      {[...Array(5)].map((_, i) => (
        <div key={i} style={{
          width: 6, height: 6, borderRadius: '50%',
          background: i < filled ? 'var(--accent)' : 'var(--border)',
        }} />
      ))}
    </div>
  )
}

function EquationCard({ eq }: { eq: Equation }) {
  const [expanded, setExpanded] = useState(false)
  const vars = Object.entries(eq.variables ?? {})

  return (
    <div
      className="card"
      style={{ padding: 16, cursor: 'pointer' }}
      onClick={() => setExpanded(e => !e)}
    >
      {/* LaTeX display */}
      <div style={{ marginBottom: 10, padding: '8px 0' }}>
        <KatexRenderer latex={eq.latex} displayMode />
      </div>

      {/* Meta row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        {eq.domain && (
          <span style={{
            padding: '1px 8px', borderRadius: 99, fontSize: '0.7rem', fontWeight: 600,
            background: 'var(--accent-dim)', color: 'var(--accent)',
          }}>
            {eq.domain}
          </span>
        )}
        {eq.equation_type && (
          <span style={{
            padding: '1px 8px', borderRadius: 99, fontSize: '0.7rem', fontWeight: 500,
            background: 'var(--bg-card)', border: '1px solid var(--border)', color: 'var(--text-muted)',
          }}>
            {eq.equation_type}
          </span>
        )}
        <div style={{ marginLeft: 'auto' }}>
          <ComplexityDot value={eq.complexity} />
        </div>
      </div>

      {/* Expanded details */}
      {expanded && (
        <div style={{ marginTop: 12, borderTop: '1px solid var(--border)', paddingTop: 12 }}>
          {eq.context && (
            <p style={{ margin: '0 0 8px', fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {eq.context}
            </p>
          )}
          {vars.length > 0 && (
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: 6, fontWeight: 600 }}>VARIABLES</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                {vars.map(([sym, desc]) => (
                  <div key={sym} style={{ display: 'flex', gap: 8, fontSize: '0.8rem' }}>
                    <span style={{ fontFamily: 'monospace', color: 'var(--accent)', minWidth: 40 }}>{sym}</span>
                    <span style={{ color: 'var(--text-secondary)' }}>{desc}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
          <div style={{ marginTop: 8, fontSize: '0.7rem', color: 'var(--text-muted)' }}>
            Source paper: {eq.paper_id.slice(0, 40)}
          </div>
        </div>
      )}
    </div>
  )
}

export default function Equations() {
  const [domain, setDomain] = useState('')
  const [eqType, setEqType] = useState('')
  const [offset, setOffset] = useState(0)
  const limit = 30

  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) })
  if (domain) params.set('domain', domain)
  if (eqType) params.set('equation_type', eqType)

  const { data, isLoading, error, refetch, isFetching } = useQuery({
    queryKey: ['equations', domain, eqType, offset],
    queryFn: () => fetch(`${API_BASE}/api/research/equations?${params}`).then(r => r.json()),
    retry: 1,
  })

  const equations: Equation[] = data?.equations ?? []
  const count: number = data?.count ?? 0

  function handleFilterChange() {
    setOffset(0)
  }

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{ padding: '14px 20px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Equations Database</h2>
            <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Physics equations extracted from papers · click to expand variables
            </p>
          </div>
          <button className="btn btn-ghost btn-sm" onClick={() => refetch()} disabled={isFetching} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <RefreshCw size={13} className={isFetching ? 'spin' : ''} /> Refresh
          </button>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
          <select
            className="form-control"
            style={{ height: 32, fontSize: '0.83rem', padding: '4px 10px', width: 'auto' }}
            value={domain}
            onChange={e => { setDomain(e.target.value); handleFilterChange() }}
          >
            <option value="">All domains</option>
            {DOMAINS.slice(1).map(d => <option key={d} value={d}>{d}</option>)}
          </select>
          <select
            className="form-control"
            style={{ height: 32, fontSize: '0.83rem', padding: '4px 10px', width: 'auto' }}
            value={eqType}
            onChange={e => { setEqType(e.target.value); handleFilterChange() }}
          >
            <option value="">All types</option>
            {EQ_TYPES.slice(1).map(t => <option key={t} value={t}>{t}</option>)}
          </select>
          <span style={{ marginLeft: 'auto', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {count} equation{count !== 1 ? 's' : ''}
          </span>
        </div>
      </div>

      {/* Grid */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
        {isLoading ? (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))', gap: 14 }}>
            {[...Array(9)].map((_, i) => <div key={i} className="skeleton" style={{ height: 110, borderRadius: 'var(--radius)' }} />)}
          </div>
        ) : error ? (
          <div className="empty-state"><RefreshCw size={24} /><p>Failed to load equations.</p></div>
        ) : equations.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon"><Sigma size={28} /></div>
            <h5>No equations yet</h5>
            <p>Equations are extracted from papers automatically.<br />Ingest some papers to populate this database.</p>
          </div>
        ) : (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))', gap: 14 }}>
              {equations.map(eq => <EquationCard key={eq.id} eq={eq} />)}
            </div>
            {/* Pagination */}
            <div style={{ display: 'flex', justifyContent: 'center', gap: 10, marginTop: 24 }}>
              <button
                className="btn btn-ghost btn-sm"
                disabled={offset === 0}
                onClick={() => setOffset(o => Math.max(0, o - limit))}
              >
                Previous
              </button>
              <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)', alignSelf: 'center' }}>
                {offset + 1}–{Math.min(offset + limit, count)} of {count}
              </span>
              <button
                className="btn btn-ghost btn-sm"
                disabled={offset + limit >= count}
                onClick={() => setOffset(o => o + limit)}
              >
                Next
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
