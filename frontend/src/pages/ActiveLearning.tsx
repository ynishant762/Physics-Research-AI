import { useQuery } from '@tanstack/react-query'
import { Brain, RefreshCw, Zap, AlertCircle, BookOpen } from 'lucide-react'

const API_BASE = 'http://localhost:8000'

interface QueueItem {
  id?: string
  query: string
  signal: string
  confidence?: number
  paper_count?: number
  unverified_pct?: number
  priority?: number
  created_at?: string
}

function SignalIcon({ signal }: { signal: string }) {
  if (signal === 'low_confidence') return <AlertCircle size={14} style={{ color: '#e8a31e' }} />
  if (signal === 'no_papers') return <BookOpen size={14} style={{ color: 'var(--accent)' }} />
  return <Zap size={14} style={{ color: '#e85555' }} />
}

function SignalBadge({ signal }: { signal: string }) {
  const colors: Record<string, { bg: string; fg: string }> = {
    low_confidence: { bg: 'rgba(232,163,30,0.15)', fg: '#e8a31e' },
    no_papers:      { bg: 'var(--accent-dim)', fg: 'var(--accent)' },
    high_unverified: { bg: 'rgba(232,85,85,0.12)', fg: '#e85555' },
  }
  const c = colors[signal] ?? { bg: 'var(--bg-card)', fg: 'var(--text-muted)' }
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 4,
      padding: '2px 8px', borderRadius: 99, fontSize: '0.7rem', fontWeight: 600,
      background: c.bg, color: c.fg,
    }}>
      <SignalIcon signal={signal} />
      {signal.replace(/_/g, ' ')}
    </span>
  )
}

function PriorityBar({ value }: { value?: number }) {
  if (!value) return null
  const pct = Math.round(Math.min(value, 1) * 100)
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)', minWidth: 48 }}>Priority</span>
      <div style={{ flex: 1, height: 3, background: 'var(--border)', borderRadius: 2 }}>
        <div style={{ width: `${pct}%`, height: '100%', background: 'var(--accent)', borderRadius: 2 }} />
      </div>
      <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)', minWidth: 24 }}>{pct}%</span>
    </div>
  )
}

export default function ActiveLearning() {
  const { data, isLoading, error, refetch, isFetching } = useQuery({
    queryKey: ['active-learning'],
    queryFn: () => fetch(`${API_BASE}/api/research/active-learning?limit=100`).then(r => r.json()),
    refetchInterval: 60_000,
    retry: 1,
  })

  const queue: QueueItem[] = data?.queue ?? []

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{ padding: '14px 20px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)', flexShrink: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Active Learning Queue</h2>
            <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
              Queries flagged for knowledge-base improvement · runs every 12 h
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="badge badge-accent">{queue.length} items</span>
            <button className="btn btn-ghost btn-sm" onClick={() => refetch()} disabled={isFetching} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <RefreshCw size={13} className={isFetching ? 'spin' : ''} /> Refresh
            </button>
          </div>
        </div>
      </div>

      {/* Signal legend */}
      <div style={{ padding: '10px 20px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)', display: 'flex', gap: 14, flexWrap: 'wrap' }}>
        {[
          { signal: 'low_confidence', desc: 'Answer confidence < 40%' },
          { signal: 'no_papers', desc: 'No papers retrieved' },
          { signal: 'high_unverified', desc: '>60% claims unverified' },
        ].map(({ signal, desc }) => (
          <div key={signal} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <SignalBadge signal={signal} />
            <span style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>{desc}</span>
          </div>
        ))}
      </div>

      {/* Queue list */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 20 }}>
        {isLoading ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {[...Array(8)].map((_, i) => <div key={i} className="skeleton" style={{ height: 80, borderRadius: 'var(--radius)' }} />)}
          </div>
        ) : error ? (
          <div className="empty-state"><RefreshCw size={24} /><p>Failed to load queue.</p></div>
        ) : queue.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon"><Brain size={28} /></div>
            <h5>Queue is empty</h5>
            <p>
              Queries flagged as low-confidence, zero-coverage, or highly unverified<br />
              are added here automatically after each /api/research/ask call.
            </p>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {queue.map((item, i) => (
              <div key={item.id ?? i} className="card" style={{ padding: '12px 16px' }}>
                <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 8 }}>
                  <p style={{ margin: 0, fontWeight: 500, fontSize: '0.88rem', color: 'var(--text-primary)', flex: 1, lineHeight: 1.4 }}>
                    {item.query}
                  </p>
                  <SignalBadge signal={item.signal} />
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <PriorityBar value={item.priority} />
                  <div style={{ display: 'flex', gap: 16, fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                    {item.confidence != null && <span>Confidence: {Math.round(item.confidence * 100)}%</span>}
                    {item.paper_count != null && <span>Papers: {item.paper_count}</span>}
                    {item.unverified_pct != null && <span>Unverified: {Math.round(item.unverified_pct)}%</span>}
                    {item.created_at && <span style={{ marginLeft: 'auto' }}>{new Date(item.created_at).toLocaleString()}</span>}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
