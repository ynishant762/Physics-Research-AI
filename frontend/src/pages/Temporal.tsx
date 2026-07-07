import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Clock, RefreshCw, Search } from 'lucide-react'

const API_BASE = 'http://localhost:8000'

const TRACKED_TOPICS = [
  'hubble constant', 'dark matter', 'neutron star', 'cosmological constant',
  'black hole', 'higgs mass', 'muon g-2', 'quantum gravity',
  'superconductivity tc', 'neutrino mass',
]

const CHANGE_COLORS: Record<string, string> = {
  paradigm_shift: '#e85555',
  revision: '#e8a31e',
  refinement: 'var(--accent)',
  new_finding: '#4caf7d',
  confirmation: 'var(--text-muted)',
}

interface EvolutionEntry {
  topic: string
  concept: string | null
  year: number | null
  consensus_description: string | null
  source_paper_id: string | null
  change_type: string | null
  created_at: string | null
}

interface TemporalData {
  topic: string
  evolution: EvolutionEntry[]
  summary: string
  active_topics?: Array<{ topic: string; last_change: string; change_count: number }>
  error?: string
}

function ChangeTypeBadge({ type }: { type: string | null }) {
  const color = CHANGE_COLORS[type ?? ''] ?? 'var(--text-muted)'
  return (
    <span style={{
      display: 'inline-block', padding: '1px 8px', borderRadius: 99,
      border: `1px solid ${color}`, color, fontSize: '0.68rem', fontWeight: 600,
    }}>
      {(type ?? 'unknown').replace(/_/g, ' ')}
    </span>
  )
}

function TimelineEntry({ entry }: { entry: EvolutionEntry }) {
  const color = CHANGE_COLORS[entry.change_type ?? ''] ?? 'var(--border)'
  return (
    <div style={{ display: 'flex', gap: 16, position: 'relative' }}>
      {/* Timeline dot */}
      <div style={{ flexShrink: 0, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <div style={{ width: 10, height: 10, borderRadius: '50%', background: color, border: '2px solid var(--bg-base)', marginTop: 4 }} />
        <div style={{ flex: 1, width: 1, background: 'var(--border)', marginTop: 4 }} />
      </div>
      {/* Content */}
      <div style={{ flex: 1, paddingBottom: 20 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
          {entry.year && <span style={{ fontWeight: 700, fontSize: '0.85rem', color: 'var(--text-primary)' }}>{entry.year}</span>}
          <ChangeTypeBadge type={entry.change_type} />
          {entry.concept && <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{entry.concept}</span>}
        </div>
        {entry.consensus_description && (
          <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            {entry.consensus_description}
          </p>
        )}
        {entry.source_paper_id && (
          <div style={{ marginTop: 4, fontSize: '0.7rem', color: 'var(--text-muted)' }}>
            Source: {entry.source_paper_id.slice(0, 40)}
          </div>
        )}
      </div>
    </div>
  )
}

export default function Temporal() {
  const [selectedTopic, setSelectedTopic] = useState('hubble constant')
  const [customTopic, setCustomTopic] = useState('')

  const activeTopic = customTopic.trim() || selectedTopic

  const { data, isLoading, error } = useQuery<TemporalData>({
    queryKey: ['temporal', activeTopic],
    queryFn: () => fetch(`${API_BASE}/api/research/temporal/${encodeURIComponent(activeTopic)}`).then(r => r.json()),
    retry: 1,
    enabled: !!activeTopic,
  })

  const evolution: EvolutionEntry[] = data?.evolution ?? []
  const sorted = [...evolution].sort((a, b) => (b.year ?? 0) - (a.year ?? 0))

  return (
    <div style={{ height: '100%', display: 'flex', overflow: 'hidden' }}>
      {/* Left panel — topic picker */}
      <div style={{
        width: 220, flexShrink: 0, borderRight: '1px solid var(--border)',
        background: 'var(--bg-elevated)', display: 'flex', flexDirection: 'column', overflow: 'hidden',
      }}>
        <div style={{ padding: '14px 16px', borderBottom: '1px solid var(--border)' }}>
          <h3 style={{ margin: 0, fontSize: '0.85rem', fontWeight: 600 }}>Tracked Topics</h3>
        </div>
        <div style={{ flex: 1, overflowY: 'auto', padding: '8px 0' }}>
          {TRACKED_TOPICS.map(t => (
            <button
              key={t}
              onClick={() => { setSelectedTopic(t); setCustomTopic('') }}
              style={{
                width: '100%', textAlign: 'left', padding: '8px 16px',
                background: selectedTopic === t && !customTopic ? 'var(--accent-dim)' : 'transparent',
                color: selectedTopic === t && !customTopic ? 'var(--accent)' : 'var(--text-secondary)',
                border: 'none', cursor: 'pointer', fontSize: '0.82rem', fontWeight: 500,
                transition: 'background var(--transition), color var(--transition)',
                textTransform: 'capitalize',
              }}
            >
              {t}
            </button>
          ))}
        </div>
        <div style={{ padding: '12px 16px', borderTop: '1px solid var(--border)' }}>
          <label style={{ fontSize: '0.72rem', color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Custom topic</label>
          <div style={{ display: 'flex', gap: 6 }}>
            <input
              className="form-control"
              style={{ flex: 1, height: 30, fontSize: '0.8rem', padding: '4px 8px' }}
              placeholder="e.g. dark energy"
              value={customTopic}
              onChange={e => setCustomTopic(e.target.value)}
            />
            <button className="btn btn-ghost btn-sm" style={{ padding: '0 8px' }}>
              <Search size={13} />
            </button>
          </div>
        </div>
      </div>

      {/* Right panel — timeline */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
        <div style={{ padding: '14px 20px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)', flexShrink: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Clock size={16} style={{ color: 'var(--accent)' }} />
            <h2 style={{ margin: 0, fontSize: '1rem', fontWeight: 600, textTransform: 'capitalize' }}>{activeTopic}</h2>
            {isLoading && <div className="pai-spinner" style={{ width: 14, height: 14, borderWidth: 2 }} />}
          </div>
          {data?.summary && (
            <p style={{ margin: '6px 0 0', fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              {data.summary}
            </p>
          )}
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: '24px 28px' }}>
          {isLoading ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              {[...Array(5)].map((_, i) => <div key={i} className="skeleton" style={{ height: 80 }} />)}
            </div>
          ) : error || data?.error ? (
            <div className="empty-state"><RefreshCw size={24} /><p>Failed to load evolution data.</p></div>
          ) : sorted.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon"><Clock size={28} /></div>
              <h5>No evolution data yet</h5>
              <p>Papers on this topic will be tracked as they are ingested.</p>
            </div>
          ) : (
            <div>
              <div style={{ marginBottom: 16, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                {Object.entries(CHANGE_COLORS).map(([t, c]) => (
                  <span key={t} style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                    <span style={{ width: 8, height: 8, borderRadius: '50%', background: c, display: 'inline-block' }} />
                    {t.replace(/_/g, ' ')}
                  </span>
                ))}
              </div>
              {sorted.map((entry, i) => (
                <TimelineEntry key={i} entry={entry} />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
