import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Atom, Sparkles, FlaskConical, ChevronDown, ChevronUp } from 'lucide-react'
import { api } from '@/api'
import type { Hypothesis, Frontier } from '@/types'

type StatusFilter = 'all' | 'generated' | 'validated' | 'refuted'

// ── Confidence badge color ─────────────────────────────────────────────────────
function confidenceBadgeClass(confidence: number): string {
  if (confidence >= 0.7) return 'badge-success'
  if (confidence >= 0.4) return 'badge-warning'
  return 'badge-muted'
}

// ── Hypothesis card in the list ────────────────────────────────────────────────
function HypothesisCard({ hyp }: { hyp: Hypothesis }) {
  const [expanded, setExpanded] = useState(false)
  const text = hyp.hypothesis ?? ''
  const isLong = text.length > 150
  const displayText = expanded || !isLong ? text : text.slice(0, 150) + '…'

  const conf = hyp.confidence ?? 0
  const statusClass =
    hyp.status === 'validated'
      ? 'badge-success'
      : hyp.status === 'refuted'
      ? 'badge-danger'
      : 'badge-muted'

  return (
    <div className="card p-3 mb-2 card-hover">
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10, marginBottom: 10 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <p
            style={{
              fontSize: '0.875rem',
              color: 'var(--text-primary)',
              lineHeight: 1.6,
              margin: 0,
            }}
          >
            {displayText}
            {isLong && (
              <button
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--accent)',
                  fontSize: '0.78rem',
                  cursor: 'pointer',
                  marginLeft: 6,
                  padding: 0,
                }}
                onClick={() => setExpanded((v) => !v)}
              >
                {expanded ? 'less' : 'more'}
              </button>
            )}
          </p>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 4, alignItems: 'flex-end', flexShrink: 0 }}>
          {conf > 0 && (
            <span
              className={`badge ${confidenceBadgeClass(conf)}`}
              style={{ fontSize: '0.70rem', whiteSpace: 'nowrap' }}
            >
              {Math.round(conf * 100)}% conf.
            </span>
          )}
          {hyp.status && (
            <span className={`badge ${statusClass}`} style={{ fontSize: '0.70rem', textTransform: 'capitalize' }}>
              {hyp.status}
            </span>
          )}
          {hyp.testability && (
            <span className="badge badge-muted" style={{ fontSize: '0.70rem' }}>
              {hyp.testability}
            </span>
          )}
        </div>
      </div>

      {/* Concept chips */}
      {(hyp.concept_a || hyp.concept_b) && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {hyp.concept_a && (
            <span className="badge badge-accent" style={{ fontSize: '0.68rem' }}>
              {hyp.concept_a}
            </span>
          )}
          {hyp.concept_b && (
            <span className="badge badge-accent" style={{ fontSize: '0.68rem' }}>
              {hyp.concept_b}
            </span>
          )}
        </div>
      )}
    </div>
  )
}

// ── Frontier card (horizontal scroll) ─────────────────────────────────────────
function FrontierCard({
  frontier,
  onClick,
}: {
  frontier: Frontier
  onClick: () => void
}) {
  return (
    <div
      className="card card-hover p-3"
      style={{
        minWidth: 240,
        maxWidth: 260,
        cursor: 'pointer',
        flexShrink: 0,
      }}
      onClick={onClick}
    >
      <div
        style={{
          fontWeight: 600,
          fontSize: '0.875rem',
          color: 'var(--text-primary)',
          marginBottom: 6,
          lineHeight: 1.35,
        }}
      >
        {frontier.area}
      </div>
      <p
        style={{
          fontSize: '0.78rem',
          color: 'var(--text-secondary)',
          margin: '0 0 10px',
          lineHeight: 1.5,
          display: '-webkit-box',
          WebkitLineClamp: 2,
          WebkitBoxOrient: 'vertical',
          overflow: 'hidden',
        }}
      >
        {frontier.description}
      </p>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 8 }}>
        {frontier.domains?.map((d) => (
          <span key={d} className="badge badge-muted" style={{ fontSize: '0.65rem' }}>
            {d}
          </span>
        ))}
      </div>
      {Array.isArray(frontier.open_questions) && frontier.open_questions.length > 0 && (
        <div style={{ fontSize: '0.70rem', color: 'var(--text-muted)' }}>
          {frontier.open_questions.length} open question{frontier.open_questions.length !== 1 ? 's' : ''}
        </div>
      )}
    </div>
  )
}

// ── Main component ─────────────────────────────────────────────────────────────
export default function Hypotheses() {
  const queryClient = useQueryClient()
  const [conceptA, setConceptA] = useState('')
  const [conceptB, setConceptB] = useState('')
  const [context, setContext] = useState('')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [generatedResult, setGeneratedResult] = useState<Hypothesis | null>(null)

  // Load frontiers
  const { data: frontiersData } = useQuery({
    queryKey: ['discovery', 'frontiers'],
    queryFn: () => api.discovery.frontiers(),
    staleTime: 300_000,
  })
  const frontiers: Frontier[] = frontiersData?.frontiers ?? []

  // Load hypotheses list
  const { data: hypothesesData, isLoading: listLoading } = useQuery({
    queryKey: ['discovery', 'hypotheses', statusFilter],
    queryFn: () =>
      api.discovery.hypotheses(
        statusFilter === 'all' ? undefined : statusFilter,
        50,
      ),
    staleTime: 30_000,
  })
  const hypotheses: Hypothesis[] = hypothesesData?.hypotheses ?? []

  // Generate mutation
  const generateMutation = useMutation({
    mutationFn: () =>
      api.discovery.generate(conceptA.trim(), conceptB.trim(), context || undefined, true),
    onSuccess: (data) => {
      setGeneratedResult(data)
      queryClient.invalidateQueries({ queryKey: ['discovery', 'hypotheses'] })
    },
  })

  // Fill concept inputs from a frontier
  const handleFrontierClick = (frontier: Frontier) => {
    const parts = frontier.area.split(' and ')
    if (parts.length >= 2) {
      setConceptA(parts[0].trim())
      setConceptB(parts[1].trim())
    } else {
      setConceptA(frontier.area)
      setConceptB('')
    }
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const statusTabs: Array<{ key: StatusFilter; label: string }> = [
    { key: 'all', label: 'All' },
    { key: 'generated', label: 'Generated' },
    { key: 'validated', label: 'Validated' },
    { key: 'refuted', label: 'Refuted' },
  ]

  const conf = generatedResult?.confidence ?? 0

  return (
    <div className="page-content">
      <div className="mb-4">
        <h4 className="page-title mb-0">Hypothesis Discovery</h4>
        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>
          Generate novel research hypotheses by connecting physics concepts
        </div>
      </div>

      {/* ── 1. GENERATE section ─────────────────────────────────────────────── */}
      <div className="card p-4 mb-4">
        <div className="section-title mb-3" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Sparkles size={13} />
          Generate Hypothesis
        </div>

        <div className="row g-3 mb-3">
          <div className="col-sm-6">
            <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Concept A *
            </label>
            <input
              className="form-control"
              placeholder="e.g. Quantum entanglement"
              value={conceptA}
              onChange={(e) => setConceptA(e.target.value)}
            />
          </div>
          <div className="col-sm-6">
            <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Concept B *
            </label>
            <input
              className="form-control"
              placeholder="e.g. Black hole thermodynamics"
              value={conceptB}
              onChange={(e) => setConceptB(e.target.value)}
            />
          </div>
        </div>

        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Context (optional)
          </label>
          <textarea
            className="form-control"
            rows={2}
            placeholder="Any background context or constraints for the hypothesis generation…"
            value={context}
            onChange={(e) => setContext(e.target.value)}
          />
        </div>

        <button
          className="btn btn-primary"
          onClick={() => generateMutation.mutate()}
          disabled={generateMutation.isPending || !conceptA.trim() || !conceptB.trim()}
          style={{ display: 'flex', alignItems: 'center', gap: 6 }}
        >
          <Sparkles size={14} />
          {generateMutation.isPending ? 'Generating…' : 'Generate Hypothesis'}
        </button>

        {generateMutation.isError && (
          <div
            className="mt-3 p-3"
            style={{ borderRadius: 'var(--radius-sm)', background: 'rgba(248,81,73,0.08)', border: '1px solid var(--danger)' }}
          >
            <span style={{ color: 'var(--danger)', fontSize: '0.875rem' }}>
              {(generateMutation.error as Error).message}
            </span>
          </div>
        )}

        {/* Generated result */}
        {!generateMutation.isPending && generatedResult && (
          <div
            className="mt-4 card p-4"
            style={{
              borderLeft: `4px solid ${conf >= 0.7 ? 'var(--success)' : conf >= 0.4 ? 'var(--warning)' : 'var(--border)'}`,
              background: 'var(--bg-elevated)',
            }}
          >
            <p
              style={{
                fontSize: '1rem',
                fontWeight: 500,
                color: 'var(--text-primary)',
                lineHeight: 1.65,
                marginBottom: 14,
              }}
            >
              {generatedResult.hypothesis}
            </p>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
              {conf > 0 && (
                <span className={`badge ${confidenceBadgeClass(conf)}`}>
                  {Math.round(conf * 100)}% confidence
                </span>
              )}
              {generatedResult.testability && (
                <span className="badge badge-muted">
                  Testability: {generatedResult.testability}
                </span>
              )}
              {generatedResult.status && (
                <span className="badge badge-muted" style={{ textTransform: 'capitalize' }}>
                  {generatedResult.status}
                </span>
              )}
            </div>

            {(generatedResult.novelty != null ||
              generatedResult.feasibility != null ||
              generatedResult.impact != null) && (
              <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                {generatedResult.novelty != null && (
                  <div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 2 }}>
                      Novelty
                    </div>
                    <div style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                      {Math.round(generatedResult.novelty * 100)}%
                    </div>
                  </div>
                )}
                {generatedResult.feasibility != null && (
                  <div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 2 }}>
                      Feasibility
                    </div>
                    <div style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                      {Math.round(generatedResult.feasibility * 100)}%
                    </div>
                  </div>
                )}
                {generatedResult.impact != null && (
                  <div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 2 }}>
                      Impact
                    </div>
                    <div style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                      {Math.round(generatedResult.impact * 100)}%
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* ── 2. FRONTIERS section ─────────────────────────────────────────────── */}
      {frontiers.length > 0 && (
        <div className="mb-4">
          <div className="section-title mb-3" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Atom size={13} />
            Research Frontiers
          </div>
          <div
            style={{
              display: 'flex',
              gap: 12,
              overflowX: 'auto',
              paddingBottom: 8,
              scrollbarWidth: 'thin',
            }}
          >
            {frontiers.map((frontier, i) => (
              <FrontierCard
                key={frontier.area + i}
                frontier={frontier}
                onClick={() => handleFrontierClick(frontier)}
              />
            ))}
          </div>
        </div>
      )}

      {/* ── 3. HYPOTHESES LIST ───────────────────────────────────────────────── */}
      <div>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            marginBottom: 12,
          }}
        >
          <div className="section-title mb-0" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <FlaskConical size={13} />
            Hypotheses
          </div>

          {/* Status filter tabs */}
          <div style={{ display: 'flex', gap: 2 }}>
            {statusTabs.map(({ key, label }) => (
              <button
                key={key}
                className={`btn btn-sm ${statusFilter === key ? 'btn-primary' : 'btn-ghost'}`}
                onClick={() => setStatusFilter(key)}
                style={{ fontSize: '0.78rem' }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Loading */}
        {listLoading && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {[1, 2, 3].map((i) => (
              <div key={i} className="card p-3" style={{ opacity: 0.5 }}>
                <div style={{ height: 14, width: '80%', background: 'var(--border)', borderRadius: 4, marginBottom: 8 }} />
                <div style={{ height: 12, width: '50%', background: 'var(--border)', borderRadius: 4 }} />
              </div>
            ))}
          </div>
        )}

        {/* Empty state */}
        {!listLoading && hypotheses.length === 0 && (
          <div className="empty-state">
            <FlaskConical size={36} className="empty-icon" />
            <h5>No hypotheses yet</h5>
            <p>
              {statusFilter === 'all'
                ? 'Generate your first hypothesis by connecting two physics concepts above.'
                : `No ${statusFilter} hypotheses found.`}
            </p>
          </div>
        )}

        {/* Hypothesis cards */}
        {!listLoading && hypotheses.length > 0 && (
          <div>
            {hypotheses.map((hyp, i) => (
              <HypothesisCard key={hyp.id ?? i} hyp={hyp} />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
