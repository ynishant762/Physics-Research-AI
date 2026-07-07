import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { ShieldCheck, FileText, BarChart2, ChevronDown, ChevronUp } from 'lucide-react'
import { api } from '@/api'

type ActiveTab = 'claim' | 'paper' | 'consistency'

// ── Verdict helpers ────────────────────────────────────────────────────────────
function verdictBadgeClass(verdict: string): string {
  if (verdict === 'supported') return 'badge-success'
  if (verdict === 'contradicted') return 'badge-danger'
  return 'badge-warning'
}

function verdictBarColor(verdict: string): string {
  if (verdict === 'supported') return 'var(--success)'
  if (verdict === 'contradicted') return 'var(--danger)'
  return 'var(--warning)'
}

// ── Evidence score bar ─────────────────────────────────────────────────────────
function ScoreBar({
  score,
  color,
}: {
  score: number
  color: string
}) {
  const pct = Math.round(Math.min(1, Math.max(0, score)) * 100)
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
      <div
        style={{
          flex: 1,
          height: 8,
          background: 'var(--border)',
          borderRadius: 4,
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            width: `${pct}%`,
            height: '100%',
            background: color,
            borderRadius: 4,
            transition: 'width 0.4s ease',
          }}
        />
      </div>
      <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', minWidth: 34 }}>
        {pct}%
      </span>
    </div>
  )
}

// ── VERIFY CLAIM tab ──────────────────────────────────────────────────────────
function VerifyClaimTab() {
  const [claim, setClaim] = useState('')
  const [context, setContext] = useState('')
  const [nEvidence, setNEvidence] = useState(5)

  const mutation = useMutation({
    mutationFn: () =>
      api.verification.claim(claim, context || undefined, nEvidence),
  })

  const data = mutation.data as Record<string, unknown> | undefined

  const verdict = (data?.verdict as string) ?? ''
  const score = (data?.evidence_score as number) ?? 0
  const evidence: Array<{
    title?: string
    source?: string
    direction?: string
    excerpt?: string
    paper_title?: string
  }> = Array.isArray(data?.evidence) ? (data!.evidence as typeof evidence) : []

  return (
    <div>
      <div className="card p-3 mb-3">
        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Claim *
          </label>
          <textarea
            className="form-control"
            rows={3}
            placeholder="Enter a scientific claim to verify, e.g. 'Quantum entanglement allows faster-than-light communication'…"
            value={claim}
            onChange={(e) => setClaim(e.target.value)}
          />
        </div>

        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Context (optional)
          </label>
          <textarea
            className="form-control"
            rows={2}
            placeholder="Provide background context to improve accuracy…"
            value={context}
            onChange={(e) => setContext(e.target.value)}
          />
        </div>

        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Evidence sources: {nEvidence}
          </label>
          <input
            type="range"
            className="form-range"
            min={1}
            max={10}
            value={nEvidence}
            onChange={(e) => setNEvidence(Number(e.target.value))}
          />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.70rem', color: 'var(--text-muted)' }}>
            <span>1</span>
            <span>10</span>
          </div>
        </div>

        <button
          className="btn btn-primary"
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending || !claim.trim()}
        >
          {mutation.isPending ? 'Verifying…' : (
            <>
              <ShieldCheck size={14} style={{ marginRight: 6 }} />
              Verify Claim
            </>
          )}
        </button>
      </div>

      {mutation.isError && (
        <div className="card p-3 mb-3" style={{ border: '1px solid var(--danger)', background: 'rgba(248,81,73,0.08)' }}>
          <span style={{ color: 'var(--danger)', fontSize: '0.875rem' }}>
            {(mutation.error as Error).message}
          </span>
        </div>
      )}

      {data && !mutation.isPending && (
        <div className="card p-4">
          {/* Verdict + score */}
          <div className="mb-4">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12 }}>
              <span className={`badge ${verdictBadgeClass(verdict)}`} style={{ fontSize: '0.82rem', padding: '5px 10px', textTransform: 'capitalize' }}>
                {verdict || 'unknown'}
              </span>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Evidence Score</span>
            </div>
            <ScoreBar score={score} color={verdictBarColor(verdict)} />
          </div>

          {/* Evidence list */}
          {evidence.length > 0 && (
            <div>
              <div className="section-title mb-2">Supporting Evidence</div>
              {evidence.map((ev, i) => {
                const dir = ev.direction ?? 'neutral'
                const dirClass =
                  dir === 'supports' ? 'badge-success'
                    : dir === 'contradicts' ? 'badge-danger'
                    : 'badge-muted'
                return (
                  <div
                    key={i}
                    className="card p-3 mb-2"
                    style={{ borderLeft: `3px solid ${dir === 'supports' ? 'var(--success)' : dir === 'contradicts' ? 'var(--danger)' : 'var(--border)'}` }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                      <span style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--text-primary)', flex: 1 }}>
                        {ev.title ?? ev.paper_title ?? ev.source ?? `Source ${i + 1}`}
                      </span>
                      <span className={`badge ${dirClass}`} style={{ textTransform: 'capitalize', flexShrink: 0 }}>
                        {dir}
                      </span>
                    </div>
                    {ev.excerpt && (
                      <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', margin: 0, lineHeight: 1.55 }}>
                        {ev.excerpt}
                      </p>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── VERIFY PAPER tab ───────────────────────────────────────────────────────────
function VerifyPaperTab() {
  const [text, setText] = useState('')
  const [title, setTitle] = useState('')
  const [maxClaims, setMaxClaims] = useState(10)
  const [nEvidence, setNEvidence] = useState(3)
  const [expandedIdx, setExpandedIdx] = useState<number | null>(null)

  const mutation = useMutation({
    mutationFn: () =>
      api.verification.paper(text, title || undefined, maxClaims, nEvidence),
  })

  const data = mutation.data as Record<string, unknown> | undefined
  const claims: Array<{
    claim?: string
    verdict?: string
    evidence_score?: number
    evidence_count?: number
    evidence?: unknown[]
  }> = Array.isArray(data?.claims) ? (data!.claims as typeof claims) : []

  return (
    <div>
      <div className="card p-3 mb-3">
        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Paper Title (optional)
          </label>
          <input
            className="form-control"
            placeholder="Title of the paper being analyzed…"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
          />
        </div>

        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Paper Text *
          </label>
          <textarea
            className="form-control"
            rows={6}
            placeholder="Paste the paper abstract or full text here…"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <div className="row g-3 mb-3">
          <div className="col-sm-6">
            <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Max Claims: {maxClaims}
            </label>
            <input
              type="range"
              className="form-range"
              min={5}
              max={20}
              value={maxClaims}
              onChange={(e) => setMaxClaims(Number(e.target.value))}
            />
          </div>
          <div className="col-sm-6">
            <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Evidence per claim: {nEvidence}
            </label>
            <input
              type="range"
              className="form-range"
              min={1}
              max={5}
              value={nEvidence}
              onChange={(e) => setNEvidence(Number(e.target.value))}
            />
          </div>
        </div>

        <button
          className="btn btn-primary"
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending || !text.trim()}
        >
          {mutation.isPending ? 'Analyzing…' : (
            <>
              <FileText size={14} style={{ marginRight: 6 }} />
              Analyze Paper
            </>
          )}
        </button>
      </div>

      {mutation.isError && (
        <div className="card p-3 mb-3" style={{ border: '1px solid var(--danger)', background: 'rgba(248,81,73,0.08)' }}>
          <span style={{ color: 'var(--danger)', fontSize: '0.875rem' }}>
            {(mutation.error as Error).message}
          </span>
        </div>
      )}

      {!mutation.isPending && claims.length > 0 && (
        <div className="card p-0" style={{ overflow: 'hidden' }}>
          <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border)', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span className="section-title mb-0">
              {claims.length} Claim{claims.length !== 1 ? 's' : ''} Analyzed
            </span>
          </div>
          {claims.map((cl, i) => {
            const verdict = cl.verdict ?? 'unknown'
            const score = cl.evidence_score ?? 0
            const claimText = cl.claim ?? ''
            const isExpanded = expandedIdx === i
            const evidenceCount = cl.evidence_count ?? (Array.isArray(cl.evidence) ? cl.evidence.length : 0)

            return (
              <div
                key={i}
                style={{ borderBottom: '1px solid var(--border)', padding: '12px 16px' }}
              >
                <div style={{ display: 'flex', alignItems: 'flex-start', gap: 10 }}>
                  <span
                    className={`badge ${verdictBadgeClass(verdict)}`}
                    style={{ flexShrink: 0, marginTop: 2, textTransform: 'capitalize', fontSize: '0.70rem' }}
                  >
                    {verdict}
                  </span>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontSize: '0.875rem', color: 'var(--text-primary)', lineHeight: 1.5, marginBottom: 8 }}>
                      {isExpanded
                        ? claimText
                        : claimText.length > 140
                        ? claimText.slice(0, 140) + '…'
                        : claimText}
                      {claimText.length > 140 && (
                        <button
                          style={{ background: 'none', border: 'none', color: 'var(--accent)', fontSize: '0.78rem', cursor: 'pointer', marginLeft: 6, padding: 0 }}
                          onClick={() => setExpandedIdx(isExpanded ? null : i)}
                        >
                          {isExpanded ? 'less' : 'more'}
                        </button>
                      )}
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                      <div style={{ flex: 1, maxWidth: 240 }}>
                        <ScoreBar score={score} color={verdictBarColor(verdict)} />
                      </div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                        {evidenceCount} source{evidenceCount !== 1 ? 's' : ''}
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

// ── CONSISTENCY tab ────────────────────────────────────────────────────────────
function ConsistencyTab() {
  const [text, setText] = useState('')

  const mutation = useMutation({
    mutationFn: () => api.verification.consistency(text),
  })

  const data = mutation.data as Record<string, unknown> | undefined

  const constantChecks: Array<{
    constant?: string
    name?: string
    expected?: string | number
    found?: string | number
    ok?: boolean
  }> = Array.isArray(data?.constant_checks) ? (data!.constant_checks as typeof constantChecks) : []

  const physicalBounds: Array<{
    check?: string
    description?: string
    ok?: boolean
    detail?: string
  }> = Array.isArray(data?.physical_bounds) ? (data!.physical_bounds as typeof physicalBounds) : []

  const oomEstimates: Array<{
    quantity?: string
    estimate?: string | number
    unit?: string
    notes?: string
  }> = Array.isArray(data?.order_of_magnitude) ? (data!.order_of_magnitude as typeof oomEstimates) : []

  return (
    <div>
      <div className="card p-3 mb-3">
        <div className="mb-3">
          <label className="form-label" style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Text to Check *
          </label>
          <textarea
            className="form-control"
            rows={6}
            placeholder="Paste equations, numerical claims, or physical derivations to check for consistency…"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>

        <button
          className="btn btn-primary"
          onClick={() => mutation.mutate()}
          disabled={mutation.isPending || !text.trim()}
        >
          {mutation.isPending ? 'Checking…' : (
            <>
              <BarChart2 size={14} style={{ marginRight: 6 }} />
              Check Consistency
            </>
          )}
        </button>
      </div>

      {mutation.isError && (
        <div className="card p-3 mb-3" style={{ border: '1px solid var(--danger)', background: 'rgba(248,81,73,0.08)' }}>
          <span style={{ color: 'var(--danger)', fontSize: '0.875rem' }}>
            {(mutation.error as Error).message}
          </span>
        </div>
      )}

      {data && !mutation.isPending && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Constant Checks */}
          {constantChecks.length > 0 && (
            <div className="card p-0" style={{ overflow: 'hidden' }}>
              <div style={{ padding: '10px 16px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)' }}>
                <div className="section-title mb-0">Constant Checks</div>
              </div>
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', fontSize: '0.84rem', borderCollapse: 'collapse' }}>
                  <thead>
                    <tr style={{ background: 'var(--bg-elevated)' }}>
                      {['Constant', 'Expected', 'Found', 'Status'].map((h) => (
                        <th key={h} style={{ padding: '8px 14px', textAlign: 'left', fontSize: '0.70rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', borderBottom: '1px solid var(--border)' }}>
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {constantChecks.map((row, i) => (
                      <tr key={i} style={{ borderBottom: '1px solid var(--border)' }}>
                        <td style={{ padding: '9px 14px', color: 'var(--text-primary)', fontFamily: 'monospace' }}>
                          {row.constant ?? row.name ?? '—'}
                        </td>
                        <td style={{ padding: '9px 14px', color: 'var(--text-secondary)', fontFamily: 'monospace' }}>
                          {row.expected ?? '—'}
                        </td>
                        <td style={{ padding: '9px 14px', color: 'var(--text-secondary)', fontFamily: 'monospace' }}>
                          {row.found ?? '—'}
                        </td>
                        <td style={{ padding: '9px 14px' }}>
                          <span className={`badge ${row.ok ? 'badge-success' : 'badge-danger'}`}>
                            {row.ok ? 'OK' : 'Mismatch'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Physical Bounds */}
          {physicalBounds.length > 0 && (
            <div className="card p-3">
              <div className="section-title mb-3">Physical Bounds</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {physicalBounds.map((b, i) => (
                  <div
                    key={i}
                    style={{
                      display: 'flex',
                      alignItems: 'flex-start',
                      gap: 10,
                      padding: '8px 0',
                      borderBottom: i < physicalBounds.length - 1 ? '1px solid var(--border)' : 'none',
                    }}
                  >
                    <span className={`badge ${b.ok ? 'badge-success' : 'badge-danger'}`} style={{ flexShrink: 0, marginTop: 2 }}>
                      {b.ok ? 'Pass' : 'Fail'}
                    </span>
                    <div>
                      <div style={{ fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)' }}>
                        {b.check ?? b.description ?? `Check ${i + 1}`}
                      </div>
                      {b.detail && (
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>{b.detail}</div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Order of Magnitude */}
          {oomEstimates.length > 0 && (
            <div className="card p-3">
              <div className="section-title mb-3">Order of Magnitude Estimates</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {oomEstimates.map((est, i) => (
                  <div
                    key={i}
                    style={{
                      display: 'flex',
                      alignItems: 'flex-start',
                      justifyContent: 'space-between',
                      gap: 12,
                      padding: '8px 0',
                      borderBottom: i < oomEstimates.length - 1 ? '1px solid var(--border)' : 'none',
                    }}
                  >
                    <div style={{ flex: 1 }}>
                      <div style={{ fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)' }}>
                        {est.quantity ?? `Quantity ${i + 1}`}
                      </div>
                      {est.notes && (
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>{est.notes}</div>
                      )}
                    </div>
                    <div style={{ textAlign: 'right', flexShrink: 0 }}>
                      <span style={{ fontFamily: 'monospace', fontSize: '0.875rem', color: 'var(--accent)', fontWeight: 600 }}>
                        {est.estimate ?? '—'}
                      </span>
                      {est.unit && (
                        <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginLeft: 4 }}>{est.unit}</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {constantChecks.length === 0 && physicalBounds.length === 0 && oomEstimates.length === 0 && (
            <div className="card p-4 text-center" style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
              No structured consistency data returned. Raw result may be in a different format.
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Main component ─────────────────────────────────────────────────────────────
export default function Verification() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('claim')

  const tabs: Array<{ key: ActiveTab; label: string; icon: React.ReactNode }> = [
    { key: 'claim', label: 'Verify Claim', icon: <ShieldCheck size={14} /> },
    { key: 'paper', label: 'Verify Paper', icon: <FileText size={14} /> },
    { key: 'consistency', label: 'Check Consistency', icon: <BarChart2 size={14} /> },
  ]

  return (
    <div className="page-content">
      <div className="mb-4">
        <h4 className="page-title mb-0">Verification</h4>
        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>
          Verify scientific claims and papers against the literature
        </div>
      </div>

      {/* Tab navigation */}
      <ul className="nav nav-tabs mb-4">
        {tabs.map(({ key, label, icon }) => (
          <li key={key} className="nav-item">
            <button
              className={`nav-link ${activeTab === key ? 'active' : ''}`}
              onClick={() => setActiveTab(key)}
              style={{ display: 'flex', alignItems: 'center', gap: 6 }}
            >
              {icon}
              {label}
            </button>
          </li>
        ))}
      </ul>

      {activeTab === 'claim' && <VerifyClaimTab />}
      {activeTab === 'paper' && <VerifyPaperTab />}
      {activeTab === 'consistency' && <ConsistencyTab />}
    </div>
  )
}
