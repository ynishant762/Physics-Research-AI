import React, { useState } from 'react'
import { ShieldCheck, AlertTriangle, CheckCircle, XCircle, HelpCircle, Info } from 'lucide-react'
import { verifyClaim } from '../utils/api'
import toast from 'react-hot-toast'

const VERDICT_CONFIG = {
  VERIFIED:     { label: 'Verified',     icon: CheckCircle, className: 'verified',     color: 'var(--green)' },
  CONTRADICTED: { label: 'Contradicted', icon: XCircle,     className: 'contradicted', color: 'var(--red)' },
  UNCERTAIN:    { label: 'Uncertain',    icon: HelpCircle,  className: 'uncertain',    color: 'var(--yellow)' },
  UNSUPPORTED:  { label: 'Unsupported',  icon: Info,        className: 'unsupported',  color: 'var(--text-muted)' },
}

const EXAMPLES = [
  'The speed of light in vacuum is approximately 3 × 10⁸ m/s',
  'Quantum entanglement allows faster-than-light communication',
  'Black holes have a temperature inversely proportional to their mass',
  'The uncertainty principle states Δx·Δp ≥ ℏ/2',
]

function SkeletonLoader() {
  return (
    <div className="card animate-fadeIn">
      <div className="skeleton-line mid" style={{ marginBottom: 16, height: 28 }} />
      <div className="skeleton-line wide" style={{ marginBottom: 8, height: 8 }} />
      <div className="skeleton-line wide" style={{ marginBottom: 20 }} />
      <div className="skeleton-line short" style={{ marginBottom: 8 }} />
      <div className="skeleton-line mid" />
    </div>
  )
}

export default function VerificationPage() {
  const [claim, setClaim] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  const handleVerify = async () => {
    if (!claim.trim()) { toast.error('Enter a claim to verify'); return }
    setLoading(true); setError(null); setResult(null)
    try {
      const data = await verifyClaim(claim)
      setResult(data)
    } catch (e) {
      setError(e.message || 'Verification failed')
    } finally {
      setLoading(false)
    }
  }

  const verdict = result?.verdict?.toUpperCase()
  const config = VERDICT_CONFIG[verdict] || VERDICT_CONFIG.UNCERTAIN
  const VerdictIcon = config.icon
  const confidence = result?.confidence_score ?? result?.confidence ?? null

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Claim <span>Verification</span></h1>
        <p className="page-subtitle">Verify physics claims, equations, and statements against scientific knowledge</p>
      </div>

      <div className="card mb-6">
        <div className="form-group">
          <label className="form-label">Physics Claim or Equation</label>
          <textarea
            className="textarea"
            style={{ minHeight: 100, fontSize: 14 }}
            placeholder="Enter a physics claim, equation, or statement to verify..."
            value={claim}
            onChange={e => setClaim(e.target.value)}
          />
        </div>

        <div style={{ marginBottom: 16 }}>
          <div className="section-label">Quick examples</div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {EXAMPLES.map((ex, i) => (
              <button
                key={i}
                className="btn btn-ghost"
                style={{ fontSize: 11, padding: '4px 10px', textAlign: 'left', border: '1px solid var(--border)' }}
                onClick={() => setClaim(ex)}
              >
                {ex.slice(0, 50)}...
              </button>
            ))}
          </div>
        </div>

        <button className="btn btn-primary" onClick={handleVerify} disabled={loading || !claim.trim()}>
          {loading
            ? <><ShieldCheck size={14} style={{ animation: 'pulse 1s infinite' }} /> Verifying...</>
            : <><ShieldCheck size={14} /> Verify Claim</>
          }
        </button>
      </div>

      {loading && <SkeletonLoader />}

      {error && !loading && (
        <div className="error-card">
          <AlertTriangle size={20} />
          <p>{error}</p>
          <button className="btn btn-secondary btn-sm" onClick={handleVerify}>Retry</button>
        </div>
      )}

      {!loading && !error && result && (
        <div className="animate-slideUp space-y">
          {/* Verdict card */}
          <div className="card">
            <div style={{ marginBottom: 16, fontSize: 13, color: 'var(--text-muted)', fontStyle: 'italic', borderLeft: '3px solid var(--border)', paddingLeft: 12 }}>
              "{result.claim || claim}"
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 14, marginBottom: 20 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <VerdictIcon size={22} color={config.color} />
                <span className={`verdict-badge ${config.className}`}>{config.label}</span>
              </div>
              {confidence !== null && (
                <div style={{ flex: 1, maxWidth: 260 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>
                    <span>Confidence</span>
                    <span style={{ color: 'var(--text-primary)', fontFamily: 'var(--mono)' }}>
                      {Math.round(confidence * 100)}%
                    </span>
                  </div>
                  <div className="confidence-bar-wrap">
                    <div
                      className="confidence-bar"
                      style={{
                        width: `${Math.round(confidence * 100)}%`,
                        background: verdict === 'CONTRADICTED'
                          ? 'linear-gradient(90deg, var(--red), var(--orange))'
                          : verdict === 'VERIFIED'
                            ? 'linear-gradient(90deg, var(--green), var(--cyan))'
                            : 'linear-gradient(90deg, var(--yellow), var(--orange))'
                      }}
                    />
                  </div>
                </div>
              )}
            </div>

            {result.reasoning && (
              <div style={{ marginBottom: 16 }}>
                <div className="section-label">Reasoning</div>
                <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.8 }}>{result.reasoning}</p>
              </div>
            )}

            {result.explanation && !result.reasoning && (
              <div style={{ marginBottom: 16 }}>
                <div className="section-label">Explanation</div>
                <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.8 }}>{result.explanation}</p>
              </div>
            )}
          </div>

          {/* Related laws */}
          {(result.related_laws || result.related_principles)?.length > 0 && (
            <div className="card">
              <div className="section-label">Related Laws & Principles</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                {(result.related_laws || result.related_principles).map((law, i) => (
                  <span key={i} className="badge badge-accent">{law}</span>
                ))}
              </div>
            </div>
          )}

          {/* Supporting evidence */}
          {result.supporting_evidence?.length > 0 && (
            <div className="card">
              <div className="section-label">Supporting Evidence</div>
              <div className="space-y-sm">
                {result.supporting_evidence.map((ev, i) => (
                  <div key={i} style={{ display: 'flex', gap: 10, fontSize: 13 }}>
                    <CheckCircle size={13} color="var(--green)" style={{ marginTop: 2, flexShrink: 0 }} />
                    <span style={{ color: 'var(--text-secondary)' }}>{ev}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Contradicting evidence */}
          {result.contradicting_evidence?.length > 0 && (
            <div className="card">
              <div className="section-label">Contradicting Evidence</div>
              <div className="space-y-sm">
                {result.contradicting_evidence.map((ev, i) => (
                  <div key={i} style={{ display: 'flex', gap: 10, fontSize: 13 }}>
                    <XCircle size={13} color="var(--red)" style={{ marginTop: 2, flexShrink: 0 }} />
                    <span style={{ color: 'var(--text-secondary)' }}>{ev}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {!loading && !error && !result && (
        <div className="card">
          <div className="empty-state">
            <ShieldCheck size={36} className="empty-state-icon" />
            <div className="empty-state-title">Verification ready</div>
            <div className="empty-state-desc">Enter any physics claim, equation, or statement. The AI will cross-reference it against scientific knowledge.</div>
          </div>
        </div>
      )}
    </div>
  )
}
