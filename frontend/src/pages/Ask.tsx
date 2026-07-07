import { useState, useRef, useEffect, useCallback, type KeyboardEvent, type ChangeEvent } from 'react'
import { Send, AlertTriangle, CheckCircle, BookOpen, FlaskConical, Zap, GitBranch } from 'lucide-react'
import KatexRenderer from '@/components/ui/KatexRenderer'
import { useProjectStore } from '@/store'

const API_BASE = 'http://localhost:8000'

interface Paper {
  title?: string
  arxiv_id?: string
  year?: number
  authors?: string[]
}

interface AskResponse {
  answer: string
  intent: string
  confidence: number
  trustworthiness: string
  flags: string[]
  papers: Paper[]
  sources: {
    equations?: Array<{ latex?: string }>
    claims_checked?: number
    verdicts?: Record<string, number>
  }
  reasoning: {
    hops?: number
    sub_questions?: string[]
    consistency?: number
  }
  pipeline: string[]
  physics_engine?: {
    success?: boolean
    source?: string
    result?: Record<string, unknown>
  }
  error?: string
}

interface ChatEntry {
  role: 'user' | 'assistant'
  question?: string
  response?: AskResponse
  loading?: boolean
}

// ── Content renderer (handles LaTeX inline and display) ────────────────────────

function ContentRenderer({ text }: { text: string }) {
  const segments: Array<{ type: 'text' | 'display'; value: string }> = []
  const displayRe = /\$\$([\s\S]*?)\$\$/g
  let last = 0
  let m: RegExpExecArray | null
  while ((m = displayRe.exec(text)) !== null) {
    if (m.index > last) segments.push({ type: 'text', value: text.slice(last, m.index) })
    segments.push({ type: 'display', value: m[1] })
    last = m.index + m[0].length
  }
  if (last < text.length) segments.push({ type: 'text', value: text.slice(last) })

  return (
    <div>
      {segments.map((seg, i) => {
        if (seg.type === 'display') return <KatexRenderer key={i} latex={seg.value} displayMode />
        // handle inline $...$
        const inlineRe = /\$([^$\n]+?)\$/g
        const parts: React.ReactNode[] = []
        let tLast = 0
        let tm: RegExpExecArray | null
        while ((tm = inlineRe.exec(seg.value)) !== null) {
          if (tm.index > tLast) parts.push(<span key={`t${tLast}`}>{seg.value.slice(tLast, tm.index)}</span>)
          parts.push(<KatexRenderer key={`k${tm.index}`} latex={tm[1]} />)
          tLast = tm.index + tm[0].length
        }
        if (tLast < seg.value.length) parts.push(<span key="tail">{seg.value.slice(tLast)}</span>)
        return <p key={i} style={{ margin: '0 0 8px', whiteSpace: 'pre-wrap', lineHeight: 1.7 }}>{parts}</p>
      })}
    </div>
  )
}

// ── Confidence badge ───────────────────────────────────────────────────────────

function ConfidenceBadge({ confidence, trustworthiness }: { confidence: number; trustworthiness: string }) {
  const pct = Math.round(confidence * 100)
  const color =
    pct >= 70 ? 'var(--success)' :
    pct >= 40 ? 'var(--warning, #e8a31e)' :
    'var(--danger, #e85555)'
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: 5,
      padding: '2px 10px', borderRadius: 99,
      border: `1px solid ${color}`, color,
      fontSize: '0.73rem', fontWeight: 600,
    }}>
      {pct >= 70 ? <CheckCircle size={11} /> : <AlertTriangle size={11} />}
      {pct}% · {trustworthiness}
    </span>
  )
}

// ── Pipeline stages ────────────────────────────────────────────────────────────

function PipelinePill({ stage }: { stage: string }) {
  return (
    <span style={{
      display: 'inline-block', padding: '1px 8px', borderRadius: 99,
      background: 'var(--bg-card)', border: '1px solid var(--border)',
      fontSize: '0.68rem', color: 'var(--text-muted)', fontWeight: 500,
    }}>
      {stage}
    </span>
  )
}

// ── Response card ──────────────────────────────────────────────────────────────

function ResponseCard({ response }: { response: AskResponse }) {
  const { answer, intent, confidence, trustworthiness, flags, papers, sources, reasoning, pipeline } = response
  const equations = sources?.equations ?? []
  const subQuestions = reasoning?.sub_questions ?? []

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Answer */}
      <div style={{ lineHeight: 1.7, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
        <ContentRenderer text={answer} />
      </div>

      {/* Meta row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <ConfidenceBadge confidence={confidence} trustworthiness={trustworthiness} />
        <span style={{
          padding: '2px 10px', borderRadius: 99, fontSize: '0.72rem',
          background: 'var(--accent-dim)', color: 'var(--accent)', fontWeight: 500,
        }}>
          {intent}
        </span>
        {flags.map((f, i) => (
          <span key={i} style={{
            padding: '2px 8px', borderRadius: 99, fontSize: '0.72rem',
            background: 'rgba(232,85,85,0.12)', color: '#e85555', fontWeight: 500,
          }}>
            {f}
          </span>
        ))}
      </div>

      {/* Sub-questions (multi-hop) */}
      {subQuestions.length > 0 && (
        <div style={{ background: 'var(--bg-card)', borderRadius: 'var(--radius)', padding: '10px 14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8, color: 'var(--text-secondary)', fontSize: '0.78rem', fontWeight: 600 }}>
            <GitBranch size={13} /> Multi-hop reasoning ({reasoning.hops} hops)
          </div>
          {subQuestions.map((q, i) => (
            <div key={i} style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 3 }}>
              {i + 1}. {q}
            </div>
          ))}
        </div>
      )}

      {/* Cited equations */}
      {equations.length > 0 && (
        <div style={{ background: 'var(--bg-card)', borderRadius: 'var(--radius)', padding: '10px 14px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8, color: 'var(--text-secondary)', fontSize: '0.78rem', fontWeight: 600 }}>
            <Zap size={13} /> Equations used
          </div>
          {equations.slice(0, 4).map((eq, i) => (
            <div key={i} style={{ marginBottom: 4 }}>
              <KatexRenderer latex={eq.latex ?? ''} displayMode />
            </div>
          ))}
        </div>
      )}

      {/* Papers */}
      {papers.length > 0 && (
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8, color: 'var(--text-secondary)', fontSize: '0.78rem', fontWeight: 600 }}>
            <BookOpen size={13} /> {papers.length} cited paper{papers.length !== 1 ? 's' : ''}
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {papers.slice(0, 5).map((p, i) => (
              <div key={i} style={{ fontSize: '0.78rem', color: 'var(--text-muted)', padding: '4px 0', borderBottom: '1px solid var(--border)' }}>
                {p.title ?? 'Untitled'}
                {p.year ? <span style={{ marginLeft: 6, color: 'var(--accent)', fontWeight: 500 }}>{p.year}</span> : null}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Pipeline */}
      {pipeline.length > 0 && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
          <FlaskConical size={11} style={{ color: 'var(--text-muted)' }} />
          {pipeline.map((s, i) => <PipelinePill key={i} stage={s} />)}
        </div>
      )}
    </div>
  )
}

// ── Example questions ──────────────────────────────────────────────────────────

const EXAMPLES = [
  'What is the physical interpretation of the Higgs mechanism?',
  'Explain the EPR paradox and how Bell inequalities resolve it.',
  'What are the leading explanations for dark energy?',
  'Derive the Schrödinger equation from first principles.',
  'How does renormalization group flow work in QFT?',
]

// ── Main page ──────────────────────────────────────────────────────────────────

export default function Ask() {
  const { activeProject } = useProjectStore()
  const [entries, setEntries] = useState<ChatEntry[]>([])
  const [inputText, setInputText] = useState('')
  const [loading, setLoading] = useState(false)
  const chatEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [entries])

  const resizeTextarea = useCallback(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 132)}px`
  }, [])

  useEffect(() => { resizeTextarea() }, [inputText, resizeTextarea])

  const handleAsk = useCallback(async (question?: string) => {
    const q = (question ?? inputText).trim()
    if (!q || loading) return

    setInputText('')
    setLoading(true)
    const loadingEntry: ChatEntry = { role: 'assistant', loading: true }
    setEntries(prev => [...prev, { role: 'user', question: q }, loadingEntry])

    try {
      const res = await fetch(`${API_BASE}/api/research/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q, project_id: activeProject?.id ?? null }),
      })
      const data: AskResponse = await res.json()
      setEntries(prev => {
        const copy = [...prev]
        copy[copy.length - 1] = { role: 'assistant', response: data }
        return copy
      })
    } catch (err) {
      setEntries(prev => {
        const copy = [...prev]
        copy[copy.length - 1] = {
          role: 'assistant',
          response: {
            answer: `Request failed: ${(err as Error).message}`,
            intent: 'error', confidence: 0, trustworthiness: 'low',
            flags: [], papers: [], sources: {}, reasoning: {}, pipeline: [],
          },
        }
        return copy
      })
    } finally {
      setLoading(false)
    }
  }, [inputText, loading, activeProject])

  const handleKeyDown = useCallback((e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleAsk() }
  }, [handleAsk])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{
        padding: '12px 20px', borderBottom: '1px solid var(--border)',
        background: 'var(--bg-elevated)', flexShrink: 0,
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
      }}>
        <div>
          <h2 style={{ margin: 0, fontSize: '1rem', fontWeight: 600 }}>Physics Q&amp;A</h2>
          <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            Full-pipeline: GraphRAG → structured context → verified answer
          </p>
        </div>
        {activeProject && (
          <span style={{
            padding: '3px 10px', borderRadius: 99, fontSize: '0.75rem',
            background: 'var(--accent-dim)', color: 'var(--accent)', fontWeight: 500,
          }}>
            {activeProject.name}
          </span>
        )}
      </div>

      {/* Chat area */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '20px 24px' }}>
        {entries.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon" style={{ fontFamily: 'serif' }}>Ψ</div>
            <h5>Ask anything about physics</h5>
            <p style={{ marginBottom: 20 }}>
              Questions are routed through intent detection, GraphRAG retrieval,
              structured context assembly, and answer verification.
            </p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxWidth: 480, width: '100%' }}>
              {EXAMPLES.map((ex, i) => (
                <button
                  key={i}
                  onClick={() => handleAsk(ex)}
                  style={{
                    textAlign: 'left', padding: '8px 14px',
                    background: 'var(--bg-card)', border: '1px solid var(--border)',
                    borderRadius: 'var(--radius)', color: 'var(--text-secondary)',
                    fontSize: '0.83rem', cursor: 'pointer',
                    transition: 'border-color var(--transition), color var(--transition)',
                  }}
                  onMouseEnter={e => { e.currentTarget.style.borderColor = 'var(--accent)'; e.currentTarget.style.color = 'var(--text-primary)' }}
                  onMouseLeave={e => { e.currentTarget.style.borderColor = 'var(--border)'; e.currentTarget.style.color = 'var(--text-secondary)' }}
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="chat-wrap">
            {entries.map((entry, i) => (
              <div key={i}>
                {entry.role === 'user' && (
                  <div className="chat-msg user">
                    <div className="chat-avatar">U</div>
                    <div className="chat-bubble">
                      <p style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{entry.question}</p>
                    </div>
                  </div>
                )}
                {entry.role === 'assistant' && (
                  <div className="chat-msg">
                    <div className="chat-avatar" style={{ color: 'var(--accent)', fontFamily: 'serif' }}>Ψ</div>
                    <div className="chat-bubble" style={{ maxWidth: '80%' }}>
                      {entry.loading ? (
                        <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: 'var(--text-muted)' }}>
                          <div className="pai-spinner" style={{ width: 14, height: 14, borderWidth: 2 }} />
                          <span style={{ fontSize: '0.84rem' }}>Thinking through the full pipeline…</span>
                        </div>
                      ) : entry.response ? (
                        <ResponseCard response={entry.response} />
                      ) : null}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
        <div ref={chatEndRef} />
      </div>

      {/* Input */}
      <div style={{
        padding: '12px 20px 16px', borderTop: '1px solid var(--border)',
        background: 'var(--bg-elevated)', flexShrink: 0,
        display: 'flex', gap: 10, alignItems: 'flex-end',
      }}>
        <textarea
          ref={textareaRef}
          className="form-control"
          value={inputText}
          onChange={(e: ChangeEvent<HTMLTextAreaElement>) => setInputText(e.target.value)}
          onKeyDown={handleKeyDown}
          rows={1}
          placeholder="Ask a physics question… (Enter to send, Shift+Enter for newline)"
          disabled={loading}
          style={{ flex: 1, resize: 'none', overflow: 'hidden', lineHeight: 1.55, minHeight: 42, maxHeight: 132 }}
        />
        <button
          onClick={() => handleAsk()}
          disabled={!inputText.trim() || loading}
          className="btn btn-primary"
          title="Send"
          style={{ flexShrink: 0, width: 42, height: 42, display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 0, borderRadius: 'var(--radius-sm)' }}
        >
          {loading
            ? <div className="pai-spinner" style={{ width: 16, height: 16, borderWidth: 2 }} />
            : <Send size={16} />}
        </button>
      </div>
    </div>
  )
}
