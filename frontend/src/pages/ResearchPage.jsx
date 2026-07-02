import React, { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  Search, FileText, Lightbulb, Sparkles,
  Copy, Download, RefreshCw, ChevronDown, ChevronUp, ExternalLink,
  AlertTriangle, CheckCircle2, BookMarked
} from 'lucide-react'
import { useStore } from '../utils/store'
import { useWebSocket } from '../hooks/useWebSocket'
import ThinkingPanel from '../components/ThinkingPanel'
import toast from 'react-hot-toast'

const ACTIONS = [
  { id: 'literature_review',   label: 'Literature Review',    icon: BookMarked, description: 'Search & synthesize existing research' },
  { id: 'write_paper',         label: 'Write Research Paper', icon: FileText,   description: 'Generate a full research paper draft' },
  { id: 'generate_hypotheses', label: 'Generate Hypotheses',  icon: Lightbulb,  description: 'Discover gaps & propose novel hypotheses' },
]

function PaperCard({ paper, index }) {
  const [expanded, setExpanded] = useState(false)
  return (
    <div className="paper-card">
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div className="paper-meta">
            <span style={{ fontFamily: 'var(--mono)', fontSize: 11, color: 'var(--text-muted)' }}>#{index + 1}</span>
            <span className="tag">{paper.source || 'unknown'}</span>
            {paper.year && <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{paper.year}</span>}
          </div>
          <div className="paper-title">{paper.title}</div>
          {paper.authors?.length > 0 && (
            <div className="paper-authors">
              {paper.authors.slice(0, 3).join(', ')}{paper.authors.length > 3 ? ' et al.' : ''}
            </div>
          )}
          {expanded && paper.abstract && (
            <p style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 8, lineHeight: 1.6 }}>{paper.abstract}</p>
          )}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
          {paper.url && (
            <a href={paper.url} target="_blank" rel="noopener noreferrer" className="btn-icon">
              <ExternalLink size={13} />
            </a>
          )}
          <button className="btn-icon" onClick={() => setExpanded(!expanded)}>
            {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        </div>
      </div>
      {paper.citations > 0 && (
        <div style={{ marginTop: 8, fontSize: 11, color: 'var(--text-muted)' }}>{paper.citations.toLocaleString()} citations</div>
      )}
    </div>
  )
}

function HypothesisCard({ hyp, index }) {
  return (
    <div className="hypothesis-card">
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8, marginBottom: 12 }}>
        <div className="agent-badge">H{index + 1}</div>
        <div className="hypothesis-scores">
          <div className="hypothesis-score">
            <div className="hypothesis-score-val text-green">{Math.round((hyp.novelty_score || 0) * 100)}%</div>
            <div className="hypothesis-score-label">Novelty</div>
          </div>
          <div className="hypothesis-score">
            <div className="hypothesis-score-val text-accent">{Math.round((hyp.impact_score || 0) * 100)}%</div>
            <div className="hypothesis-score-label">Impact</div>
          </div>
        </div>
      </div>
      <p style={{ fontSize: 13, color: 'var(--text-primary)', fontWeight: 500, marginBottom: 6 }}>{hyp.hypothesis}</p>
      {hyp.rationale && <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{hyp.rationale}</p>}
      {hyp.required_methods?.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 8 }}>
          {hyp.required_methods.map((m, i) => <span key={i} className="tag">{m}</span>)}
        </div>
      )}
    </div>
  )
}

function ContradictionCard({ c }) {
  const bg = c.severity === 'high' ? 'rgba(248,113,113,0.08)' : c.severity === 'medium' ? 'rgba(251,146,60,0.08)' : 'rgba(251,191,36,0.08)'
  const border = c.severity === 'high' ? 'rgba(248,113,113,0.2)' : c.severity === 'medium' ? 'rgba(251,146,60,0.2)' : 'rgba(251,191,36,0.2)'
  return (
    <div style={{ background: bg, border: `1px solid ${border}`, borderRadius: 'var(--radius-sm)', padding: 12, fontSize: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6 }}>
        <AlertTriangle size={12} color="var(--orange)" />
        <span style={{ color: 'var(--orange)', fontWeight: 600, textTransform: 'capitalize' }}>{c.severity} conflict</span>
      </div>
      <p style={{ color: 'var(--text-secondary)' }}>{c.conflict}</p>
      <p style={{ color: 'var(--text-muted)', marginTop: 4, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{c.paper1} ↔ {c.paper2}</p>
    </div>
  )
}

export default function ResearchPage() {
  const [topic, setTopic] = useState('')
  const [action, setAction] = useState('literature_review')
  const [isRunning, setIsRunning] = useState(false)
  const [activeResultTab, setActiveResultTab] = useState('report')
  const { send } = useWebSocket()
  const { results, streamText, isStreaming, clearStream, clearAgents, clearThinking, currentProject, agentLog } = useStore()

  const handleRun = () => {
    if (!topic.trim()) { toast.error('Enter a research topic first'); return }
    clearStream()
    clearAgents()
    clearThinking()
    setIsRunning(true)
    setActiveResultTab('report')
    const sent = send({ action, payload: { topic, project_id: currentProject?.id || null } })
    if (!sent) setIsRunning(false)
  }

  useEffect(() => {
    if (!isStreaming && agentLog.some(e => e.agent === 'director' && e.status === 'done')) {
      setIsRunning(false)
    }
  }, [isStreaming, agentLog])

  const report = results?.report || {}
  const papers = results?.papers || []
  const hypotheses = results?.hypotheses || []
  const gaps = results?.gaps || []
  const contradictions = results?.contradictions || []
  const plagiarism = results?.plagiarism || {}
  const reflection = results?.reflection || {}
  const reviewerComments = results?.reviewer_comments || []
  const displayText = report.content || streamText || ''
  const hasResults = (report.content || papers.length > 0) && !isRunning

  const copyReport = () => { navigator.clipboard.writeText(displayText); toast.success('Copied!') }
  const downloadMarkdown = () => {
    const blob = new Blob([displayText], { type: 'text/plain' })
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'report.md'; a.click()
  }
  const downloadLatex = () => {
    if (!report.latex) return
    const blob = new Blob([report.latex], { type: 'text/plain' })
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'paper.tex'; a.click()
    toast.success('LaTeX downloaded!')
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Research <span>Chat</span></h1>
        <p className="page-subtitle">
          {currentProject
            ? <>Project: <span style={{ color: 'var(--accent)' }}>{currentProject.name}</span></>
            : 'Select or create a project from the sidebar'}
        </p>
      </div>

      {/* Input area */}
      <div className="card mb-6">
        <div className="form-group">
          <label className="form-label">Research Topic</label>
          <textarea
            className="textarea"
            style={{ minHeight: 80, fontSize: 14, lineHeight: 1.6 }}
            placeholder="e.g. Quantum entanglement in topological insulators at room temperature..."
            value={topic}
            onChange={e => setTopic(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && e.ctrlKey) handleRun() }}
          />
          <p className="input-hint">Ctrl+Enter to run</p>
        </div>

        <div className="grid-3 mb-4">
          {ACTIONS.map(({ id, label, icon: Icon, description }) => (
            <button
              key={id}
              onClick={() => setAction(id)}
              className={`action-card${action === id ? ' selected' : ''}`}
            >
              <div className="action-card-icon"><Icon size={18} /></div>
              <div className="action-card-title">{label}</div>
              <div className="action-card-desc">{description}</div>
            </button>
          ))}
        </div>

        <button onClick={handleRun} disabled={isRunning || !topic.trim()} className="btn btn-primary">
          {isRunning
            ? <><RefreshCw size={15} style={{ animation: 'spin 0.8s linear infinite' }} /> Running agents...</>
            : <><Sparkles size={15} /> Run Research</>}
        </button>
      </div>

      {/* Thinking panel — shown while running and after completion */}
      <ThinkingPanel isRunning={isRunning} streamText={streamText} isStreaming={isStreaming} />

      {/* Results */}
      {hasResults && (
        <div className="animate-slideUp">
          <div className="tabs">
            {[
              { id: 'report',      label: 'Report',      count: report.word_count ? `${Math.round(report.word_count / 100) / 10}k` : null },
              { id: 'papers',      label: 'Papers',      count: papers.length },
              { id: 'hypotheses',  label: 'Hypotheses',  count: hypotheses.length },
              { id: 'gaps',        label: 'Gaps',        count: gaps.length },
              { id: 'quality',     label: 'Quality',     count: null },
            ].map(t => (
              <button
                key={t.id}
                className={`tab${activeResultTab === t.id ? ' active' : ''}`}
                onClick={() => setActiveResultTab(t.id)}
              >
                {t.label}
                {t.count !== null && t.count !== 0 && <span className="tab-count">{t.count}</span>}
              </button>
            ))}
            <div style={{ marginLeft: 'auto', display: 'flex', gap: 8 }}>
              {displayText && <button className="btn btn-secondary btn-sm" onClick={copyReport}><Copy size={12} /> Copy</button>}
              {displayText && <button className="btn btn-secondary btn-sm" onClick={downloadMarkdown}><Download size={12} /> .md</button>}
              {report.latex && <button className="btn btn-secondary btn-sm" onClick={downloadLatex}><Download size={12} /> LaTeX</button>}
            </div>
          </div>

          {activeResultTab === 'report' && (
            <div className="card">
              {report.title && (
                <h2 style={{ fontSize: 17, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 16, paddingBottom: 12, borderBottom: '1px solid var(--border)' }}>
                  {report.title}
                </h2>
              )}
              <div className={`markdown-body${isStreaming ? ' stream-cursor' : ''}`}>
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{displayText}</ReactMarkdown>
              </div>
              {report.references && (
                <div style={{ marginTop: 24, paddingTop: 16, borderTop: '1px solid var(--border)' }}>
                  <div className="section-label">References</div>
                  <pre style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--mono)', whiteSpace: 'pre-wrap', lineHeight: 1.7 }}>{report.references}</pre>
                </div>
              )}
            </div>
          )}

          {activeResultTab === 'papers' && (
            <div className="space-y">
              {papers.length === 0
                ? <div className="empty-state"><div className="empty-state-title">No papers found</div></div>
                : papers.map((p, i) => <PaperCard key={i} paper={p} index={i} />)
              }
            </div>
          )}

          {activeResultTab === 'hypotheses' && (
            <div className="space-y">
              {hypotheses.length === 0
                ? <div className="empty-state"><div className="empty-state-title">Run hypothesis generation to see results</div></div>
                : hypotheses.map((h, i) => <HypothesisCard key={i} hyp={h} index={i} />)
              }
            </div>
          )}

          {activeResultTab === 'gaps' && (
            <div>
              {gaps.length === 0
                ? <div className="empty-state"><div className="empty-state-title">No gaps identified</div></div>
                : (
                  <div className="grid-2">
                    {gaps.map((g, i) => (
                      <div key={i} className="card-sm">
                        <div style={{ display: 'flex', gap: 6, marginBottom: 8 }}>
                          <span className={`badge ${g.priority === 'high' ? 'badge-red' : g.priority === 'medium' ? 'badge-yellow' : 'badge-gray'}`}>{g.priority}</span>
                          <span className="badge badge-gray">{g.type}</span>
                        </div>
                        <p style={{ fontSize: 13, fontWeight: 500, color: 'var(--text-primary)', marginBottom: 4 }}>{g.gap}</p>
                        {g.opportunity && <p style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{g.opportunity}</p>}
                      </div>
                    ))}
                  </div>
                )
              }
              {contradictions.length > 0 && (
                <div style={{ marginTop: 20 }}>
                  <div className="section-label">Contradictions Found</div>
                  <div className="space-y-sm">
                    {contradictions.map((c, i) => <ContradictionCard key={i} c={c} />)}
                  </div>
                </div>
              )}
            </div>
          )}

          {activeResultTab === 'quality' && (
            <div className="space-y">
              {plagiarism.overall_score !== undefined && (
                <div className="card">
                  <div className="section-label">Plagiarism Check</div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 20 }}>
                    <div style={{
                      fontSize: 32, fontWeight: 700,
                      color: plagiarism.overall_score < 0.3 ? 'var(--green)' : plagiarism.overall_score < 0.6 ? 'var(--yellow)' : 'var(--red)'
                    }}>
                      {Math.round(plagiarism.overall_score * 100)}%
                    </div>
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600, color: plagiarism.is_plagiarized ? 'var(--red)' : 'var(--green)' }}>
                        {plagiarism.is_plagiarized ? 'High similarity detected' : 'Acceptable similarity'}
                      </div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>{plagiarism.matches?.length || 0} similar sources</div>
                    </div>
                  </div>
                </div>
              )}
              {reflection.quality_score && (
                <div className="card">
                  <div className="section-label">Self-Evaluation</div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginBottom: 16 }}>
                    <div style={{ fontSize: 32, fontWeight: 700, color: 'var(--accent)' }}>{reflection.quality_score}/10</div>
                    <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>Overall quality score</div>
                  </div>
                  {reflection.strengths?.length > 0 && (
                    <div style={{ marginBottom: 12 }}>
                      <div style={{ fontSize: 11, color: 'var(--green)', fontWeight: 600, marginBottom: 6 }}>Strengths</div>
                      {reflection.strengths.map((s, i) => (
                        <div key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4 }}>
                          <CheckCircle2 size={11} color="var(--green)" style={{ marginTop: 2, flexShrink: 0 }} />
                          {s}
                        </div>
                      ))}
                    </div>
                  )}
                  {reflection.weaknesses?.length > 0 && (
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--orange)', fontWeight: 600, marginBottom: 6 }}>Areas for Improvement</div>
                      {reflection.weaknesses.map((w, i) => (
                        <div key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4 }}>
                          <AlertTriangle size={11} color="var(--orange)" style={{ marginTop: 2, flexShrink: 0 }} />
                          {w}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {reviewerComments.length > 0 && (
                <div className="card">
                  <div className="section-label">Peer Review Simulation</div>
                  <div className="space-y-sm">
                    {reviewerComments.map((c, i) => (
                      <div key={i} style={{ fontSize: 12, color: 'var(--text-secondary)', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', padding: 12, border: '1px solid var(--border)' }}>
                        <span style={{ color: 'var(--text-muted)', fontWeight: 600, marginRight: 8 }}>R{i + 1}:</span>{c}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
