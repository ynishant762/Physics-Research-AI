import React, { useState } from 'react'
import { Lightbulb, RefreshCw, Sparkles } from 'lucide-react'
import { useStore } from '../utils/store'
import { useWebSocket } from '../hooks/useWebSocket'
import AgentLog from '../components/AgentLog'
import toast from 'react-hot-toast'

export default function HypothesesPage() {
  const [topic, setTopic] = useState('')
  const [running, setRunning] = useState(false)
  const { results, clearStream, clearAgents, agentLog, currentProject } = useStore()
  const { send } = useWebSocket()

  const hypotheses = results?.hypotheses || []
  const gaps = results?.gaps || []

  const handleGenerate = () => {
    if (!topic.trim()) { toast.error('Enter a topic'); return }
    clearStream()
    clearAgents()
    setRunning(true)
    send({ action: 'generate_hypotheses', payload: { topic, project_id: currentProject?.id } })
    setTimeout(() => setRunning(false), 60000)
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Hypothesis <span>Generator</span></h1>
        <p className="page-subtitle">Discover research gaps and generate testable hypotheses</p>
      </div>

      <div className="card mb-6">
        <label className="form-label">Research Area</label>
        <div className="form-row">
          <input
            className="input"
            placeholder="e.g. Bose-Einstein condensates in optical lattices..."
            value={topic}
            onChange={e => setTopic(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && handleGenerate()}
          />
          <button onClick={handleGenerate} disabled={running} className="btn btn-primary" style={{ flexShrink: 0 }}>
            {running
              ? <><RefreshCw size={15} style={{ animation: 'spin 0.8s linear infinite' }} /> Running...</>
              : <><Sparkles size={15} /> Generate</>
            }
          </button>
        </div>
      </div>

      {agentLog.length > 0 && (
        <div className="mb-6">
          <AgentLog maxItems={6} />
        </div>
      )}

      {hypotheses.length > 0 && (
        <div>
          <div className="section-label" style={{ marginBottom: 16 }}>
            {hypotheses.length} Hypotheses Generated
          </div>
          <div className="space-y">
            {hypotheses.map((h, i) => (
              <div key={i} className="hypothesis-card">
                <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 16, marginBottom: 14 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <div className="agent-badge">H{i + 1}</div>
                    <Lightbulb size={14} color="var(--yellow)" />
                  </div>
                  <div className="hypothesis-scores">
                    <div className="hypothesis-score">
                      <div className="hypothesis-score-val text-green">{Math.round((h.novelty_score || 0) * 100)}%</div>
                      <div className="hypothesis-score-label">Novelty</div>
                    </div>
                    <div className="hypothesis-score">
                      <div className="hypothesis-score-val text-accent">{Math.round((h.feasibility_score || 0) * 100)}%</div>
                      <div className="hypothesis-score-label">Feasible</div>
                    </div>
                    <div className="hypothesis-score">
                      <div className="hypothesis-score-val" style={{ color: 'var(--magenta)' }}>{Math.round((h.impact_score || 0) * 100)}%</div>
                      <div className="hypothesis-score-label">Impact</div>
                    </div>
                  </div>
                </div>

                <p style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-primary)', marginBottom: 8 }}>{h.hypothesis}</p>
                {h.rationale && <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 10 }}>{h.rationale}</p>}
                {h.testability && (
                  <div style={{ fontSize: 12, background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', padding: 10, color: 'var(--text-secondary)', border: '1px solid var(--border)', marginBottom: 8 }}>
                    <span style={{ color: 'var(--text-muted)', fontWeight: 600 }}>How to test: </span>
                    {h.testability}
                  </div>
                )}
                {h.required_methods?.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                    {h.required_methods.map((m, j) => <span key={j} className="tag">{m}</span>)}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {gaps.length > 0 && hypotheses.length === 0 && (
        <div>
          <div className="section-label" style={{ marginBottom: 12 }}>Research Gaps Found</div>
          <div className="grid-2">
            {gaps.map((g, i) => (
              <div key={i} className="card-sm">
                <span className={`badge mb-2 ${g.priority === 'high' ? 'badge-red' : g.priority === 'medium' ? 'badge-yellow' : 'badge-gray'}`}>
                  {g.priority}
                </span>
                <p style={{ fontSize: 13, color: 'var(--text-primary)' }}>{g.gap}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {hypotheses.length === 0 && gaps.length === 0 && !running && (
        <div className="card">
          <div className="empty-state">
            <Lightbulb size={36} className="empty-state-icon" />
            <div className="empty-state-title">No hypotheses yet</div>
            <div className="empty-state-desc">Enter a research area and click Generate to discover novel hypotheses.</div>
          </div>
        </div>
      )}
    </div>
  )
}
