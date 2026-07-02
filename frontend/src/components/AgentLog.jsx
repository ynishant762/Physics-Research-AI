import React from 'react'
import { CheckCircle, XCircle, Loader2, ChevronRight } from 'lucide-react'
import { useStore } from '../utils/store'

const agentMeta = {
  director:             { label: 'Research Director',    color: 'var(--accent)' },
  search:               { label: 'Search Agent',         color: 'var(--green)' },
  knowledge_extraction: { label: 'Knowledge Extractor',  color: 'var(--yellow)' },
  retrieval_reasoning:  { label: 'Retrieval & Reasoning',color: 'var(--purple)' },
  contradiction:        { label: 'Contradiction Detector',color: 'var(--red)' },
  gap_discovery:        { label: 'Gap Discovery',        color: 'var(--orange)' },
  hypothesis:           { label: 'Hypothesis Generator', color: 'var(--magenta)' },
  report_writer:        { label: 'Report Writer',        color: 'var(--cyan)' },
  reflection:           { label: 'Reflection Agent',     color: 'var(--text-secondary)' },
  plagiarism:           { label: 'Plagiarism Check',     color: 'var(--red)' },
  statistical_analysis: { label: 'Statistical Analysis', color: 'var(--cyan)' },
  reviewer:             { label: 'Peer Reviewer',        color: 'var(--purple)' },
}

function StatusIcon({ status }) {
  if (status === 'running') return <Loader2 size={13} style={{ color: 'var(--accent)', animation: 'spin 0.8s linear infinite', flexShrink: 0 }} />
  if (status === 'done')    return <CheckCircle size={13} style={{ color: 'var(--green)', flexShrink: 0 }} />
  if (status === 'error')   return <XCircle size={13} style={{ color: 'var(--red)', flexShrink: 0 }} />
  return <ChevronRight size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />
}

export default function AgentLog({ maxItems = 20 }) {
  const { agentLog } = useStore()
  if (agentLog.length === 0) return null

  return (
    <div className="space-y-sm">
      {agentLog.slice(0, maxItems).map((entry, i) => {
        const meta = agentMeta[entry.agent] || { label: entry.agent, color: 'var(--text-secondary)' }
        return (
          <div key={i} className="agent-log-item animate-fadeIn">
            <StatusIcon status={entry.status} />
            <div style={{ flex: 1, minWidth: 0 }}>
              <span className="agent-log-label" style={{ color: meta.color }}>
                {meta.label}
              </span>
              <span className="agent-log-message" style={{ marginLeft: 8 }}>
                {entry.message}
              </span>
            </div>
            {entry.status === 'running' && (
              <span className="agent-log-time">
                {new Date(entry.ts).toLocaleTimeString()}
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}
