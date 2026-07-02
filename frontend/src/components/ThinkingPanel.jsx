import React, { useState, useEffect, useRef } from 'react'
import { CheckCircle2, XCircle, Loader2, ChevronDown, ChevronUp, Cpu, FileText, Clock } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useStore } from '../utils/store'

const PIPELINE = [
  { id: 'director',             label: 'Research Director',      color: '#4f7cff' },
  { id: 'search',               label: 'Search Agent',           color: '#34d399' },
  { id: 'knowledge_extraction', label: 'Knowledge Extractor',    color: '#fbbf24' },
  { id: 'retrieval_reasoning',  label: 'Retrieval & Reasoning',  color: '#a78bfa' },
  { id: 'contradiction',        label: 'Contradiction Detector', color: '#f87171' },
  { id: 'gap_discovery',        label: 'Gap Discovery',          color: '#fb923c' },
  { id: 'hypothesis',           label: 'Hypothesis Generator',   color: '#e879f9' },
  { id: 'report_writer',        label: 'Report Writer',          color: '#22d3ee' },
  { id: 'reflection',           label: 'Self-Reflection',        color: '#94a3b8' },
  { id: 'plagiarism',           label: 'Plagiarism Check',       color: '#f87171' },
  { id: 'statistical_analysis', label: 'Statistical Analysis',   color: '#22d3ee' },
  { id: 'reviewer',             label: 'Peer Reviewer',          color: '#a78bfa' },
]

function formatDuration(ms) {
  if (!ms || ms < 0) return ''
  const s = Math.round(ms / 1000)
  if (s < 60) return `${s}s`
  return `${Math.floor(s / 60)}m ${s % 60}s`
}

function StepRow({ step, meta }) {
  const [open, setOpen] = useState(step.status === 'running')
  const hasMessages = step.messages?.length > 0

  useEffect(() => {
    if (step.status === 'running') setOpen(true)
    if (step.status === 'done') setOpen(false)
  }, [step.status])

  const duration = step.endTime && step.startTime
    ? formatDuration(step.endTime - step.startTime)
    : null

  const latestMsg = step.messages?.[step.messages.length - 1]?.message

  return (
    <div style={{ position: 'relative', paddingLeft: 28 }}>
      {/* Vertical connector */}
      <div style={{
        position: 'absolute', left: 9, top: 22, bottom: -4,
        width: 1,
        background: step.status === 'pending'
          ? 'repeating-linear-gradient(to bottom, var(--border) 0, var(--border) 4px, transparent 4px, transparent 8px)'
          : 'var(--border)',
      }} />

      {/* Icon */}
      <div style={{ position: 'absolute', left: 0, top: 12, width: 19, height: 19, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        {step.status === 'running' && (
          <div style={{ position: 'relative' }}>
            <div className="thinking-pulse" style={{ background: meta.color }} />
            <Loader2 size={14} style={{ color: meta.color, animation: 'spin 0.9s linear infinite', position: 'relative', zIndex: 1 }} />
          </div>
        )}
        {step.status === 'done'    && <CheckCircle2 size={15} style={{ color: '#34d399' }} />}
        {step.status === 'error'   && <XCircle size={15} style={{ color: '#f87171' }} />}
        {step.status === 'pending' && (
          <div style={{ width: 7, height: 7, borderRadius: '50%', border: '1.5px solid var(--border)', background: 'var(--bg-base)' }} />
        )}
      </div>

      {/* Row content */}
      <div style={{
        padding: '10px 0 10px 4px',
        borderRadius: 'var(--radius-sm)',
        cursor: hasMessages ? 'pointer' : 'default',
      }}
        onClick={() => hasMessages && setOpen(o => !o)}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minHeight: 20 }}>
          <span style={{
            fontSize: 12.5, fontWeight: 600,
            color: step.status === 'pending' ? 'var(--text-muted)' : meta.color,
            letterSpacing: '0.01em',
          }}>
            {meta.label}
          </span>

          {duration && (
            <span style={{ fontSize: 10.5, color: 'var(--text-muted)', fontFamily: 'var(--mono)' }}>
              {duration}
            </span>
          )}

          {step.status === 'running' && !open && latestMsg && (
            <span style={{ fontSize: 11, color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 320 }}>
              — {latestMsg}
            </span>
          )}

          {hasMessages && (
            <span style={{ marginLeft: 'auto', color: 'var(--text-muted)', display: 'flex', alignItems: 'center' }}>
              {open ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
            </span>
          )}
        </div>

        {open && hasMessages && (
          <div style={{
            marginTop: 6,
            paddingLeft: 4,
            borderLeft: `2px solid ${meta.color}22`,
          }}>
            {step.messages.map((m, i) => (
              <div key={i} style={{
                fontSize: 11.5,
                color: 'var(--text-secondary)',
                lineHeight: 1.55,
                padding: '3px 8px',
                fontFamily: i === step.messages.length - 1 && step.status === 'running' ? 'var(--mono)' : 'inherit',
              }}>
                {step.status === 'running' && i === step.messages.length - 1 && (
                  <span style={{ color: meta.color, marginRight: 5, fontFamily: 'var(--mono)', fontSize: 10 }}>›</span>
                )}
                {m.message}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

export default function ThinkingPanel({ isRunning, streamText, isStreaming }) {
  const { thinkingSteps } = useStore()
  const [elapsed, setElapsed] = useState(0)
  const [panelOpen, setPanelOpen] = useState(true)
  const startRef = useRef(null)
  const timerRef = useRef(null)
  const streamRef = useRef(null)

  useEffect(() => {
    if (isRunning) {
      if (!startRef.current) startRef.current = Date.now()
      timerRef.current = setInterval(() => setElapsed(Date.now() - startRef.current), 1000)
    } else {
      clearInterval(timerRef.current)
    }
    return () => clearInterval(timerRef.current)
  }, [isRunning])

  useEffect(() => {
    if (isRunning) { startRef.current = null; setElapsed(0) }
  }, [isRunning && Object.keys(thinkingSteps).length === 0])

  useEffect(() => {
    if (streamRef.current) streamRef.current.scrollTop = streamRef.current.scrollHeight
  }, [streamText])

  const activeKeys = new Set(Object.keys(thinkingSteps))
  const doneCount = Object.values(thinkingSteps).filter(s => s.status === 'done').length
  const runningAgent = Object.values(thinkingSteps).find(s => s.status === 'running')

  // Show pipeline steps up to 2 ahead of the last active agent
  const lastActiveIdx = PIPELINE.reduce((mx, p, i) => activeKeys.has(p.id) ? i : mx, -1)
  const visiblePipeline = PIPELINE.filter((p, i) => activeKeys.has(p.id) || (isRunning && i <= lastActiveIdx + 2))

  const hasContent = activeKeys.size > 0 || isRunning || streamText
  if (!hasContent) return null

  const isDone = !isRunning && activeKeys.size > 0

  return (
    <div className="thinking-panel" style={{ marginBottom: 24 }}>
      {/* ── Header ── */}
      <div className="thinking-panel-header" onClick={() => setPanelOpen(o => !o)}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
            <Cpu size={14} style={{ color: isRunning ? 'var(--accent)' : 'var(--green)' }} />
            {isRunning && <span className="thinking-header-dot" />}
          </div>

          <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>
            {isRunning ? 'Thinking...' : isDone ? 'Completed' : 'Agent Pipeline'}
          </span>

          {isRunning && runningAgent && (
            <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
              — {PIPELINE.find(p => p.id === runningAgent.agent)?.label || runningAgent.agent}
            </span>
          )}

          {isRunning && (
            <span style={{
              fontSize: 10.5, fontFamily: 'var(--mono)',
              color: 'var(--accent)', background: 'rgba(79,124,255,0.1)',
              padding: '2px 8px', borderRadius: 20,
            }}>
              {doneCount}/{PIPELINE.length}
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          {(isRunning || elapsed > 0) && (
            <span style={{ display: 'flex', alignItems: 'center', gap: 4, fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--mono)' }}>
              <Clock size={10} />
              {formatDuration(elapsed)}
            </span>
          )}
          {panelOpen ? <ChevronUp size={13} style={{ color: 'var(--text-muted)' }} /> : <ChevronDown size={13} style={{ color: 'var(--text-muted)' }} />}
        </div>
      </div>

      {panelOpen && (
        <div style={{ padding: '8px 20px 16px' }}>
          {/* ── Steps ── */}
          {visiblePipeline.length > 0 && (
            <div style={{ marginBottom: streamText ? 20 : 0 }}>
              {visiblePipeline.map((meta) => {
                const step = thinkingSteps[meta.id] || { status: 'pending', messages: [], startTime: null, endTime: null }
                return <StepRow key={meta.id} step={step} meta={meta} />
              })}
            </div>
          )}

          {/* ── Streaming output ── */}
          {(streamText || isStreaming) && (
            <div style={{
              marginTop: 8,
              borderRadius: 'var(--radius-sm)',
              border: '1px solid rgba(34,211,238,0.2)',
              background: 'rgba(34,211,238,0.03)',
              overflow: 'hidden',
            }}>
              <div style={{
                display: 'flex', alignItems: 'center', gap: 8,
                padding: '8px 14px',
                borderBottom: '1px solid rgba(34,211,238,0.12)',
                background: 'rgba(34,211,238,0.05)',
              }}>
                <FileText size={11} style={{ color: '#22d3ee' }} />
                <span style={{ fontSize: 11, color: '#22d3ee', fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>
                  {isStreaming ? 'Writing report...' : 'Report complete'}
                </span>
                {isStreaming && (
                  <Loader2 size={10} style={{ color: '#22d3ee', animation: 'spin 0.9s linear infinite', marginLeft: 'auto' }} />
                )}
              </div>
              <div
                ref={streamRef}
                style={{ padding: '14px 18px', maxHeight: 400, overflowY: 'auto' }}
              >
                <div className={`markdown-body${isStreaming ? ' stream-cursor' : ''}`} style={{ fontSize: 13 }}>
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{streamText}</ReactMarkdown>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
