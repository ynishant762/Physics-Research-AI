import {
  useState,
  useRef,
  useEffect,
  useCallback,
  type KeyboardEvent,
  type ChangeEvent,
} from 'react'
import { useQuery } from '@tanstack/react-query'
import { Send, Copy, BookOpen, FileText, Lightbulb, Check, type LucideIcon } from 'lucide-react'
import { api } from '@/api'
import { useWebSocket, wsSend } from '@/hooks/useWebSocket'
import { useProjectStore } from '@/store'
import KatexRenderer from '@/components/ui/KatexRenderer'
import type { WSMessage, ResearchTask } from '@/types'

// ── Types ──────────────────────────────────────────────────────────────────────

type Mode = 'literature' | 'paper' | 'hypotheses'

interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  stage?: string
}

// ── Helpers ────────────────────────────────────────────────────────────────────

function fmtRelTime(iso: string): string {
  const diff = Date.now() - new Date(iso).getTime()
  const mins = Math.round(diff / 60_000)
  if (mins < 1) return 'just now'
  if (mins < 60) return `${mins}m ago`
  const h = Math.floor(mins / 60)
  return h < 24 ? `${h}h ago` : `${Math.floor(h / 24)}d ago`
}

function taskStatusBadgeClass(status: string): string {
  switch (status?.toLowerCase()) {
    case 'completed': return 'badge badge-success'
    case 'running':   return 'badge badge-accent'
    case 'failed':    return 'badge badge-danger'
    default:          return 'badge badge-muted'
  }
}

// ── Content renderer: handles code blocks, display math, inline math ──────────

interface ContentRendererProps {
  content: string
  streaming?: boolean
}

function ContentRenderer({ content, streaming }: ContentRendererProps) {
  // Split on $$ (display math) and ` ``` ` (code blocks)
  // Strategy: tokenise into segments
  const segments: Array<{ type: 'text' | 'code' | 'display-math'; value: string; lang?: string }> = []

  // First pass: split on ``` blocks
  const codeRe = /```(\w*)\n?([\s\S]*?)```/g
  let last = 0
  let m: RegExpExecArray | null

  while ((m = codeRe.exec(content)) !== null) {
    if (m.index > last) segments.push({ type: 'text', value: content.slice(last, m.index) })
    segments.push({ type: 'code', value: m[2], lang: m[1] || undefined })
    last = m.index + m[0].length
  }
  if (last < content.length) segments.push({ type: 'text', value: content.slice(last) })

  // Second pass: within text segments, split on $$ ... $$
  const finalSegments: typeof segments = []
  for (const seg of segments) {
    if (seg.type !== 'text') {
      finalSegments.push(seg)
      continue
    }
    const displayRe = /\$\$([\s\S]*?)\$\$/g
    let tLast = 0
    let tm: RegExpExecArray | null
    while ((tm = displayRe.exec(seg.value)) !== null) {
      if (tm.index > tLast)
        finalSegments.push({ type: 'text', value: seg.value.slice(tLast, tm.index) })
      finalSegments.push({ type: 'display-math', value: tm[1] })
      tLast = tm.index + tm[0].length
    }
    if (tLast < seg.value.length)
      finalSegments.push({ type: 'text', value: seg.value.slice(tLast) })
  }

  return (
    <div>
      {finalSegments.map((seg, i) => {
        if (seg.type === 'code') {
          return (
            <div key={i} className="code-block" style={{ margin: '10px 0' }}>
              {seg.lang && (
                <div
                  style={{
                    fontSize: '0.68rem',
                    color: 'var(--text-muted)',
                    marginBottom: 8,
                    textTransform: 'uppercase',
                    letterSpacing: '0.04em',
                  }}
                >
                  {seg.lang}
                </div>
              )}
              {seg.value}
            </div>
          )
        }
        if (seg.type === 'display-math') {
          return <KatexRenderer key={i} latex={seg.value} displayMode />
        }
        // Plain text segment — handle inline $...$
        return <InlineText key={i} text={seg.value} streaming={streaming && i === finalSegments.length - 1} />
      })}
    </div>
  )
}

interface InlineTextProps {
  text: string
  streaming?: boolean
}

function InlineText({ text, streaming }: InlineTextProps) {
  const inlineRe = /\$([^$\n]+?)\$/g
  const parts: React.ReactNode[] = []
  let last = 0
  let m: RegExpExecArray | null

  while ((m = inlineRe.exec(text)) !== null) {
    if (m.index > last) parts.push(text.slice(last, m.index))
    parts.push(<KatexRenderer key={m.index} latex={m[1]} />)
    last = m.index + m[0].length
  }

  const tail = text.slice(last)
  if (tail) {
    parts.push(
      <span key="tail">
        {tail}
        {streaming && (
          <span
            style={{
              display: 'inline-block',
              width: 2,
              height: '1em',
              background: 'var(--accent)',
              marginLeft: 1,
              verticalAlign: 'text-bottom',
              animation: 'pulse-glow 800ms ease-in-out infinite',
            }}
          />
        )}
      </span>,
    )
  }

  return <p style={{ margin: 0, whiteSpace: 'pre-wrap', lineHeight: 1.65 }}>{parts}</p>
}

// ── Copy button ────────────────────────────────────────────────────────────────

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch { /* ignore */ }
  }, [text])

  return (
    <button
      onClick={handleCopy}
      className="btn btn-ghost btn-sm"
      title="Copy message"
      style={{
        padding: '3px 8px',
        fontSize: '0.72rem',
        display: 'flex',
        alignItems: 'center',
        gap: 4,
        opacity: 0,
        transition: 'opacity var(--transition)',
      }}
      data-copy-btn
    >
      {copied ? <Check size={12} /> : <Copy size={12} />}
      {copied ? 'Copied' : 'Copy'}
    </button>
  )
}

// ── Chat message ───────────────────────────────────────────────────────────────

interface ChatMsgProps {
  msg: ChatMessage
  isLast: boolean
  isStreaming: boolean
}

function ChatMsg({ msg, isLast, isStreaming }: ChatMsgProps) {
  const [hovered, setHovered] = useState(false)
  const isUser = msg.role === 'user'

  return (
    <div
      className={`chat-msg${isUser ? ' user' : ''}`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div className="chat-avatar" style={isUser ? undefined : { color: 'var(--accent)', fontFamily: 'serif' }}>
        {isUser ? 'U' : 'Ψ'}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxWidth: '72%' }}>
        <div className="chat-bubble">
          {isUser ? (
            <p style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{msg.content}</p>
          ) : (
            <ContentRenderer
              content={msg.content}
              streaming={isLast && isStreaming}
            />
          )}
        </div>
        {!isUser && (
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              opacity: hovered ? 1 : 0,
              transition: 'opacity var(--transition)',
            }}
          >
            <CopyButton text={msg.content} />
          </div>
        )}
      </div>
    </div>
  )
}

// ── Tasks sidebar ──────────────────────────────────────────────────────────────

function TasksSidebar({ projectId }: { projectId?: string }) {
  const tasksQ = useQuery({
    queryKey: ['research', 'tasks', projectId],
    queryFn: () => api.research.tasks(projectId, 20),
    refetchInterval: 15_000,
    retry: 1,
  })

  const tasks: ResearchTask[] = Array.isArray(tasksQ.data) ? tasksQ.data : []

  return (
    <div
      style={{
        width: 280,
        flexShrink: 0,
        borderLeft: '1px solid var(--border)',
        background: 'var(--bg-elevated)',
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
      }}
      className="d-none d-lg-flex"
    >
      <div
        style={{
          padding: '14px 16px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <span className="section-title" style={{ marginBottom: 0 }}>Recent Tasks</span>
        {tasksQ.isFetching && (
          <div className="pai-spinner" style={{ width: 12, height: 12, borderWidth: 1.5 }} />
        )}
      </div>

      <div style={{ flex: 1, overflowY: 'auto', padding: '8px 0' }}>
        {tasksQ.isLoading ? (
          <div style={{ padding: '8px 16px', display: 'flex', flexDirection: 'column', gap: 8 }}>
            {[...Array(5)].map((_, i) => (
              <div key={i} className="skeleton" style={{ height: 48 }} />
            ))}
          </div>
        ) : tasks.length === 0 ? (
          <div className="empty-state" style={{ padding: '32px 16px' }}>
            <p>No tasks yet. Send a query to get started.</p>
          </div>
        ) : (
          tasks.map((task) => (
            <div
              key={task.id}
              style={{
                padding: '10px 16px',
                borderBottom: '1px solid var(--border)',
                display: 'flex',
                flexDirection: 'column',
                gap: 4,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <span
                  style={{
                    fontSize: '0.78rem',
                    color: 'var(--text-primary)',
                    fontWeight: 500,
                    textTransform: 'capitalize',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {task.task_type.replace(/_/g, ' ')}
                </span>
                <span className={taskStatusBadgeClass(task.status)}>{task.status}</span>
              </div>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                {fmtRelTime(task.created_at)}
              </span>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

// ── Mode selector ──────────────────────────────────────────────────────────────

const MODES: Array<{ id: Mode; label: string; icon: LucideIcon }> = [
  { id: 'literature',  label: 'Literature Review',   icon: BookOpen  },
  { id: 'paper',       label: 'Write Paper',         icon: FileText  },
  { id: 'hypotheses',  label: 'Generate Hypotheses', icon: Lightbulb },
]

// ── Main Research page ─────────────────────────────────────────────────────────

export default function Research() {
  const { activeProject } = useProjectStore()

  const [messages, setMessages]         = useState<ChatMessage[]>([])
  const [inputText, setInputText]       = useState('')
  const [isStreaming, setIsStreaming]   = useState(false)
  const [currentStage, setCurrentStage] = useState('')
  const [mode, setMode]                 = useState<Mode>('literature')

  const chatEndRef  = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // Scroll to bottom on new messages
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // Auto-resize textarea
  const resizeTextarea = useCallback(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    const lineH = parseInt(getComputedStyle(el).lineHeight, 10) || 22
    const maxH  = lineH * 6
    el.style.height = `${Math.min(el.scrollHeight, maxH)}px`
  }, [])

  useEffect(() => {
    resizeTextarea()
  }, [inputText, resizeTextarea])

  // WebSocket: stream tokens
  useWebSocket('stream_token', useCallback((msg: WSMessage) => {
    const token = msg['token'] as string | undefined
    const done  = msg['done']  as boolean | undefined

    if (done) {
      setIsStreaming(false)
      setCurrentStage('')
      return
    }

    if (token == null) return

    setIsStreaming(true)
    setMessages((prev) => {
      const copy = [...prev]
      const last = copy[copy.length - 1]
      if (last && last.role === 'assistant') {
        return [...copy.slice(0, -1), { ...last, content: last.content + token }]
      }
      return [...copy, { role: 'assistant', content: token }]
    })
  }, []))

  // WebSocket: agent stage updates
  useWebSocket('agent_update', useCallback((msg: WSMessage) => {
    const stage = msg['message'] as string | undefined
    if (stage) setCurrentStage(stage)
  }, []))

  // Send a query
  const handleSend = useCallback(() => {
    const query = inputText.trim()
    if (!query || isStreaming) return

    const userMsg: ChatMessage = { role: 'user', content: query }
    const assistantMsg: ChatMessage = { role: 'assistant', content: '' }

    setMessages((prev) => [...prev, userMsg, assistantMsg])
    setInputText('')
    setIsStreaming(true)
    setCurrentStage('Initialising...')

    wsSend({
      type: 'research_query',
      query,
      mode,
      project_id: activeProject?.id ?? null,
    })
  }, [inputText, isStreaming, mode, activeProject])

  const handleKeyDown = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        handleSend()
      }
    },
    [handleSend],
  )

  const handleChange = useCallback((e: ChangeEvent<HTMLTextAreaElement>) => {
    setInputText(e.target.value)
  }, [])

  return (
    <div
      style={{
        display: 'flex',
        height: '100%',
        overflow: 'hidden',
      }}
    >
      {/* ── Chat area ─────────────────────────────────────────────────────────── */}
      <div
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          minWidth: 0,
          overflow: 'hidden',
        }}
      >
        {/* Mode selector */}
        <div
          style={{
            display: 'flex',
            gap: 8,
            padding: '12px 20px',
            borderBottom: '1px solid var(--border)',
            background: 'var(--bg-elevated)',
            flexShrink: 0,
            flexWrap: 'wrap',
          }}
        >
          {MODES.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setMode(id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '6px 14px',
                borderRadius: 99,
                border: '1px solid',
                borderColor: mode === id ? 'var(--accent)' : 'var(--border)',
                background: mode === id ? 'var(--accent-dim)' : 'transparent',
                color: mode === id ? 'var(--accent)' : 'var(--text-secondary)',
                fontSize: '0.82rem',
                fontWeight: 500,
                cursor: 'pointer',
                transition: 'all var(--transition)',
              }}
            >
              <Icon size={13} />
              {label}
            </button>
          ))}

          {activeProject && (
            <span
              style={{
                marginLeft: 'auto',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '4px 10px',
                borderRadius: 99,
                background: 'var(--accent-dim)',
                border: '1px solid var(--border-strong)',
                fontSize: '0.75rem',
                color: 'var(--accent)',
                fontWeight: 500,
                whiteSpace: 'nowrap',
              }}
            >
              {activeProject.name}
            </span>
          )}
        </div>

        {/* Chat history */}
        <div
          style={{
            flex: 1,
            overflowY: 'auto',
            padding: '20px 24px',
          }}
        >
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">Ψ</div>
              <h5>PhysicsAI Research Assistant</h5>
              <p>
                Select a mode above and ask anything about physics research — literature
                synthesis, paper writing, or hypothesis generation.
              </p>
            </div>
          ) : (
            <div className="chat-wrap">
              {messages.map((msg, i) => (
                <ChatMsg
                  key={i}
                  msg={msg}
                  isLast={i === messages.length - 1}
                  isStreaming={isStreaming}
                />
              ))}
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        {/* Thinking bar */}
        {isStreaming && (
          <div style={{ padding: '0 24px 8px' }}>
            <div className="thinking-bar">
              <div className="pai-spinner" />
              <span>{currentStage || 'Thinking...'}</span>
            </div>
          </div>
        )}

        {/* Input area */}
        <div
          style={{
            padding: '12px 20px 16px',
            borderTop: '1px solid var(--border)',
            background: 'var(--bg-elevated)',
            flexShrink: 0,
            display: 'flex',
            gap: 10,
            alignItems: 'flex-end',
          }}
        >
          <textarea
            ref={textareaRef}
            className="form-control"
            value={inputText}
            onChange={handleChange}
            onKeyDown={handleKeyDown}
            rows={1}
            placeholder={
              mode === 'literature'
                ? 'Ask about any physics topic for a literature review...'
                : mode === 'paper'
                ? 'Describe the paper you want to write...'
                : 'Describe a physics domain to generate hypotheses...'
            }
            disabled={isStreaming}
            style={{
              flex: 1,
              resize: 'none',
              overflow: 'hidden',
              lineHeight: 1.55,
              minHeight: 42,
              maxHeight: 132,
              transition: 'border-color var(--transition)',
            }}
          />
          <button
            onClick={handleSend}
            disabled={!inputText.trim() || isStreaming}
            className="btn btn-primary"
            title="Send (Enter)"
            style={{
              flexShrink: 0,
              width: 42,
              height: 42,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: 0,
              borderRadius: 'var(--radius-sm)',
            }}
          >
            {isStreaming ? (
              <div className="pai-spinner" style={{ width: 16, height: 16, borderWidth: 2 }} />
            ) : (
              <Send size={16} />
            )}
          </button>
        </div>
      </div>

      {/* ── Tasks sidebar (hidden on mobile) ──────────────────────────────────── */}
      <TasksSidebar projectId={activeProject?.id} />
    </div>
  )
}
