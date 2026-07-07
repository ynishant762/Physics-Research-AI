import { useState, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Palette, Cpu, Keyboard, Info, ExternalLink, CheckCircle, XCircle, AlertCircle } from 'lucide-react'
import { api } from '@/api'
import { useThemeStore, useSidebarStore } from '@/store'
import type { Theme } from '@/types'

// ── Constants ─────────────────────────────────────────────────────────────────

const CATEGORIES = [
  { key: 'appearance',  label: 'Appearance',         icon: <Palette  size={16} /> },
  { key: 'models',      label: 'Models',              icon: <Cpu      size={16} /> },
  { key: 'shortcuts',   label: 'Keyboard Shortcuts',  icon: <Keyboard size={16} /> },
  { key: 'about',       label: 'About',               icon: <Info     size={16} /> },
] as const

type Category = (typeof CATEGORIES)[number]['key']

const THEMES: { id: Theme; label: string; colors: string[] }[] = [
  { id: 'slate-ion',       label: 'Slate Ion',        colors: ['#58a6ff', '#0d1117', '#21262d'] },
  { id: 'obsidian-green',  label: 'Obsidian Green',   colors: ['#00e676', '#030712', '#111827'] },
  { id: 'graphite-violet', label: 'Graphite Violet',  colors: ['#a855f7', '#0f0f14', '#1e1e2d'] },
  { id: 'deep-space',      label: 'Deep Space',       colors: ['#ff6b6b', '#05050a', '#131320'] },
]

const ANIM_SPEEDS = [
  { value: 'normal',  label: 'Normal'  },
  { value: 'reduced', label: 'Reduced' },
  { value: 'none',    label: 'None'    },
]

const SHORTCUTS = [
  { keys: ['Ctrl+K', '⌘K'],  description: 'Open command palette'  },
  { keys: ['Ctrl+/'],         description: 'Focus search'          },
  { keys: ['Esc'],            description: 'Close modal / palette' },
  { keys: ['G', 'D'],         description: 'Go to Dashboard'       },
  { keys: ['G', 'R'],         description: 'Go to Research'        },
]

// ── Appearance Section ────────────────────────────────────────────────────────

function AppearanceSection() {
  const { theme, setTheme } = useThemeStore()
  const { collapsed, toggle } = useSidebarStore()
  const [animSpeed, setAnimSpeed] = useState<string>(
    () => localStorage.getItem('pai-anim') ?? 'normal',
  )

  const handleAnimChange = (value: string) => {
    setAnimSpeed(value)
    localStorage.setItem('pai-anim', value)
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 28 }}>
      {/* Theme selector */}
      <div>
        <p
          style={{
            margin: '0 0 14px',
            fontSize: '0.72rem',
            fontWeight: 600,
            textTransform: 'uppercase',
            letterSpacing: '0.06em',
            color: 'var(--text-muted)',
          }}
        >
          Theme
        </p>
        <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
          {THEMES.map((t) => (
            <button
              key={t.id}
              onClick={() => setTheme(t.id)}
              style={{
                width: 140,
                border: `2px solid ${theme === t.id ? 'var(--accent)' : 'var(--border)'}`,
                borderRadius: 'var(--radius)',
                background: t.colors[1],
                padding: '14px 12px',
                cursor: 'pointer',
                display: 'flex',
                flexDirection: 'column',
                gap: 10,
                alignItems: 'flex-start',
                transition: 'border-color var(--transition), box-shadow var(--transition)',
                boxShadow: theme === t.id ? '0 0 0 1px var(--accent-dim)' : 'none',
              }}
              title={t.label}
            >
              {/* Preview dots */}
              <div style={{ display: 'flex', gap: 5 }}>
                {t.colors.map((color, i) => (
                  <div
                    key={i}
                    style={{
                      width: 14,
                      height: 14,
                      borderRadius: '50%',
                      background: color,
                      border: '1px solid rgba(255,255,255,0.15)',
                    }}
                  />
                ))}
              </div>
              <span
                style={{
                  fontSize: '0.78rem',
                  fontWeight: 500,
                  color: '#e6edf3',
                  lineHeight: 1.3,
                }}
              >
                {t.label}
              </span>
            </button>
          ))}
        </div>
      </div>

      {/* Animation speed */}
      <div>
        <label
          style={{
            display: 'block',
            marginBottom: 8,
            fontSize: '0.84rem',
            fontWeight: 500,
            color: 'var(--text-secondary)',
          }}
        >
          Animation Speed
        </label>
        <select
          className="form-select"
          value={animSpeed}
          onChange={(e) => handleAnimChange(e.target.value)}
          style={{ width: 200 }}
        >
          {ANIM_SPEEDS.map((s) => (
            <option key={s.value} value={s.value}>{s.label}</option>
          ))}
        </select>
      </div>

      {/* Sidebar default */}
      <div>
        <label
          style={{
            display: 'block',
            marginBottom: 10,
            fontSize: '0.84rem',
            fontWeight: 500,
            color: 'var(--text-secondary)',
          }}
        >
          Sidebar Default
        </label>
        <div
          style={{
            display: 'flex',
            gap: 10,
          }}
        >
          {['Expanded', 'Collapsed'].map((opt) => {
            const isCollapsedOpt = opt === 'Collapsed'
            const isActive       = isCollapsedOpt === collapsed
            return (
              <button
                key={opt}
                onClick={() => {
                  if (isCollapsedOpt !== collapsed) toggle()
                }}
                className={isActive ? 'btn btn-primary btn-sm' : 'btn btn-ghost btn-sm'}
              >
                {opt}
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}

// ── Models Section ────────────────────────────────────────────────────────────

function ModelsSection() {
  const { data, isLoading, isError } = useQuery({
    queryKey: ['observability-dashboard'],
    queryFn: () => api.observability.dashboard(),
    staleTime: 60_000,
  })

  // Try to extract model list from dashboard response
  const models: Array<{ name: string; healthy: boolean; requests?: number }> =
    (data?.models ?? data?.router?.models ?? []).map((m: Record<string, unknown>) => ({
      name: (m.name ?? m.model_id ?? 'Unknown') as string,
      healthy: (m.healthy ?? (m.health_score == null || (m.health_score as number) > 0.5)) as boolean,
      requests: (m.requests_processed ?? m.requests ?? undefined) as number | undefined,
    }))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {isLoading && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {[...Array(4)].map((_, i) => (
            <div key={i} style={{ height: 48, borderRadius: 'var(--radius)', background: 'var(--bg-card)' }} />
          ))}
        </div>
      )}

      {isError && (
        <p style={{ color: 'var(--danger)', fontSize: '0.84rem' }}>
          Unable to reach observability endpoint.
        </p>
      )}

      {!isLoading && !isError && models.length === 0 && (
        <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>
          No models reported by the backend.
        </p>
      )}

      {models.map((m) => (
        <div
          key={m.name}
          className="card"
          style={{
            padding: '12px 16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <div
              className={`status-dot ${m.healthy ? 'online' : 'degraded'}`}
              title={m.healthy ? 'Healthy' : 'Degraded'}
            />
            <span style={{ fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)' }}>
              {m.name}
            </span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            {m.requests != null && (
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                {m.requests.toLocaleString()} reqs
              </span>
            )}
            <span className={`badge ${m.healthy ? 'badge-success' : 'badge-warning'}`}>
              {m.healthy ? 'healthy' : 'degraded'}
            </span>
          </div>
        </div>
      ))}

      <p
        style={{
          margin: 0,
          padding: '12px 16px',
          background: 'var(--bg-card)',
          borderRadius: 'var(--radius)',
          border: '1px solid var(--border)',
          fontSize: '0.78rem',
          color: 'var(--text-muted)',
          lineHeight: 1.6,
        }}
      >
        Models are managed by the backend registry. Use the API to configure routing.
      </p>
    </div>
  )
}

// ── Keyboard Shortcuts Section ────────────────────────────────────────────────

function ShortcutsSection() {
  return (
    <div
      style={{
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius)',
        overflow: 'hidden',
      }}
    >
      <table style={{ width: '100%', borderCollapse: 'collapse' }}>
        <thead>
          <tr style={{ background: 'var(--bg-card)', borderBottom: '1px solid var(--border)' }}>
            <th
              style={{
                padding: '10px 16px',
                fontSize: '0.70rem',
                fontWeight: 600,
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                color: 'var(--text-muted)',
                textAlign: 'left',
                width: 180,
              }}
            >
              Shortcut
            </th>
            <th
              style={{
                padding: '10px 16px',
                fontSize: '0.70rem',
                fontWeight: 600,
                textTransform: 'uppercase',
                letterSpacing: '0.04em',
                color: 'var(--text-muted)',
                textAlign: 'left',
              }}
            >
              Action
            </th>
          </tr>
        </thead>
        <tbody>
          {SHORTCUTS.map((s, idx) => (
            <tr
              key={idx}
              style={{
                borderBottom: idx < SHORTCUTS.length - 1 ? '1px solid var(--border)' : 'none',
                background: idx % 2 === 0 ? 'transparent' : 'var(--bg-card)',
              }}
            >
              <td style={{ padding: '10px 16px' }}>
                <div style={{ display: 'flex', gap: 4, alignItems: 'center' }}>
                  {s.keys.map((k, ki) => (
                    <span key={ki} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                      {ki > 0 && (
                        <span style={{ fontSize: '0.70rem', color: 'var(--text-muted)' }}>/</span>
                      )}
                      <kbd
                        style={{
                          display: 'inline-block',
                          padding: '2px 7px',
                          background: 'var(--bg-elevated)',
                          border: '1px solid var(--border-strong)',
                          borderRadius: 'var(--radius-sm)',
                          fontSize: '0.75rem',
                          fontFamily: "'JetBrains Mono', monospace",
                          color: 'var(--text-primary)',
                          boxShadow: '0 1px 2px rgba(0,0,0,0.3)',
                        }}
                      >
                        {k}
                      </kbd>
                    </span>
                  ))}
                </div>
              </td>
              <td
                style={{
                  padding: '10px 16px',
                  fontSize: '0.84rem',
                  color: 'var(--text-secondary)',
                }}
              >
                {s.description}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// ── About Section ─────────────────────────────────────────────────────────────

function AboutSection() {
  const { data: health, isLoading } = useQuery({
    queryKey: ['health-detailed'],
    queryFn: () => api.health.detailed(),
    staleTime: 30_000,
  })

  const services = [
    { key: 'postgres',  label: 'PostgreSQL'  },
    { key: 'chromadb',  label: 'ChromaDB'    },
    { key: 'neo4j',     label: 'Neo4j'       },
    { key: 'ollama',    label: 'Ollama'      },
  ]

  function getStatus(key: string): 'ok' | 'degraded' | 'unknown' {
    if (!health) return 'unknown'
    const val =
      health[key] ??
      health?.services?.[key] ??
      health?.components?.[key]
    if (val == null) return 'unknown'
    if (typeof val === 'boolean') return val ? 'ok' : 'degraded'
    if (typeof val === 'string')  return val === 'ok' || val === 'healthy' ? 'ok' : 'degraded'
    if (typeof val === 'object' && val !== null) {
      const v = val as Record<string, unknown>
      const status = v.status ?? v.healthy
      if (typeof status === 'boolean') return status ? 'ok' : 'degraded'
      if (typeof status === 'string')  return status === 'ok' || status === 'healthy' ? 'ok' : 'degraded'
    }
    return 'unknown'
  }

  function StatusIcon({ status }: { status: 'ok' | 'degraded' | 'unknown' }) {
    if (status === 'ok')       return <CheckCircle size={15} style={{ color: 'var(--success)' }} />
    if (status === 'degraded') return <XCircle     size={15} style={{ color: 'var(--danger)'  }} />
    return <AlertCircle size={15} style={{ color: 'var(--warning)' }} />
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
      {/* App info */}
      <div className="card" style={{ padding: '20px 22px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 14, marginBottom: 12 }}>
          <div
            style={{
              width: 40,
              height: 40,
              background: 'var(--accent)',
              borderRadius: 'var(--radius-sm)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--bg-base)',
              fontWeight: 700,
              fontSize: '1rem',
              flexShrink: 0,
              boxShadow: '0 0 12px var(--accent-glow)',
            }}
          >
            Ψ
          </div>
          <div>
            <h3
              style={{
                margin: 0,
                fontSize: '1.05rem',
                fontWeight: 700,
                color: 'var(--text-primary)',
              }}
            >
              PhysicsAI
            </h3>
            <span className="badge badge-accent" style={{ marginTop: 2 }}>v1.0.0</span>
          </div>
        </div>
        <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          Autonomous multi-agent research platform for physics. Combines LLM-powered agents, a
          56-tool physics engine, knowledge graph, and arXiv ingestion to accelerate scientific
          discovery.
        </p>
      </div>

      {/* Backend health */}
      <div>
        <p
          style={{
            margin: '0 0 12px',
            fontSize: '0.72rem',
            fontWeight: 600,
            textTransform: 'uppercase',
            letterSpacing: '0.06em',
            color: 'var(--text-muted)',
          }}
        >
          Backend Services
        </p>

        <div
          style={{
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius)',
            overflow: 'hidden',
          }}
        >
          {isLoading ? (
            <div style={{ padding: '16px', color: 'var(--text-muted)', fontSize: '0.84rem' }}>
              Checking health…
            </div>
          ) : (
            services.map((svc, idx) => {
              const status = getStatus(svc.key)
              return (
                <div
                  key={svc.key}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '10px 16px',
                    borderBottom: idx < services.length - 1 ? '1px solid var(--border)' : 'none',
                    background: idx % 2 === 0 ? 'transparent' : 'var(--bg-card)',
                  }}
                >
                  <span style={{ fontSize: '0.84rem', color: 'var(--text-primary)', fontWeight: 500 }}>
                    {svc.label}
                  </span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span
                      className={`badge ${
                        status === 'ok' ? 'badge-success' :
                        status === 'degraded' ? 'badge-danger' : 'badge-warning'
                      }`}
                    >
                      {status}
                    </span>
                    <StatusIcon status={status} />
                  </div>
                </div>
              )
            })
          )}
        </div>
      </div>

      {/* Backend docs link */}
      <a
        href="http://localhost:8000/docs"
        target="_blank"
        rel="noopener noreferrer"
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 8,
          fontSize: '0.84rem',
          color: 'var(--accent)',
          textDecoration: 'none',
          fontWeight: 500,
        }}
      >
        <ExternalLink size={14} />
        Backend API Docs (localhost:8000/docs)
      </a>
    </div>
  )
}

// ── Main Page ─────────────────────────────────────────────────────────────────

export default function Settings() {
  const [active, setActive] = useState<Category>('appearance')

  const sectionContent: Record<Category, React.ReactNode> = {
    appearance: <AppearanceSection />,
    models:     <ModelsSection />,
    shortcuts:  <ShortcutsSection />,
    about:      <AboutSection />,
  }

  return (
    <div
      style={{
        display: 'flex',
        gap: 0,
        height: 'calc(100vh - var(--topbar-h))',
        overflow: 'hidden',
      }}
    >
      {/* ── Left nav ─────────────────────────────────────────────────────── */}
      <div
        style={{
          width: 180,
          flexShrink: 0,
          borderRight: '1px solid var(--border)',
          padding: '16px 0',
          overflowY: 'auto',
        }}
      >
        {CATEGORIES.map((cat) => {
          const isActive = active === cat.key
          return (
            <button
              key={cat.key}
              onClick={() => setActive(cat.key)}
              style={{
                width: '100%',
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                padding: '9px 16px',
                border: 'none',
                background: isActive ? 'var(--accent-dim)' : 'transparent',
                color: isActive ? 'var(--accent)' : 'var(--text-secondary)',
                fontSize: '0.84rem',
                fontWeight: isActive ? 600 : 500,
                cursor: 'pointer',
                textAlign: 'left',
                borderRadius: 0,
                transition: 'background var(--transition), color var(--transition)',
              }}
            >
              <span style={{ flexShrink: 0 }}>{cat.icon}</span>
              {cat.label}
            </button>
          )
        })}
      </div>

      {/* ── Right content ─────────────────────────────────────────────────── */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '28px 32px' }}>
        <h2
          style={{
            margin: '0 0 24px',
            fontSize: '1rem',
            fontWeight: 700,
            color: 'var(--text-primary)',
          }}
        >
          {CATEGORIES.find((c) => c.key === active)?.label}
        </h2>
        {sectionContent[active]}
      </div>
    </div>
  )
}
