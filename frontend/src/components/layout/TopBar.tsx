import { useState, useEffect, useCallback } from 'react'
import { Menu, Search } from 'lucide-react'
import { useSidebarStore, useThemeStore } from '@/store'
import type { Theme } from '@/types'

interface TopBarProps {
  title: string
  subtitle?: string
}

interface ThemeSwatch {
  id: Theme
  color: string
  label: string
}

const THEME_SWATCHES: ThemeSwatch[] = [
  { id: 'slate-ion',       color: '#58a6ff', label: 'Slate Ion'       },
  { id: 'obsidian-green',  color: '#00e676', label: 'Obsidian Green'  },
  { id: 'graphite-violet', color: '#a855f7', label: 'Graphite Violet' },
  { id: 'deep-space',      color: '#ff6b6b', label: 'Deep Space'      },
  { id: 'cloud-light',     color: '#2563eb', label: 'Cloud Light'     },
]

function useBackendStatus(intervalMs = 30_000) {
  const [online, setOnline] = useState<boolean | null>(null)

  const ping = useCallback(async () => {
    try {
      const res = await fetch('/health', { signal: AbortSignal.timeout(5000) })
      setOnline(res.ok)
    } catch {
      setOnline(false)
    }
  }, [])

  useEffect(() => {
    ping()
    const id = setInterval(ping, intervalMs)
    return () => clearInterval(id)
  }, [ping, intervalMs])

  return online
}

export default function TopBar({ title, subtitle }: TopBarProps) {
  const { toggle }           = useSidebarStore()
  const { theme, setTheme }  = useThemeStore()
  const online               = useBackendStatus()

  function openCommandPalette() {
    window.dispatchEvent(new CustomEvent('open-cmd-palette'))
  }

  // Status label and dot modifier
  const statusClass = online === null ? 'degraded' : online ? 'online' : 'offline'
  const statusLabel = online === null ? 'Connecting…' : online ? 'Connected' : 'Offline'

  return (
    <header className="topbar">
      {/* Left: hamburger + title */}
      <button
        className="btn btn-ghost btn-sm"
        onClick={toggle}
        aria-label="Toggle sidebar"
        style={{ padding: '4px 6px', flexShrink: 0 }}
      >
        <Menu size={18} />
      </button>

      <div className="topbar-title">
        <span style={{ fontWeight: 700 }}>{title}</span>
        {subtitle && (
          <span
            style={{
              fontWeight: 400,
              fontSize: '0.78rem',
              color: 'var(--text-muted)',
              marginLeft: 10,
            }}
          >
            {subtitle}
          </span>
        )}
      </div>

      {/* Right actions */}
      <div className="topbar-actions">
        {/* Command palette trigger */}
        <button
          className="btn btn-ghost btn-sm"
          onClick={openCommandPalette}
          aria-label="Open command palette (⌘K)"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            color: 'var(--text-muted)',
          }}
        >
          <Search size={15} />
          <kbd
            style={{
              fontSize: '0.72rem',
              background: 'var(--bg-card)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
              padding: '1px 5px',
              color: 'var(--text-secondary)',
              fontFamily: 'inherit',
              lineHeight: 1.5,
            }}
          >
            ⌘K
          </kbd>
        </button>

        {/* Theme swatches */}
        <div
          style={{ display: 'flex', alignItems: 'center', gap: 5 }}
          role="group"
          aria-label="Theme selector"
        >
          {THEME_SWATCHES.map((swatch) => (
            <button
              key={swatch.id}
              className={`theme-swatch${theme === swatch.id ? ' active' : ''}`}
              onClick={() => setTheme(swatch.id)}
              aria-label={`Switch to ${swatch.label} theme`}
              aria-pressed={theme === swatch.id}
              style={{ backgroundColor: swatch.color }}
            />
          ))}
        </div>

        {/* Backend status */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            fontSize: '0.78rem',
            color: 'var(--text-muted)',
            userSelect: 'none',
          }}
          aria-live="polite"
          aria-label={`Backend status: ${statusLabel}`}
        >
          <span className={`status-dot ${statusClass}`} aria-hidden="true" />
          <span>{statusLabel}</span>
        </div>
      </div>
    </header>
  )
}
