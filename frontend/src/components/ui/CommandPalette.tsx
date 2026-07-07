import { useState, useEffect, useCallback, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  MessageSquare,
  BookOpen,
  GraduationCap,
  Calculator,
  Cpu,
  ShieldCheck,
  Lightbulb,
  NotebookPen,
  Network,
  LayoutDashboard,
  Settings,
  Upload,
  type LucideIcon,
} from 'lucide-react'

interface Command {
  label: string
  path: string
  icon: LucideIcon
  description: string
}

const COMMANDS: Command[] = [
  { label: 'Research',       path: '/research',    icon: MessageSquare,   description: 'Literature review & synthesis' },
  { label: 'Papers',         path: '/papers',      icon: BookOpen,        description: 'Browse paper library' },
  { label: 'Teaching',       path: '/teaching',    icon: GraduationCap,   description: 'Explain concepts' },
  { label: 'Math Solver',    path: '/math',        icon: Calculator,      description: 'Symbolic math & equations' },
  { label: 'Simulation',     path: '/simulation',  icon: Cpu,             description: '56 physics engine tools' },
  { label: 'Verification',   path: '/verification',icon: ShieldCheck,     description: 'Verify claims' },
  { label: 'Hypotheses',     path: '/hypotheses',  icon: Lightbulb,       description: 'Generate hypotheses' },
  { label: 'Notebook',       path: '/notebook',    icon: NotebookPen,     description: 'Research notes' },
  { label: 'Knowledge Graph',path: '/knowledge',   icon: Network,         description: 'Concepts & relations' },
  { label: 'Dashboard',      path: '/dashboard',   icon: LayoutDashboard, description: 'System metrics' },
  { label: 'Settings',       path: '/settings',    icon: Settings,        description: 'Preferences' },
  { label: 'Upload',         path: '/upload',      icon: Upload,          description: 'Add papers & data' },
]

export default function CommandPalette() {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [focusedIndex, setFocusedIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const navigate = useNavigate()

  const filtered = COMMANDS.filter((cmd) => {
    const q = query.toLowerCase()
    return (
      cmd.label.toLowerCase().includes(q) ||
      cmd.description.toLowerCase().includes(q)
    )
  })

  const openPalette = useCallback(() => {
    setOpen(true)
    setQuery('')
    setFocusedIndex(0)
  }, [])

  const closePalette = useCallback(() => {
    setOpen(false)
    setQuery('')
    setFocusedIndex(0)
  }, [])

  const selectCommand = useCallback(
    (cmd: Command) => {
      navigate(cmd.path)
      closePalette()
    },
    [navigate, closePalette],
  )

  // Listen for custom DOM event 'open-cmd-palette'
  useEffect(() => {
    const handler = () => openPalette()
    window.addEventListener('open-cmd-palette', handler)
    return () => window.removeEventListener('open-cmd-palette', handler)
  }, [openPalette])

  // Global Ctrl+K / Cmd+K shortcut
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault()
        if (open) {
          closePalette()
        } else {
          openPalette()
        }
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [open, openPalette, closePalette])

  // Keyboard navigation inside palette
  useEffect(() => {
    if (!open) return

    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        closePalette()
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        setFocusedIndex((i) => (i + 1) % Math.max(filtered.length, 1))
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        setFocusedIndex((i) =>
          i === 0 ? Math.max(filtered.length - 1, 0) : i - 1,
        )
      } else if (e.key === 'Enter') {
        e.preventDefault()
        const cmd = filtered[focusedIndex]
        if (cmd) selectCommand(cmd)
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [open, focusedIndex, filtered, selectCommand, closePalette])

  // Focus input when opened
  useEffect(() => {
    if (open) {
      // Slight delay to let the DOM render before focusing
      const id = setTimeout(() => inputRef.current?.focus(), 10)
      return () => clearTimeout(id)
    }
  }, [open])

  // Reset focused index when filtered list changes
  useEffect(() => {
    setFocusedIndex(0)
  }, [query])

  if (!open) return null

  return (
    <div className="cmd-backdrop" onClick={closePalette}>
      <div className="cmd-modal" onClick={(e) => e.stopPropagation()}>
        <input
          ref={inputRef}
          className="cmd-input"
          placeholder="Search commands..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="cmd-results">
          {filtered.length === 0 && (
            <div
              style={{
                padding: '16px 20px',
                fontSize: '0.84rem',
                color: 'var(--text-muted)',
              }}
            >
              No commands match &ldquo;{query}&rdquo;
            </div>
          )}
          {filtered.map((cmd, i) => {
            const Icon = cmd.icon
            return (
              <div
                key={cmd.path}
                className={`cmd-item${i === focusedIndex ? ' focused' : ''}`}
                onClick={() => selectCommand(cmd)}
                onMouseEnter={() => setFocusedIndex(i)}
              >
                <Icon size={16} style={{ flexShrink: 0, color: 'var(--accent)' }} />
                <span style={{ fontWeight: 500, color: 'var(--text-primary)' }}>
                  {cmd.label}
                </span>
                <span
                  style={{
                    fontSize: '0.78rem',
                    color: 'var(--text-muted)',
                    marginLeft: 'auto',
                  }}
                >
                  {cmd.description}
                </span>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
