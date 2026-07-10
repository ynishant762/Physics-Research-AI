import { useState, useRef, useEffect } from 'react'
import { NavLink } from 'react-router-dom'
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
  Upload,
  LayoutDashboard,
  Settings,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  ChevronDown,
  Sparkles,
  GitFork,
  Clock,
  Link2,
  Brain,
  Sigma,
  FlaskConical,
  Workflow,
} from 'lucide-react'
import { useSidebarStore, useProjectStore } from '@/store'
import type { Project } from '@/types'

interface NavItem {
  to: string
  icon: React.ReactNode
  label: string
}

const AGENTS: NavItem[] = [
  { to: '/ask',          icon: <Sparkles      size={18} />, label: 'Physics Q&A'  },
  { to: '/pipeline',     icon: <Workflow      size={18} />, label: 'Pipeline'     },
  { to: '/research',     icon: <MessageSquare size={18} />, label: 'Research'     },
  { to: '/papers',       icon: <BookOpen      size={18} />, label: 'Papers'       },
  { to: '/teaching',     icon: <GraduationCap size={18} />, label: 'Teaching'     },
  { to: '/math',         icon: <Calculator    size={18} />, label: 'Math Solver'  },
  { to: '/simulation',   icon: <Cpu           size={18} />, label: 'Simulation'   },
  { to: '/verification', icon: <ShieldCheck   size={18} />, label: 'Verification' },
  { to: '/hypotheses',   icon: <Lightbulb     size={18} />, label: 'Hypotheses'   },
]

const KNOWLEDGE: NavItem[] = [
  { to: '/notebook',       icon: <NotebookPen size={18} />, label: 'Notebook'        },
  { to: '/knowledge',      icon: <Network     size={18} />, label: 'Knowledge Graph' },
  { to: '/equations',      icon: <Sigma       size={18} />, label: 'Equations'       },
  { to: '/contradictions', icon: <GitFork     size={18} />, label: 'Contradictions'  },
  { to: '/temporal',       icon: <Clock       size={18} />, label: 'Temporal'        },
  { to: '/analogies',      icon: <Link2       size={18} />, label: 'Analogies'       },
  { to: '/active-learning',   icon: <Brain         size={18} />, label: 'Active Learning'  },
  { to: '/reproducibility',   icon: <FlaskConical  size={18} />, label: 'Reproducibility' },
  { to: '/upload',            icon: <Upload        size={18} />, label: 'Upload'           },
]

const SYSTEM: NavItem[] = [
  { to: '/dashboard', icon: <LayoutDashboard size={18} />, label: 'Dashboard' },
  { to: '/settings',  icon: <Settings        size={18} />, label: 'Settings'  },
]

function SidebarNavItem({ item, collapsed }: { item: NavItem; collapsed: boolean }) {
  return (
    <NavLink
      to={item.to}
      className={({ isActive }) => `sidebar-item${isActive ? ' active' : ''}`}
      title={collapsed ? item.label : undefined}
    >
      <span className="sidebar-icon">{item.icon}</span>
      <span className="sidebar-label">{item.label}</span>
    </NavLink>
  )
}

function SidebarSection({
  label,
  items,
  collapsed,
}: {
  label: string
  items: NavItem[]
  collapsed: boolean
}) {
  return (
    <div>
      <div className="sidebar-section-label">{label}</div>
      {items.map((item) => (
        <SidebarNavItem key={item.to} item={item} collapsed={collapsed} />
      ))}
    </div>
  )
}

function ProjectSwitcher({ collapsed }: { collapsed: boolean }) {
  const { activeProject, projects, setActiveProject } = useProjectStore()
  const [open, setOpen] = useState(false)
  const dropdownRef = useRef<HTMLDivElement>(null)

  // Close dropdown when clicking outside
  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    if (open) document.addEventListener('mousedown', handleClick)
    return () => document.removeEventListener('mousedown', handleClick)
  }, [open])

  function handleSelect(p: Project) {
    setActiveProject(p)
    setOpen(false)
  }

  if (collapsed) {
    return (
      <div
        className="sidebar-item"
        title={activeProject?.name ?? 'No Project'}
        style={{ justifyContent: 'center', cursor: 'pointer' }}
        onClick={() => !collapsed && setOpen((o) => !o)}
      >
        <span className="sidebar-icon">
          <FolderOpen size={18} />
        </span>
      </div>
    )
  }

  return (
    <div ref={dropdownRef} style={{ position: 'relative', margin: '4px 8px' }}>
      <button
        className="sidebar-item"
        style={{
          width: '100%',
          border: 'none',
          background: 'none',
          textAlign: 'left',
          justifyContent: 'space-between',
          cursor: 'pointer',
        }}
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-haspopup="listbox"
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: 10, minWidth: 0 }}>
          <span className="sidebar-icon">
            <FolderOpen size={18} />
          </span>
          <span
            className="sidebar-label project-name"
            style={{
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
              color: 'var(--text-primary)',
            }}
          >
            {activeProject?.name ?? 'No Project'}
          </span>
        </span>
        <ChevronDown
          size={14}
          style={{
            flexShrink: 0,
            color: 'var(--text-muted)',
            transform: open ? 'rotate(180deg)' : 'none',
            transition: 'transform var(--transition)',
          }}
        />
      </button>

      {open && projects.length > 0 && (
        <div
          role="listbox"
          style={{
            position: 'absolute',
            bottom: '100%',
            left: 0,
            right: 0,
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border-strong)',
            borderRadius: 'var(--radius)',
            boxShadow: 'var(--shadow-lg)',
            zIndex: 200,
            overflow: 'hidden',
            marginBottom: 4,
          }}
        >
          {projects.map((p) => (
            <button
              key={p.id}
              role="option"
              aria-selected={activeProject?.id === p.id}
              onClick={() => handleSelect(p)}
              style={{
                width: '100%',
                display: 'block',
                textAlign: 'left',
                padding: '8px 14px',
                fontSize: '0.84rem',
                fontWeight: 500,
                background:
                  activeProject?.id === p.id ? 'var(--accent-dim)' : 'transparent',
                color:
                  activeProject?.id === p.id ? 'var(--accent)' : 'var(--text-secondary)',
                border: 'none',
                cursor: 'pointer',
                transition: 'background var(--transition), color var(--transition)',
                whiteSpace: 'nowrap',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
              }}
              onMouseEnter={(e) => {
                if (activeProject?.id !== p.id) {
                  ;(e.currentTarget as HTMLButtonElement).style.background =
                    'var(--bg-card)'
                  ;(e.currentTarget as HTMLButtonElement).style.color =
                    'var(--text-primary)'
                }
              }}
              onMouseLeave={(e) => {
                if (activeProject?.id !== p.id) {
                  ;(e.currentTarget as HTMLButtonElement).style.background = 'transparent'
                  ;(e.currentTarget as HTMLButtonElement).style.color =
                    'var(--text-secondary)'
                }
              }}
            >
              {p.name}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

export default function Sidebar() {
  const { collapsed, toggle } = useSidebarStore()

  return (
    <aside className={`sidebar${collapsed ? ' collapsed' : ''}`} aria-label="Main navigation">
      {/* Logo area */}
      <div className="sidebar-logo">
        <div
          className="sidebar-logo-mark"
          aria-hidden="true"
          title="PhysicsAI"
        >
          Ψ
        </div>
        <span className="sidebar-logo-text">PhysicsAI</span>

        {/* Push toggle to the right when expanded */}
        <button
          onClick={toggle}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          style={{
            marginLeft: 'auto',
            background: 'none',
            border: 'none',
            color: 'var(--text-muted)',
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            padding: 4,
            borderRadius: 'var(--radius-sm)',
            flexShrink: 0,
            transition: 'color var(--transition)',
          }}
          onMouseEnter={(e) =>
            ((e.currentTarget as HTMLButtonElement).style.color = 'var(--text-primary)')
          }
          onMouseLeave={(e) =>
            ((e.currentTarget as HTMLButtonElement).style.color = 'var(--text-muted)')
          }
        >
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
        </button>
      </div>

      {/* Navigation */}
      <nav className="sidebar-nav">
        <SidebarSection label="Agents"    items={AGENTS}    collapsed={collapsed} />
        <SidebarSection label="Knowledge" items={KNOWLEDGE} collapsed={collapsed} />
        <SidebarSection label="System"    items={SYSTEM}    collapsed={collapsed} />
      </nav>

      {/* Project switcher footer */}
      <div className="sidebar-footer">
        <ProjectSwitcher collapsed={collapsed} />
      </div>
    </aside>
  )
}
