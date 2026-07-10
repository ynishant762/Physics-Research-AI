import { useEffect, type ReactNode } from 'react'
import { useLocation } from 'react-router-dom'
import Sidebar from './Sidebar'
import TopBar  from './TopBar'
import CommandPalette from '@/components/ui/CommandPalette'
import { useSidebarStore, useProjectStore } from '@/store'

interface PageMeta {
  title: string
  subtitle?: string
}

const PAGE_TITLES: Record<string, PageMeta> = {
  '/dashboard':   { title: 'Dashboard',       subtitle: 'System health & metrics'            },
  '/pipeline':    { title: 'Research Pipeline',  subtitle: 'Multi-agent orchestrated research'  },
  '/research':    { title: 'Research',         subtitle: 'Multi-agent literature synthesis'   },
  '/papers':      { title: 'Papers',           subtitle: 'Your research library'              },
  '/teaching':    { title: 'Teaching',         subtitle: 'Interactive concept exploration'    },
  '/math':        { title: 'Math Solver',      subtitle: 'Equations & symbolic computation'   },
  '/simulation':  { title: 'Simulation',       subtitle: '56 physics engine tools'            },
  '/verification':{ title: 'Verification',     subtitle: 'Claim & derivation checking'        },
  '/hypotheses':  { title: 'Hypotheses',       subtitle: 'AI-generated research directions'   },
  '/notebook':    { title: 'Notebook',         subtitle: 'Persistent research notes'          },
  '/upload':      { title: 'Upload',           subtitle: 'Add papers & datasets'              },
  '/knowledge':   { title: 'Knowledge Graph',  subtitle: 'Concepts & relations'               },
  '/settings':         { title: 'Settings',         subtitle: 'Preferences & configuration'        },
  '/reproducibility':  { title: 'Reproducibility',  subtitle: 'Autonomous result reproduction'     },
}

const DEFAULT_META: PageMeta = { title: 'PhysicsAI' }

interface ShellProps {
  children: ReactNode
}

export default function Shell({ children }: ShellProps) {
  const { collapsed }  = useSidebarStore()
  const { setProjects, setActiveProject, projects } = useProjectStore()
  const location       = useLocation()

  // Determine page title from current pathname
  const meta = PAGE_TITLES[location.pathname] ?? DEFAULT_META

  // Load projects on mount
  useEffect(() => {
    let cancelled = false

    async function loadProjects() {
      try {
        const res = await fetch('/api/projects/')
        if (!res.ok) return
        const data: Array<{ id: string; name: string; topic?: string; description?: string; created_at: string }> =
          await res.json()
        if (cancelled) return
        setProjects(data)
        // Auto-select the first project if none active
        if (data.length > 0) {
          setActiveProject(data[0])
        }
      } catch {
        // Non-fatal — the store simply stays empty
      }
    }

    loadProjects()
    return () => { cancelled = true }
  // Only run once on mount; setProjects / setActiveProject are stable Zustand actions
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div
      className="app-shell"
      data-sidebar-collapsed={collapsed ? 'true' : 'false'}
    >
      <Sidebar />

      <div className="main-area">
        <TopBar title={meta.title} subtitle={meta.subtitle} />

        <main className="page-content" id="main-content">
          {children}
        </main>
      </div>

      {/* Command palette — mounted at shell level so it renders above everything */}
      <CommandPalette />
    </div>
  )
}
