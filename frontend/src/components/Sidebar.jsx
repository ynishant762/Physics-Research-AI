import React, { useState } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import {
  Atom, BookOpen, Upload, Lightbulb, LayoutDashboard,
  ChevronLeft, ChevronRight, Plus, FolderOpen, Wifi, WifiOff,
  GraduationCap, Calculator, FlaskConical, ShieldCheck,
  BookMarked, Package, Network, Puzzle, HelpCircle, X, Check
} from 'lucide-react'
import { useStore } from '../utils/store'
import { createProject } from '../utils/api'
import toast from 'react-hot-toast'

const navItems = [
  { to: '/', icon: Atom, label: 'Research Chat' },
  { to: '/papers', icon: BookOpen, label: 'Papers Library' },
  { to: '/teaching', icon: GraduationCap, label: 'Teaching Agent' },
  { to: '/math', icon: Calculator, label: 'Math Solver' },
  { to: '/simulation', icon: FlaskConical, label: 'Simulation' },
  { to: '/verification', icon: ShieldCheck, label: 'Verification' },
  { to: '/hypotheses', icon: Lightbulb, label: 'Hypotheses' },
  { to: '/notebook', icon: BookMarked, label: 'Notebook' },
  { to: '/artifacts', icon: Package, label: 'Artifacts' },
  { to: '/knowledge-graph', icon: Network, label: 'Knowledge Graph' },
  { to: '/upload', icon: Upload, label: 'Upload' },
  { to: '/plugins', icon: Puzzle, label: 'Plugins' },
  { to: '/dashboard', icon: LayoutDashboard, label: 'Dashboard' },
  { to: '/guide', icon: HelpCircle, label: 'Guide' },
]

const agentColorMap = {
  director: 'var(--accent)',
  search: 'var(--green)',
  knowledge_extraction: 'var(--yellow)',
  retrieval_reasoning: 'var(--purple)',
  contradiction: 'var(--red)',
  gap_discovery: 'var(--orange)',
  hypothesis: 'var(--magenta)',
  report_writer: 'var(--cyan)',
  reflection: 'var(--text-muted)',
  plagiarism: 'var(--red)',
  statistical_analysis: 'var(--cyan)',
  reviewer: 'var(--purple)',
}

export default function Sidebar() {
  const {
    sidebarOpen, toggleSidebar,
    activeAgents, wsConnected,
    projects, setProjects,
    setCurrentProject, currentProject
  } = useStore()
  const [showNewProject, setShowNewProject] = useState(false)
  const [newProjectName, setNewProjectName] = useState('')
  const [newProjectTopic, setNewProjectTopic] = useState('')
  const [creating, setCreating] = useState(false)

  const handleCreateProject = async () => {
    if (!newProjectName.trim()) return
    setCreating(true)
    try {
      const project = await createProject({ name: newProjectName, topic: newProjectTopic })
      setProjects([project, ...projects])
      setCurrentProject(project)
      setShowNewProject(false)
      setNewProjectName('')
      setNewProjectTopic('')
      toast.success('Project created!')
    } catch {
      toast.error('Failed to create project')
    } finally {
      setCreating(false)
    }
  }

  const runningAgents = Object.entries(activeAgents).filter(([, s]) => s === 'running')

  return (
    <aside className={`sidebar${sidebarOpen ? '' : ' collapsed'}`}>
      {/* Header */}
      <div className="sidebar-header">
        {sidebarOpen && (
          <div className="sidebar-logo">
            <div className="sidebar-logo-icon">
              <Atom size={18} color="#fff" />
            </div>
            <div className="sidebar-logo-text">
              <span className="sidebar-logo-name">PhysicsAI</span>
              <span className="sidebar-logo-sub">Research Agent</span>
            </div>
          </div>
        )}
        {!sidebarOpen && (
          <div className="sidebar-logo-icon" style={{ margin: '0 auto' }}>
            <Atom size={18} color="#fff" />
          </div>
        )}
        <button className="sidebar-toggle" onClick={toggleSidebar} title={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'}>
          {sidebarOpen ? <ChevronLeft size={16} /> : <ChevronRight size={16} />}
        </button>
      </div>

      {/* Project selector */}
      {sidebarOpen && (
        <div className="sidebar-project-selector">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span className="section-label" style={{ margin: 0 }}>Project</span>
            <button
              className="btn-icon"
              style={{ width: 24, height: 24, padding: 0 }}
              onClick={() => setShowNewProject(v => !v)}
              title="New project"
            >
              {showNewProject ? <X size={12} /> : <Plus size={12} />}
            </button>
          </div>

          {showNewProject && (
            <div className="card-sm" style={{ marginBottom: 8 }}>
              <div className="form-group" style={{ marginBottom: 8 }}>
                <input
                  className="input"
                  style={{ fontSize: 12, padding: '6px 10px' }}
                  placeholder="Project name"
                  value={newProjectName}
                  onChange={e => setNewProjectName(e.target.value)}
                  onKeyDown={e => e.key === 'Enter' && handleCreateProject()}
                />
              </div>
              <div className="form-group" style={{ marginBottom: 8 }}>
                <input
                  className="input"
                  style={{ fontSize: 12, padding: '6px 10px' }}
                  placeholder="Research topic (optional)"
                  value={newProjectTopic}
                  onChange={e => setNewProjectTopic(e.target.value)}
                />
              </div>
              <button
                className="btn btn-primary"
                style={{ width: '100%', justifyContent: 'center', fontSize: 12, padding: '6px 12px' }}
                onClick={handleCreateProject}
                disabled={creating || !newProjectName.trim()}
              >
                {creating ? 'Creating...' : <><Check size={12} /> Create</>}
              </button>
            </div>
          )}

          <button className="project-select-btn">
            <FolderOpen size={12} color="var(--accent)" style={{ flexShrink: 0 }} />
            <span>{currentProject?.name || 'No project selected'}</span>
            <ChevronRight size={10} style={{ marginLeft: 'auto', flexShrink: 0 }} />
          </button>

          {projects.length > 0 && (
            <div style={{ marginTop: 6, maxHeight: 140, overflowY: 'auto' }}>
              {projects.slice(0, 8).map(p => (
                <button
                  key={p.id}
                  onClick={() => setCurrentProject(p)}
                  style={{
                    width: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 7,
                    padding: '5px 8px',
                    borderRadius: 6,
                    background: currentProject?.id === p.id ? 'rgba(79,124,255,0.12)' : 'transparent',
                    border: 'none',
                    cursor: 'pointer',
                    textAlign: 'left',
                    fontSize: 11,
                    color: currentProject?.id === p.id ? 'var(--accent)' : 'var(--text-muted)',
                    transition: 'background 0.15s',
                    overflow: 'hidden',
                    whiteSpace: 'nowrap',
                  }}
                  onMouseEnter={e => { if (currentProject?.id !== p.id) e.currentTarget.style.background = 'var(--bg-card)' }}
                  onMouseLeave={e => { if (currentProject?.id !== p.id) e.currentTarget.style.background = 'transparent' }}
                >
                  <FolderOpen size={11} style={{ flexShrink: 0 }} />
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{p.name}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Navigation */}
      <nav className="sidebar-nav">
        {sidebarOpen && <div className="nav-section-label">Navigation</div>}
        {navItems.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
            title={!sidebarOpen ? label : undefined}
          >
            <Icon size={16} className="nav-item-icon" />
            {sidebarOpen && <span className="nav-item-label">{label}</span>}
          </NavLink>
        ))}
      </nav>

      {/* Bottom section */}
      <div className="sidebar-bottom">
        <div className={`ws-status ${wsConnected ? 'connected' : 'disconnected'}`}>
          <div className={`ws-dot ${wsConnected ? 'connected' : 'disconnected'}`} />
          {sidebarOpen && (
            wsConnected
              ? <><Wifi size={11} /> Connected</>
              : <><WifiOff size={11} /> Disconnected</>
          )}
        </div>

        {sidebarOpen && runningAgents.length > 0 && (
          <div className="active-agents-section">
            <div className="active-agents-title">Active Agents</div>
            {runningAgents.map(([agent]) => (
              <div key={agent} className="agent-item">
                <div
                  className="agent-pulse-dot"
                  style={{ background: agentColorMap[agent] || 'var(--accent)' }}
                />
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                  {agent.replace(/_/g, ' ')}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  )
}
