import React from 'react'
import { useLocation } from 'react-router-dom'
import { FolderOpen, Activity, Wifi, WifiOff } from 'lucide-react'
import { useStore } from '../utils/store'

export default function TopBar({ pageTitles = {} }) {
  const location = useLocation()
  const { currentProject, wsConnected, activeAgents } = useStore()
  const runningCount = Object.values(activeAgents).filter(s => s === 'running').length

  const title = pageTitles[location.pathname] || 'PhysicsResearch AI'

  return (
    <div className="topbar">
      <div className="topbar-left">
        <span className="topbar-title">{title}</span>
        {currentProject && (
          <div className="topbar-project-badge">
            <FolderOpen size={11} />
            {currentProject.name}
          </div>
        )}
      </div>

      <div className="topbar-right">
        {runningCount > 0 && (
          <div className="topbar-agents-indicator">
            <div className="status-dot blue animate-pulse" />
            <span>{runningCount} agent{runningCount > 1 ? 's' : ''} running</span>
          </div>
        )}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: wsConnected ? 'var(--green)' : 'var(--text-muted)' }}>
          {wsConnected ? <Wifi size={13} /> : <WifiOff size={13} />}
          <span>{wsConnected ? 'Live' : 'Offline'}</span>
        </div>
      </div>
    </div>
  )
}
