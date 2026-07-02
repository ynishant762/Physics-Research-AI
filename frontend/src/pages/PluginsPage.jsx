import React, { useState, useEffect } from 'react'
import { Puzzle, RefreshCw, AlertTriangle, Play, CheckCircle } from 'lucide-react'
import { getPlugins, getPluginStats, initializePlugin } from '../utils/api'
import toast from 'react-hot-toast'

const TYPE_BADGE = {
  data_source:    'badge-accent',
  analysis:       'badge-purple',
  visualization:  'badge-cyan',
  export:         'badge-green',
  integration:    'badge-orange',
}

const HEALTH_BADGE = {
  healthy:    'badge-green',
  degraded:   'badge-yellow',
  unhealthy:  'badge-red',
  unknown:    'badge-gray',
}

function PluginCard({ plugin, onInit, initializing }) {
  return (
    <div className="card-glass">
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 12 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6, flexWrap: 'wrap' }}>
            <span className={`badge ${TYPE_BADGE[plugin.type] || 'badge-gray'}`}>{plugin.type || 'plugin'}</span>
            <span className={`badge ${HEALTH_BADGE[plugin.health_status] || 'badge-gray'}`}>
              {plugin.health_status || 'unknown'}
            </span>
          </div>
          <h3 style={{ fontSize: 14, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 3 }}>
            {plugin.name}
          </h3>
          {plugin.version && (
            <span style={{ fontSize: 10, color: 'var(--text-muted)', fontFamily: 'var(--mono)' }}>v{plugin.version}</span>
          )}
        </div>
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => onInit(plugin.id || plugin.name)}
          disabled={initializing === (plugin.id || plugin.name)}
          style={{ flexShrink: 0 }}
        >
          {initializing === (plugin.id || plugin.name)
            ? <><RefreshCw size={11} style={{ animation: 'spin 0.8s linear infinite' }} /> Init...</>
            : <><Play size={11} /> Initialize</>
          }
        </button>
      </div>

      {plugin.description && (
        <p style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.6, marginBottom: 12 }}>
          {plugin.description}
        </p>
      )}

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: 11, color: 'var(--text-muted)' }}>
        {plugin.author && <span>by {plugin.author}</span>}
        {plugin.capabilities?.length > 0 && (
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
            {plugin.capabilities.slice(0, 3).map((c, i) => <span key={i} className="tag">{c}</span>)}
          </div>
        )}
      </div>

      {plugin.health_details && (
        <div style={{ marginTop: 10, padding: '6px 10px', background: 'var(--bg-surface)', borderRadius: 6, fontSize: 11, color: 'var(--text-muted)' }}>
          {plugin.health_details}
        </div>
      )}
    </div>
  )
}

export default function PluginsPage() {
  const [plugins, setPlugins] = useState([])
  const [stats, setStats] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [initializing, setInitializing] = useState(null)

  const load = async () => {
    setLoading(true); setError(null)
    try {
      const [pluginData, statsData] = await Promise.allSettled([getPlugins(), getPluginStats()])
      if (pluginData.status === 'fulfilled') {
        const raw = pluginData.value
        setPlugins(Array.isArray(raw) ? raw : raw.plugins || [])
      }
      if (statsData.status === 'fulfilled') setStats(statsData.value)
    } catch (e) {
      setError(e.message || 'Failed to load plugins')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [])

  const handleInit = async (id) => {
    setInitializing(id)
    try {
      await initializePlugin(id)
      toast.success(`Plugin ${id} initialized!`)
      load()
    } catch (e) {
      toast.error(`Init failed: ${e.message}`)
    } finally {
      setInitializing(null)
    }
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Plugin <span>Registry</span></h1>
        <p className="page-subtitle">Manage and initialize physics research plugins</p>
      </div>

      {/* Stats */}
      {stats && (
        <div className="stats-bar">
          <div className="stat-item">
            <div className="stat-value">{stats.total || plugins.length}</div>
            <div className="stat-label">Total Plugins</div>
          </div>
          {stats.by_type && Object.entries(stats.by_type).map(([k, v]) => (
            <div key={k} className="stat-item">
              <div className="stat-value" style={{ fontSize: 18 }}>{v}</div>
              <div className="stat-label">{k.replace(/_/g, ' ')}</div>
            </div>
          ))}
          {stats.healthy !== undefined && (
            <div className="stat-item">
              <div className="stat-value text-green">{stats.healthy}</div>
              <div className="stat-label">Healthy</div>
            </div>
          )}
        </div>
      )}

      {error && (
        <div className="error-card mb-4">
          <AlertTriangle size={18} />
          <p>{error}</p>
          <button className="btn btn-secondary btn-sm" onClick={load}>Retry</button>
        </div>
      )}

      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 16 }}>
        <div className="section-label" style={{ marginBottom: 0 }}>
          {plugins.length} plugins registered
        </div>
        <button className="btn btn-secondary btn-sm" onClick={load} disabled={loading}>
          <RefreshCw size={11} style={loading ? { animation: 'spin 0.8s linear infinite' } : {}} /> Refresh
        </button>
      </div>

      {loading ? (
        <div className="grid-3">
          {[1,2,3,4,5,6].map(i => (
            <div key={i} className="skeleton-card" style={{ padding: 20 }}>
              <div className="skeleton-line short" style={{ marginBottom: 10 }} />
              <div className="skeleton-line wide" style={{ marginBottom: 8 }} />
              <div className="skeleton-line mid" />
            </div>
          ))}
        </div>
      ) : plugins.length === 0 ? (
        <div className="card">
          <div className="empty-state">
            <Puzzle size={36} className="empty-state-icon" />
            <div className="empty-state-title">No plugins registered</div>
            <div className="empty-state-desc">Plugins extend the capabilities of PhysicsResearch AI. Check your backend configuration to enable plugins.</div>
          </div>
        </div>
      ) : (
        <div className="grid-3">
          {plugins.map((p, i) => (
            <PluginCard
              key={p.id || p.name || i}
              plugin={p}
              onInit={handleInit}
              initializing={initializing}
            />
          ))}
        </div>
      )}
    </div>
  )
}
