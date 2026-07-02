import React, { useState, useEffect } from 'react'
import { BookMarked, Plus, Search, X, FolderOpen, Tag, AlertTriangle } from 'lucide-react'
import { getEntries, addEntry } from '../utils/api'
import { useStore } from '../utils/store'
import toast from 'react-hot-toast'

const ENTRY_TYPES = ['question', 'discovery', 'hypothesis', 'equation', 'note']

const TYPE_BADGE = {
  question:   'badge-accent',
  discovery:  'badge-green',
  hypothesis: 'badge-purple',
  equation:   'badge-cyan',
  note:       'badge-gray',
}

function EntryModal({ onClose, onSave, projectId }) {
  const [form, setForm] = useState({ title: '', content: '', type: 'note', tags: '' })
  const [saving, setSaving] = useState(false)

  const handleSave = async () => {
    if (!form.title.trim() || !form.content.trim()) { toast.error('Title and content required'); return }
    setSaving(true)
    try {
      const tags = form.tags.split(',').map(t => t.trim()).filter(Boolean)
      await onSave({ ...form, tags, project_id: projectId })
      onClose()
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="modal-overlay" onClick={e => e.target === e.currentTarget && onClose()}>
      <div className="modal">
        <div className="modal-header">
          <span className="modal-title">New Entry</span>
          <button className="btn-icon" onClick={onClose}><X size={15} /></button>
        </div>

        <div className="form-group">
          <label className="form-label">Type</label>
          <div className="pill-tabs">
            {ENTRY_TYPES.map(t => (
              <button
                key={t}
                className={`pill-tab${form.type === t ? ' active' : ''}`}
                onClick={() => setForm(f => ({ ...f, type: t }))}
              >
                {t}
              </button>
            ))}
          </div>
        </div>

        <div className="form-group">
          <label className="form-label">Title</label>
          <input
            className="input"
            placeholder="Entry title..."
            value={form.title}
            onChange={e => setForm(f => ({ ...f, title: e.target.value }))}
          />
        </div>

        <div className="form-group">
          <label className="form-label">Content</label>
          <textarea
            className="textarea"
            style={{ minHeight: 140 }}
            placeholder="Write your notes, observations, equations, or discoveries..."
            value={form.content}
            onChange={e => setForm(f => ({ ...f, content: e.target.value }))}
          />
        </div>

        <div className="form-group">
          <label className="form-label">Tags (comma separated)</label>
          <input
            className="input"
            placeholder="quantum, entanglement, experiment..."
            value={form.tags}
            onChange={e => setForm(f => ({ ...f, tags: e.target.value }))}
          />
        </div>

        <div style={{ display: 'flex', gap: 10, justifyContent: 'flex-end', marginTop: 4 }}>
          <button className="btn btn-secondary" onClick={onClose}>Cancel</button>
          <button className="btn btn-primary" onClick={handleSave} disabled={saving}>
            {saving ? 'Saving...' : 'Save Entry'}
          </button>
        </div>
      </div>
    </div>
  )
}

export default function NotebookPage() {
  const { currentProject } = useStore()
  const [entries, setEntries] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [selected, setSelected] = useState(null)
  const [filter, setFilter] = useState('all')
  const [search, setSearch] = useState('')
  const [showModal, setShowModal] = useState(false)

  const load = async () => {
    if (!currentProject) return
    setLoading(true); setError(null)
    try {
      const data = await getEntries(currentProject.id)
      setEntries(Array.isArray(data) ? data : data.entries || [])
    } catch (e) {
      setError(e.message || 'Failed to load entries')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [currentProject])

  const handleSave = async (data) => {
    try {
      const entry = await addEntry(data)
      setEntries(prev => [entry, ...prev])
      setSelected(entry)
      toast.success('Entry saved!')
    } catch {
      toast.error('Failed to save entry')
      throw new Error('save failed')
    }
  }

  const filtered = entries.filter(e => {
    const matchType = filter === 'all' || e.type === filter
    const q = search.toLowerCase()
    const matchSearch = !q || e.title?.toLowerCase().includes(q) || e.content?.toLowerCase().includes(q)
    return matchType && matchSearch
  })

  if (!currentProject) {
    return (
      <div className="page">
        <div className="page-header">
          <h1 className="page-title">Research <span>Notebook</span></h1>
        </div>
        <div className="card">
          <div className="no-project-state">
            <FolderOpen size={36} className="no-project-state-icon" />
            <div className="no-project-state-title">No project selected</div>
            <div className="no-project-state-desc">Select or create a project from the sidebar to view and add notebook entries.</div>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="page">
      <div className="page-header" style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between' }}>
        <div>
          <h1 className="page-title">Research <span>Notebook</span></h1>
          <p className="page-subtitle">{entries.length} entries in {currentProject.name}</p>
        </div>
        <button className="btn btn-primary" onClick={() => setShowModal(true)}>
          <Plus size={14} /> New Entry
        </button>
      </div>

      <div className="split-panel">
        {/* Left panel */}
        <div className="panel-list">
          <div className="panel-list-header">
            <div style={{ position: 'relative', marginBottom: 10 }}>
              <Search size={13} style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
              <input
                className="input"
                style={{ paddingLeft: 30, fontSize: 12 }}
                placeholder="Search entries..."
                value={search}
                onChange={e => setSearch(e.target.value)}
              />
            </div>
            <div className="pill-tabs">
              <button className={`pill-tab${filter === 'all' ? ' active' : ''}`} style={{ fontSize: 11, padding: '3px 10px' }} onClick={() => setFilter('all')}>All</button>
              {ENTRY_TYPES.map(t => (
                <button key={t} className={`pill-tab${filter === t ? ' active' : ''}`} style={{ fontSize: 11, padding: '3px 10px' }} onClick={() => setFilter(t)}>{t}</button>
              ))}
            </div>
          </div>

          <div className="panel-list-items">
            {loading ? (
              <div style={{ padding: 16 }}>
                {[1,2,3].map(i => (
                  <div key={i} style={{ marginBottom: 8 }}>
                    <div className="skeleton-line mid" style={{ marginBottom: 6 }} />
                    <div className="skeleton-line short" />
                  </div>
                ))}
              </div>
            ) : error ? (
              <div style={{ padding: 16, color: 'var(--red)', fontSize: 12 }}>{error}</div>
            ) : filtered.length === 0 ? (
              <div className="empty-state" style={{ padding: 30 }}>
                <BookMarked size={24} className="empty-state-icon" />
                <div className="empty-state-title" style={{ fontSize: 13 }}>No entries</div>
              </div>
            ) : (
              filtered.map(entry => (
                <div
                  key={entry.id}
                  className={`panel-list-item${selected?.id === entry.id ? ' active' : ''}`}
                  onClick={() => setSelected(entry)}
                >
                  <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8, marginBottom: 4 }}>
                    <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
                      {entry.title}
                    </span>
                    <span className={`badge ${TYPE_BADGE[entry.type] || 'badge-gray'}`} style={{ flexShrink: 0, fontSize: 10 }}>
                      {entry.type}
                    </span>
                  </div>
                  <p style={{ fontSize: 11, color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {entry.content?.slice(0, 80)}
                  </p>
                  {entry.created_at && (
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>
                      {new Date(entry.created_at).toLocaleDateString()}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>

        {/* Right panel */}
        <div className="panel-detail">
          {selected ? (
            <div className="animate-fadeIn">
              <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 16, marginBottom: 20 }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 6 }}>
                    <span className={`badge ${TYPE_BADGE[selected.type] || 'badge-gray'}`}>{selected.type}</span>
                    {selected.created_at && (
                      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        {new Date(selected.created_at).toLocaleString()}
                      </span>
                    )}
                  </div>
                  <h2 style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{selected.title}</h2>
                </div>
              </div>

              <div style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.8, marginBottom: 20, whiteSpace: 'pre-wrap' }}>
                {selected.content}
              </div>

              {selected.tags?.length > 0 && (
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 8 }}>
                    <Tag size={12} color="var(--text-muted)" />
                    <span className="section-label" style={{ marginBottom: 0 }}>Tags</span>
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {selected.tags.map((t, i) => <span key={i} className="tag">{t}</span>)}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="empty-state">
              <BookMarked size={32} className="empty-state-icon" />
              <div className="empty-state-title">Select an entry</div>
              <div className="empty-state-desc">Click any notebook entry to read its full content.</div>
            </div>
          )}
        </div>
      </div>

      {showModal && (
        <EntryModal
          onClose={() => setShowModal(false)}
          onSave={handleSave}
          projectId={currentProject.id}
        />
      )}
    </div>
  )
}
