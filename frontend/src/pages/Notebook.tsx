import { useState, useRef, useEffect, useCallback } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Plus, Search, Trash2, Save, BookOpen } from 'lucide-react'
import { api } from '@/api'
import { useProjectStore } from '@/store'
import type { NotebookEntry } from '@/types'

// ── Constants ─────────────────────────────────────────────────────────────────

const ENTRY_TYPES = ['all', 'note', 'equation', 'hypothesis', 'observation', 'to-do'] as const
type EntryTypeFilter = (typeof ENTRY_TYPES)[number]

const TYPE_BADGE_CLASS: Record<string, string> = {
  note:        'badge badge-muted',
  equation:    'badge badge-accent',
  hypothesis:  'badge badge-success',
  observation: 'badge badge-warning',
  'to-do':     'badge badge-danger',
}

const CREATE_TYPES = ['note', 'equation', 'hypothesis', 'observation', 'to-do']

// ── Helpers ───────────────────────────────────────────────────────────────────

function relativeTime(iso: string): string {
  const diff = Date.now() - new Date(iso).getTime()
  const mins  = Math.floor(diff / 60_000)
  const hours = Math.floor(diff / 3_600_000)
  const days  = Math.floor(diff / 86_400_000)
  if (mins  < 1)   return 'just now'
  if (mins  < 60)  return `${mins}m ago`
  if (hours < 24)  return `${hours}h ago`
  if (days  < 30)  return `${days}d ago`
  return new Date(iso).toLocaleDateString()
}

function entryPreview(entry: NotebookEntry): string {
  const raw = entry.title?.trim() || entry.content.trim()
  return raw.length > 40 ? raw.slice(0, 40) + '…' : raw
}

function parseTags(raw: string): string[] {
  return raw
    .split(',')
    .map((t) => t.trim())
    .filter(Boolean)
}

// ── Sub-components ────────────────────────────────────────────────────────────

function EntryCard({
  entry,
  isActive,
  onClick,
}: {
  entry: NotebookEntry
  isActive: boolean
  onClick: () => void
}) {
  return (
    <div
      className={`card card-hover${isActive ? ' card-active' : ''}`}
      style={{
        padding: '12px 14px',
        cursor: 'pointer',
        marginBottom: 6,
        transition: 'border-color var(--transition), background var(--transition)',
      }}
      onClick={onClick}
      role="button"
      aria-pressed={isActive}
    >
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8, marginBottom: 6 }}>
        <p
          style={{
            flex: 1,
            margin: 0,
            fontSize: '0.875rem',
            fontWeight: 500,
            color: 'var(--text-primary)',
            lineHeight: 1.4,
          }}
        >
          {entryPreview(entry)}
        </p>
        <span className={TYPE_BADGE_CLASS[entry.entry_type] ?? 'badge badge-muted'} style={{ flexShrink: 0 }}>
          {entry.entry_type}
        </span>
      </div>

      {entry.tags.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 6 }}>
          {entry.tags.slice(0, 4).map((tag) => (
            <span
              key={tag}
              style={{
                fontSize: '0.68rem',
                background: 'var(--bg-base)',
                color: 'var(--text-muted)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '1px 6px',
              }}
            >
              #{tag}
            </span>
          ))}
        </div>
      )}

      <p style={{ margin: 0, fontSize: '0.72rem', color: 'var(--text-muted)' }}>
        {relativeTime(entry.created_at)}
      </p>
    </div>
  )
}

// ── Auto-resize textarea hook ─────────────────────────────────────────────────

function useAutoResize(value: string) {
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [value])

  return ref
}

// ── Editor Panel ──────────────────────────────────────────────────────────────

interface EditorProps {
  entry: NotebookEntry | null
  isNew: boolean
  editTitle: string
  editContent: string
  editTags: string
  editType: string
  onTitleChange: (v: string) => void
  onContentChange: (v: string) => void
  onTagsChange: (v: string) => void
  onTypeChange: (v: string) => void
  onSave: () => void
  onDelete: () => void
  isSaving: boolean
  isDeleting: boolean
}

function EditorPanel({
  entry,
  isNew,
  editTitle,
  editContent,
  editTags,
  editType,
  onTitleChange,
  onContentChange,
  onTagsChange,
  onTypeChange,
  onSave,
  onDelete,
  isSaving,
  isDeleting,
}: EditorProps) {
  const textareaRef = useAutoResize(editContent)

  if (!entry && !isNew) {
    return (
      <div className="empty-state" style={{ height: '100%' }}>
        <div className="empty-icon">
          <BookOpen size={40} />
        </div>
        <h5>No entry selected</h5>
        <p>Select an entry from the list or create a new one to start writing.</p>
      </div>
    )
  }

  const tagChips = parseTags(editTags)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', gap: 0 }}>
      {/* Header row */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          paddingBottom: 14,
          borderBottom: '1px solid var(--border)',
          marginBottom: 16,
          flexShrink: 0,
        }}
      >
        {isNew ? (
          <select
            className="form-select"
            value={editType}
            onChange={(e) => onTypeChange(e.target.value)}
            style={{ width: 160, flexShrink: 0 }}
          >
            {CREATE_TYPES.map((t) => (
              <option key={t} value={t}>
                {t.charAt(0).toUpperCase() + t.slice(1)}
              </option>
            ))}
          </select>
        ) : (
          <span className={TYPE_BADGE_CLASS[editType] ?? 'badge badge-muted'}>{editType}</span>
        )}

        <input
          className="form-control"
          value={editTitle}
          onChange={(e) => onTitleChange(e.target.value)}
          placeholder="Entry title (optional)"
          style={{
            flex: 1,
            border: 'none',
            borderBottom: '1px solid var(--border)',
            borderRadius: 0,
            background: 'transparent',
            fontSize: '1.15rem',
            fontWeight: 600,
            color: 'var(--text-primary)',
            padding: '4px 0',
            boxShadow: 'none',
          }}
        />
      </div>

      {/* Tags input */}
      <div style={{ marginBottom: 12, flexShrink: 0 }}>
        <input
          className="form-control"
          value={editTags}
          onChange={(e) => onTagsChange(e.target.value)}
          placeholder="Tags (comma-separated)"
          style={{ fontSize: '0.82rem', marginBottom: tagChips.length ? 8 : 0 }}
        />
        {tagChips.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
            {tagChips.map((tag) => (
              <span
                key={tag}
                style={{
                  fontSize: '0.72rem',
                  background: 'var(--accent-dim)',
                  color: 'var(--accent)',
                  border: '1px solid var(--accent)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '2px 8px',
                }}
              >
                #{tag}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Content textarea */}
      <textarea
        ref={textareaRef}
        className="form-control"
        value={editContent}
        onChange={(e) => onContentChange(e.target.value)}
        placeholder="Write your notes, equations, or observations here…"
        style={{
          flex: 1,
          minHeight: 220,
          resize: 'none',
          fontFamily: editType === 'equation' ? "'JetBrains Mono', monospace" : 'inherit',
          fontSize: '0.9rem',
          lineHeight: 1.7,
          overflow: 'hidden',
        }}
      />

      {/* Footer: actions + timestamp */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginTop: 14,
          flexShrink: 0,
        }}
      >
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            className="btn btn-primary btn-sm"
            onClick={onSave}
            disabled={isSaving || !editContent.trim()}
            style={{ display: 'flex', alignItems: 'center', gap: 6 }}
          >
            <Save size={14} />
            {isSaving ? 'Saving…' : 'Save'}
          </button>

          {!isNew && entry && (
            <button
              className="btn btn-ghost btn-sm"
              onClick={onDelete}
              disabled={isDeleting}
              style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--danger)' }}
            >
              <Trash2 size={14} />
              {isDeleting ? 'Deleting…' : 'Delete'}
            </button>
          )}
        </div>

        {entry && (
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Created {relativeTime(entry.created_at)}
          </span>
        )}
      </div>
    </div>
  )
}

// ── Main Page ─────────────────────────────────────────────────────────────────

export default function Notebook() {
  const queryClient                = useQueryClient()
  const { activeProject }          = useProjectStore()

  // List filters
  const [search, setSearch]        = useState('')
  const [typeFilter, setTypeFilter] = useState<EntryTypeFilter>('all')

  // Selection & edit state
  const [selectedId, setSelectedId]   = useState<string | null>(null)
  const [isNew, setIsNew]             = useState(false)
  const [editTitle, setEditTitle]     = useState('')
  const [editContent, setEditContent] = useState('')
  const [editTags, setEditTags]       = useState('')
  const [editType, setEditType]       = useState('note')

  // ── Data ──────────────────────────────────────────────────────────────────

  const { data, isLoading, isError } = useQuery({
    queryKey: ['notebook-entries', activeProject?.id, search, typeFilter],
    queryFn: () =>
      api.notebook.list(
        activeProject?.id,
        search || undefined,
        typeFilter === 'all' ? undefined : typeFilter,
        100,
      ),
    staleTime: 30_000,
  })

  const entries: NotebookEntry[] = data?.entries ?? []

  const selectedEntry = entries.find((e) => e.entry_id === selectedId) ?? null

  // ── Mutations ─────────────────────────────────────────────────────────────

  const invalidate = () => queryClient.invalidateQueries({ queryKey: ['notebook-entries'] })

  const createMutation = useMutation({
    mutationFn: (payload: { content: string; entry_type: string; title?: string; tags?: string[] }) =>
      api.notebook.create({
        content: payload.content,
        entry_type: payload.entry_type,
        title: payload.title || undefined,
        tags: payload.tags ?? [],
        project_id: activeProject?.id,
      } as Parameters<typeof api.notebook.create>[0]),
    onSuccess: (created) => {
      invalidate()
      setIsNew(false)
      setSelectedId(created.entry_id)
    },
  })

  const updateMutation = useMutation({
    mutationFn: ({ id, updates }: { id: string; updates: { content?: string; tags?: string[] } }) =>
      api.notebook.update(id, updates),
    onSuccess: () => invalidate(),
  })

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.notebook.delete(id),
    onSuccess: () => {
      invalidate()
      setSelectedId(null)
      setIsNew(false)
    },
  })

  // ── Handlers ──────────────────────────────────────────────────────────────

  const handleSelectEntry = useCallback((entry: NotebookEntry) => {
    setIsNew(false)
    setSelectedId(entry.entry_id)
    setEditTitle(entry.title ?? '')
    setEditContent(entry.content)
    setEditTags(entry.tags.join(', '))
    setEditType(entry.entry_type)
  }, [])

  const handleNewEntry = useCallback(() => {
    setSelectedId(null)
    setIsNew(true)
    setEditTitle('')
    setEditContent('')
    setEditTags('')
    setEditType('note')
  }, [])

  const handleSave = useCallback(() => {
    if (!editContent.trim()) return
    const tags = parseTags(editTags)

    if (isNew) {
      createMutation.mutate({
        content: editContent,
        entry_type: editType,
        title: editTitle || undefined,
        tags,
      })
    } else if (selectedId) {
      updateMutation.mutate({ id: selectedId, updates: { content: editContent, tags } })
    }
  }, [isNew, selectedId, editContent, editTitle, editTags, editType, createMutation, updateMutation])

  const handleDelete = useCallback(() => {
    if (!selectedId) return
    if (!window.confirm('Delete this entry? This cannot be undone.')) return
    deleteMutation.mutate(selectedId)
  }, [selectedId, deleteMutation])

  // ── Render ────────────────────────────────────────────────────────────────

  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: '1fr 2fr',
        gap: 0,
        height: 'calc(100vh - var(--topbar-h))',
        overflow: 'hidden',
      }}
    >
      {/* ── LEFT: Entry list ─────────────────────────────────────────────── */}
      <div
        style={{
          borderRight: '1px solid var(--border)',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
        }}
      >
        {/* Search + filter */}
        <div style={{ padding: '14px 14px 10px', flexShrink: 0, borderBottom: '1px solid var(--border)' }}>
          <div style={{ position: 'relative', marginBottom: 8 }}>
            <Search
              size={14}
              style={{
                position: 'absolute',
                left: 10,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-muted)',
              }}
            />
            <input
              className="form-control"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search entries…"
              style={{ paddingLeft: 30, fontSize: '0.82rem' }}
            />
          </div>

          <select
            className="form-select"
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value as EntryTypeFilter)}
            style={{ fontSize: '0.82rem' }}
          >
            {ENTRY_TYPES.map((t) => (
              <option key={t} value={t}>
                {t === 'all' ? 'All types' : t.charAt(0).toUpperCase() + t.slice(1)}
              </option>
            ))}
          </select>
        </div>

        {/* New entry button */}
        <div style={{ padding: '10px 14px', flexShrink: 0 }}>
          <button
            className="btn btn-primary btn-sm"
            onClick={handleNewEntry}
            style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}
          >
            <Plus size={14} />
            New Entry
          </button>
        </div>

        {/* Entry list */}
        <div style={{ flex: 1, overflowY: 'auto', padding: '0 14px 14px' }}>
          {isLoading && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {[...Array(5)].map((_, i) => (
                <div
                  key={i}
                  style={{
                    height: 76,
                    borderRadius: 'var(--radius)',
                    background: 'var(--bg-card)',
                    animation: 'pulse 1.5s infinite',
                  }}
                />
              ))}
            </div>
          )}

          {isError && (
            <p style={{ color: 'var(--danger)', fontSize: '0.82rem', padding: '8px 0' }}>
              Failed to load entries.
            </p>
          )}

          {!isLoading && !isError && entries.length === 0 && (
            <div className="empty-state" style={{ padding: '40px 16px' }}>
              <div className="empty-icon">
                <BookOpen size={28} />
              </div>
              <h5>No entries</h5>
              <p>Create a new entry to get started.</p>
            </div>
          )}

          {entries.map((entry) => (
            <EntryCard
              key={entry.entry_id}
              entry={entry}
              isActive={entry.entry_id === selectedId}
              onClick={() => handleSelectEntry(entry)}
            />
          ))}
        </div>
      </div>

      {/* ── RIGHT: Editor ────────────────────────────────────────────────── */}
      <div style={{ padding: 24, overflowY: 'auto' }}>
        <EditorPanel
          entry={selectedEntry}
          isNew={isNew}
          editTitle={editTitle}
          editContent={editContent}
          editTags={editTags}
          editType={editType}
          onTitleChange={setEditTitle}
          onContentChange={setEditContent}
          onTagsChange={setEditTags}
          onTypeChange={setEditType}
          onSave={handleSave}
          onDelete={handleDelete}
          isSaving={createMutation.isPending || updateMutation.isPending}
          isDeleting={deleteMutation.isPending}
        />
      </div>
    </div>
  )
}
