import { useState, useRef, useCallback } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { BookOpen, BarChart2, Upload as UploadIcon, CheckCircle, AlertCircle } from 'lucide-react'
import { api } from '@/api'
import { useProjectStore } from '@/store'
import type { Paper } from '@/types'

// ── Types ─────────────────────────────────────────────────────────────────────

interface PaperUploadResult {
  id: string
  page_count?: number
  status: string
  title?: string
}

interface DataUploadResult {
  file_type: string
  summary?: string
  columns?: string[]
  status?: string
}

// ── Helper ────────────────────────────────────────────────────────────────────

function formatBytes(bytes: number): string {
  if (bytes < 1024)        return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

// ── Drop Zone component ───────────────────────────────────────────────────────

interface DropZoneProps {
  accept: string
  icon: React.ReactNode
  title: string
  subtitle: string
  file: File | null
  dragOver: boolean
  onFileSelect: (f: File) => void
  onDragOver: (over: boolean) => void
  inputRef: React.RefObject<HTMLInputElement>
}

function DropZone({
  accept,
  icon,
  title,
  subtitle,
  file,
  dragOver,
  onFileSelect,
  onDragOver,
  inputRef,
}: DropZoneProps) {
  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault()
      onDragOver(false)
      const dropped = e.dataTransfer.files[0]
      if (dropped) onFileSelect(dropped)
    },
    [onFileSelect, onDragOver],
  )

  return (
    <div
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => { e.preventDefault(); onDragOver(true) }}
      onDragLeave={() => onDragOver(false)}
      onDrop={handleDrop}
      style={{
        border: `2px dashed ${dragOver ? 'var(--accent)' : 'var(--border-strong)'}`,
        borderRadius: 'var(--radius)',
        padding: '36px 24px',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
        gap: 10,
        cursor: 'pointer',
        background: dragOver ? 'var(--accent-dim)' : 'var(--bg-card)',
        transition: 'border-color var(--transition), background var(--transition)',
        textAlign: 'center',
        minHeight: 180,
        justifyContent: 'center',
      }}
    >
      <div style={{ color: dragOver ? 'var(--accent)' : 'var(--text-muted)' }}>{icon}</div>
      <p style={{ margin: 0, fontWeight: 600, color: 'var(--text-primary)', fontSize: '0.92rem' }}>{title}</p>
      <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-muted)' }}>{subtitle}</p>

      {file && (
        <div
          style={{
            marginTop: 8,
            background: 'var(--bg-elevated)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
            padding: '6px 12px',
            fontSize: '0.8rem',
            color: 'var(--text-secondary)',
          }}
          onClick={(e) => e.stopPropagation()}
        >
          {file.name} &bull; {formatBytes(file.size)}
        </div>
      )}

      <input
        ref={inputRef}
        type="file"
        accept={accept}
        style={{ display: 'none' }}
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onFileSelect(f)
        }}
      />
    </div>
  )
}

// ── Paper Upload Section ──────────────────────────────────────────────────────

function PaperUploadSection({ projectId }: { projectId?: string }) {
  const [file, setFile]         = useState<File | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [title, setTitle]       = useState('')
  const [result, setResult]     = useState<PaperUploadResult | null>(null)
  const [indexResult, setIndexResult] = useState<{ chunks?: number } | null>(null)
  const inputRef                = useRef<HTMLInputElement>(null)

  const uploadMutation = useMutation({
    mutationFn: () => {
      if (!file) throw new Error('No file selected')
      return api.upload.paper(file, projectId, title || undefined) as Promise<PaperUploadResult>
    },
    onSuccess: (data) => {
      setResult(data)
      setFile(null)
      setTitle('')
      if (inputRef.current) inputRef.current.value = ''
    },
  })

  const indexMutation = useMutation({
    mutationFn: (paperId: string) => api.upload.indexPaper(paperId),
    onSuccess: (data) => setIndexResult(data as { chunks?: number }),
  })

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <h5 style={{ margin: 0, fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)' }}>
        Paper Upload
      </h5>

      <DropZone
        accept=".pdf"
        icon={<BookOpen size={36} />}
        title="Drop PDF or click to select"
        subtitle="Supports PDF files up to 50MB"
        file={file}
        dragOver={dragOver}
        onFileSelect={setFile}
        onDragOver={setDragOver}
        inputRef={inputRef}
      />

      {file && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <input
            className="form-control"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Paper title (optional — auto-detected from PDF)"
            style={{ fontSize: '0.84rem' }}
          />
          <button
            className="btn btn-primary"
            onClick={() => uploadMutation.mutate()}
            disabled={uploadMutation.isPending}
            style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }}
          >
            <UploadIcon size={15} />
            {uploadMutation.isPending ? 'Uploading…' : 'Upload Paper'}
          </button>
        </div>
      )}

      {uploadMutation.isError && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            padding: '10px 14px',
            background: 'rgba(248,81,73,0.08)',
            border: '1px solid var(--danger)',
            borderRadius: 'var(--radius-sm)',
            color: 'var(--danger)',
            fontSize: '0.82rem',
          }}
        >
          <AlertCircle size={14} />
          {(uploadMutation.error as Error).message}
        </div>
      )}

      {result && (
        <div
          className="card"
          style={{ padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: 10 }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <CheckCircle size={16} style={{ color: 'var(--success)' }} />
            <span style={{ fontSize: '0.88rem', fontWeight: 600, color: 'var(--text-primary)' }}>
              Upload successful
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            <span>ID: <code style={{ color: 'var(--accent)' }}>{result.id}</code></span>
            {result.page_count != null && <span>Pages: {result.page_count}</span>}
            <span>
              Status: <span className={`badge ${result.status === 'indexed' ? 'badge-success' : 'badge-warning'}`}>{result.status}</span>
            </span>
          </div>

          {!indexResult ? (
            <button
              className="btn btn-outline-primary btn-sm"
              onClick={() => indexMutation.mutate(result.id)}
              disabled={indexMutation.isPending}
              style={{ alignSelf: 'flex-start', marginTop: 4 }}
            >
              {indexMutation.isPending ? 'Indexing…' : 'Index Paper'}
            </button>
          ) : (
            <div style={{ fontSize: '0.8rem', color: 'var(--success)', display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle size={13} />
              Indexed {indexResult.chunks != null ? `(${indexResult.chunks} chunks)` : ''}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Experimental Data Upload Section ─────────────────────────────────────────

function DataUploadSection({ projectId }: { projectId?: string }) {
  const [file, setFile]         = useState<File | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [description, setDesc]  = useState('')
  const [result, setResult]     = useState<DataUploadResult | null>(null)
  const inputRef                = useRef<HTMLInputElement>(null)

  const uploadMutation = useMutation({
    mutationFn: () => {
      if (!file) throw new Error('No file selected')
      return api.upload.experimentalData(file, projectId, description || undefined) as Promise<DataUploadResult>
    },
    onSuccess: (data) => {
      setResult(data)
      setFile(null)
      setDesc('')
      if (inputRef.current) inputRef.current.value = ''
    },
  })

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <h5 style={{ margin: 0, fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)' }}>
        Experimental Data Upload
      </h5>

      <DropZone
        accept=".csv,.json,.png,.jpg,.jpeg"
        icon={<BarChart2 size={36} />}
        title="Drop CSV, JSON, or image"
        subtitle="Upload datasets, results, or measurement images"
        file={file}
        dragOver={dragOver}
        onFileSelect={setFile}
        onDragOver={setDragOver}
        inputRef={inputRef}
      />

      {file && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <input
            className="form-control"
            value={description}
            onChange={(e) => setDesc(e.target.value)}
            placeholder="Dataset description (optional)"
            style={{ fontSize: '0.84rem' }}
          />
          <button
            className="btn btn-primary"
            onClick={() => uploadMutation.mutate()}
            disabled={uploadMutation.isPending}
            style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }}
          >
            <UploadIcon size={15} />
            {uploadMutation.isPending ? 'Uploading…' : 'Upload Data'}
          </button>
        </div>
      )}

      {uploadMutation.isError && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            padding: '10px 14px',
            background: 'rgba(248,81,73,0.08)',
            border: '1px solid var(--danger)',
            borderRadius: 'var(--radius-sm)',
            color: 'var(--danger)',
            fontSize: '0.82rem',
          }}
        >
          <AlertCircle size={14} />
          {(uploadMutation.error as Error).message}
        </div>
      )}

      {result && (
        <div
          className="card"
          style={{ padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: 10 }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <CheckCircle size={16} style={{ color: 'var(--success)' }} />
            <span style={{ fontSize: '0.88rem', fontWeight: 600, color: 'var(--text-primary)' }}>
              Upload successful
            </span>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            <span>
              File type: <span className="badge badge-accent">{result.file_type}</span>
            </span>
            {result.summary && <span>Summary: {result.summary}</span>}
            {result.columns && result.columns.length > 0 && (
              <div>
                <span>Columns:</span>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 4 }}>
                  {result.columns.map((col) => (
                    <span key={col} className="badge badge-muted">{col}</span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

// ── Recent Papers Table ───────────────────────────────────────────────────────

function RecentUploads({ projectId }: { projectId?: string }) {
  const [indexingId, setIndexingId] = useState<string | null>(null)

  const { data: papers, isLoading } = useQuery({
    queryKey: ['papers-recent', projectId],
    queryFn: () => api.papers.list(projectId, undefined, 10),
    staleTime: 60_000,
  })

  const indexMutation = useMutation({
    mutationFn: (id: string) => api.upload.indexPaper(id),
    onSettled: () => setIndexingId(null),
  })

  const list: Paper[] = papers ?? []

  return (
    <div style={{ marginTop: 32 }}>
      <h5
        style={{
          margin: '0 0 14px',
          fontSize: '0.72rem',
          fontWeight: 600,
          textTransform: 'uppercase',
          letterSpacing: '0.06em',
          color: 'var(--text-muted)',
        }}
      >
        Recent Uploads
      </h5>

      {isLoading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {[...Array(4)].map((_, i) => (
            <div
              key={i}
              style={{ height: 40, borderRadius: 'var(--radius-sm)', background: 'var(--bg-card)' }}
            />
          ))}
        </div>
      ) : list.length === 0 ? (
        <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>No uploads yet.</p>
      ) : (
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
                {['Title', 'Source', 'Year', ''].map((h) => (
                  <th
                    key={h}
                    style={{
                      padding: '8px 14px',
                      fontSize: '0.70rem',
                      fontWeight: 600,
                      textTransform: 'uppercase',
                      letterSpacing: '0.04em',
                      color: 'var(--text-muted)',
                      textAlign: 'left',
                    }}
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {list.map((paper, idx) => (
                <tr
                  key={paper.id}
                  style={{
                    background: idx % 2 === 0 ? 'transparent' : 'var(--bg-card)',
                    borderBottom: idx < list.length - 1 ? '1px solid var(--border)' : 'none',
                  }}
                >
                  <td
                    style={{
                      padding: '9px 14px',
                      fontSize: '0.82rem',
                      color: 'var(--text-primary)',
                      maxWidth: 280,
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {paper.title}
                  </td>
                  <td style={{ padding: '9px 14px', fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                    {paper.source}
                  </td>
                  <td style={{ padding: '9px 14px', fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                    {paper.year ?? '—'}
                  </td>
                  <td style={{ padding: '9px 14px' }}>
                    <button
                      className="btn btn-ghost btn-sm"
                      onClick={() => {
                        setIndexingId(paper.id)
                        indexMutation.mutate(paper.id)
                      }}
                      disabled={indexMutation.isPending && indexingId === paper.id}
                    >
                      {indexMutation.isPending && indexingId === paper.id ? 'Indexing…' : 'Index'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── Main Page ─────────────────────────────────────────────────────────────────

export default function Upload() {
  const { activeProject } = useProjectStore()

  return (
    <div style={{ maxWidth: 1100, margin: '0 auto' }}>
      {/* Upload sections side by side */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: '1fr 1fr',
          gap: 24,
          marginBottom: 8,
        }}
      >
        <div
          className="card"
          style={{ padding: '20px 22px' }}
        >
          <PaperUploadSection projectId={activeProject?.id} />
        </div>

        <div
          className="card"
          style={{ padding: '20px 22px' }}
        >
          <DataUploadSection projectId={activeProject?.id} />
        </div>
      </div>

      {/* Recent uploads */}
      <RecentUploads projectId={activeProject?.id} />
    </div>
  )
}
