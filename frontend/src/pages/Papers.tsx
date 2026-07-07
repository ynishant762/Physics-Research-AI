import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Search, LayoutGrid, List, ExternalLink, BookOpen, X } from 'lucide-react'
import { api } from '@/api'
import type { Paper } from '@/types'

// ── Skeleton card ──────────────────────────────────────────────────────────────
function SkeletonCard() {
  return (
    <div className="col-md-4">
      <div className="card p-3 h-100" style={{ opacity: 0.6 }}>
        <div
          style={{
            height: 14,
            width: '60%',
            background: 'var(--border)',
            borderRadius: 4,
            marginBottom: 10,
            animation: 'pulse 1.5s ease-in-out infinite',
          }}
        />
        <div
          style={{
            height: 12,
            width: '80%',
            background: 'var(--border)',
            borderRadius: 4,
            marginBottom: 8,
          }}
        />
        <div
          style={{
            height: 48,
            background: 'var(--border)',
            borderRadius: 4,
            marginBottom: 8,
          }}
        />
        <div style={{ display: 'flex', gap: 6 }}>
          <div style={{ height: 18, width: 40, background: 'var(--border)', borderRadius: 4 }} />
          <div style={{ height: 18, width: 50, background: 'var(--border)', borderRadius: 4 }} />
        </div>
      </div>
    </div>
  )
}

// ── Paper detail modal ─────────────────────────────────────────────────────────
interface PaperModalProps {
  paper: Paper | null
  onClose: () => void
}

function PaperModal({ paper, onClose }: PaperModalProps) {
  if (!paper) return null

  return (
    <div
      className="modal show d-block"
      style={{ background: 'rgba(0,0,0,0.65)' }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="modal-dialog modal-lg modal-dialog-scrollable">
        <div className="modal-content">
          <div className="modal-header">
            <h5 className="modal-title" style={{ fontSize: '0.95rem', fontWeight: 600 }}>
              {paper.title}
            </h5>
            <button className="btn btn-ghost btn-sm" onClick={onClose} style={{ padding: '4px 8px' }}>
              <X size={16} />
            </button>
          </div>

          <div className="modal-body">
            {/* Authors */}
            {paper.authors && paper.authors.length > 0 && (
              <div className="mb-3">
                <div className="section-title mb-1">Authors</div>
                <div style={{ fontSize: '0.875rem', color: 'var(--text-secondary)' }}>
                  {paper.authors.join(', ')}
                </div>
              </div>
            )}

            {/* Meta row */}
            <div className="mb-3" style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              {paper.year && (
                <span className="badge badge-muted">{paper.year}</span>
              )}
              {paper.source && (
                <span
                  className={`badge ${paper.source === 'arxiv' ? 'badge-accent' : 'badge-muted'}`}
                >
                  {paper.source}
                </span>
              )}
              {paper.venue && (
                <span className="badge badge-muted">{paper.venue}</span>
              )}
              {paper.citations != null && paper.citations > 0 && (
                <span className="badge badge-muted">{paper.citations.toLocaleString()} citations</span>
              )}
            </div>

            {/* Abstract */}
            {paper.abstract && (
              <div className="mb-3">
                <div className="section-title mb-1">Abstract</div>
                <p style={{ fontSize: '0.875rem', lineHeight: 1.65, color: 'var(--text-secondary)', margin: 0 }}>
                  {paper.abstract}
                </p>
              </div>
            )}

            {/* Concepts */}
            {paper.extracted_concepts && paper.extracted_concepts.length > 0 && (
              <div className="mb-3">
                <div className="section-title mb-1">Extracted Concepts</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {paper.extracted_concepts.map((c) => (
                    <span key={c} className="badge badge-accent">{c}</span>
                  ))}
                </div>
              </div>
            )}

            {/* Methods */}
            {paper.extracted_methods && paper.extracted_methods.length > 0 && (
              <div className="mb-3">
                <div className="section-title mb-1">Extracted Methods</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {paper.extracted_methods.map((m) => (
                    <span key={m} className="badge badge-muted">{m}</span>
                  ))}
                </div>
              </div>
            )}

            {/* Links */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
              {paper.doi && (
                <a
                  href={`https://doi.org/${paper.doi}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-outline-primary btn-sm"
                >
                  <ExternalLink size={12} style={{ marginRight: 4 }} />
                  DOI
                </a>
              )}
              {paper.url && (
                <a
                  href={paper.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-outline-primary btn-sm"
                >
                  <ExternalLink size={12} style={{ marginRight: 4 }} />
                  View Paper
                </a>
              )}
              {paper.source === 'arxiv' && paper.id && (
                <a
                  href={`https://arxiv.org/abs/${paper.id}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn btn-ghost btn-sm"
                >
                  <ExternalLink size={12} style={{ marginRight: 4 }} />
                  arXiv
                </a>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

// ── Main component ─────────────────────────────────────────────────────────────
export default function Papers() {
  const [view, setView] = useState<'grid' | 'list'>('grid')
  const [searchQuery, setSearchQuery] = useState('')
  const [sourceFilter, setSourceFilter] = useState<'all' | 'arxiv' | 'uploaded'>('all')
  const [selectedPaper, setSelectedPaper] = useState<Paper | null>(null)

  const { data: papers = [], isLoading, error } = useQuery<Paper[]>({
    queryKey: ['papers', 'all'],
    queryFn: () => api.papers.list(undefined, undefined, 100),
    staleTime: 60_000,
  })

  const filtered = useMemo(() => {
    let result = papers

    if (sourceFilter !== 'all') {
      result = result.filter((p) => {
        if (sourceFilter === 'arxiv') return p.source === 'arxiv'
        if (sourceFilter === 'uploaded') return p.source === 'upload' || p.source === 'uploaded'
        return true
      })
    }

    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase()
      result = result.filter(
        (p) =>
          p.title?.toLowerCase().includes(q) ||
          p.abstract?.toLowerCase().includes(q),
      )
    }

    return result
  }, [papers, searchQuery, sourceFilter])

  return (
    <div className="page-content">
      {/* Header */}
      <div className="d-flex align-items-center justify-content-between mb-4">
        <div>
          <h4 className="page-title mb-0">Paper Library</h4>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>
            {isLoading ? 'Loading…' : `${filtered.length} of ${papers.length} papers`}
          </div>
        </div>

        {/* View toggle */}
        <div style={{ display: 'flex', gap: 4 }}>
          <button
            className={`btn btn-sm ${view === 'grid' ? 'btn-primary' : 'btn-ghost'}`}
            onClick={() => setView('grid')}
            title="Grid view"
          >
            <LayoutGrid size={15} />
          </button>
          <button
            className={`btn btn-sm ${view === 'list' ? 'btn-primary' : 'btn-ghost'}`}
            onClick={() => setView('list')}
            title="List view"
          >
            <List size={15} />
          </button>
        </div>
      </div>

      {/* Search + filter bar */}
      <div className="card p-3 mb-4" style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
        <div style={{ position: 'relative', flex: 1 }}>
          <Search
            size={15}
            style={{
              position: 'absolute',
              left: 10,
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--text-muted)',
              pointerEvents: 'none',
            }}
          />
          <input
            className="form-control"
            placeholder="Search by title or abstract…"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            style={{ paddingLeft: 34 }}
          />
        </div>

        <select
          className="form-select"
          style={{ width: 150, flexShrink: 0 }}
          value={sourceFilter}
          onChange={(e) => setSourceFilter(e.target.value as 'all' | 'arxiv' | 'uploaded')}
        >
          <option value="all">All Sources</option>
          <option value="arxiv">arXiv</option>
          <option value="uploaded">Uploaded</option>
        </select>
      </div>

      {/* Error state */}
      {error && (
        <div className="alert alert-danger" role="alert">
          Failed to load papers: {(error as Error).message}
        </div>
      )}

      {/* Loading skeletons */}
      {isLoading && (
        <div className="row g-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <SkeletonCard key={i} />
          ))}
        </div>
      )}

      {/* Empty state */}
      {!isLoading && filtered.length === 0 && (
        <div className="empty-state">
          <BookOpen size={40} className="empty-icon" />
          <h5>No papers found</h5>
          <p>
            {papers.length === 0
              ? 'Run a literature search or upload a PDF to get started.'
              : 'No papers match your current filters.'}
          </p>
        </div>
      )}

      {/* Grid view */}
      {!isLoading && filtered.length > 0 && view === 'grid' && (
        <div className="row g-3">
          {filtered.map((paper) => (
            <div key={paper.id} className="col-md-4">
              <div
                className="card card-hover h-100 p-3"
                style={{ cursor: 'pointer' }}
                onClick={() => setSelectedPaper(paper)}
              >
                {/* Source + year badges */}
                <div className="d-flex align-items-center gap-2 mb-2">
                  <span
                    className={`badge ${paper.source === 'arxiv' ? 'badge-accent' : 'badge-muted'}`}
                    style={{ fontSize: '0.68rem' }}
                  >
                    {paper.source}
                  </span>
                  {paper.year && (
                    <span className="badge badge-muted" style={{ fontSize: '0.68rem' }}>
                      {paper.year}
                    </span>
                  )}
                </div>

                {/* Title */}
                <h6
                  style={{
                    fontSize: '0.84rem',
                    fontWeight: 600,
                    marginBottom: 4,
                    lineHeight: 1.4,
                    color: 'var(--text-primary)',
                  }}
                >
                  {paper.title}
                </h6>

                {/* Authors */}
                {paper.authors && paper.authors.length > 0 && (
                  <div
                    className="text-muted"
                    style={{
                      fontSize: '0.75rem',
                      marginBottom: 6,
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {paper.authors.slice(0, 3).join(', ')}
                    {paper.authors.length > 3 ? ' et al.' : ''}
                  </div>
                )}

                {/* Abstract (3-line clamp) */}
                {paper.abstract && (
                  <p
                    style={{
                      fontSize: '0.78rem',
                      color: 'var(--text-secondary)',
                      lineHeight: 1.55,
                      display: '-webkit-box',
                      WebkitLineClamp: 3,
                      WebkitBoxOrient: 'vertical',
                      overflow: 'hidden',
                      margin: '0 0 10px',
                      flex: 1,
                    }}
                  >
                    {paper.abstract}
                  </p>
                )}

                {/* Footer: DOI link */}
                {paper.doi && (
                  <a
                    href={`https://doi.org/${paper.doi}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    style={{
                      fontSize: '0.72rem',
                      color: 'var(--accent)',
                      textDecoration: 'none',
                      display: 'flex',
                      alignItems: 'center',
                      gap: 4,
                      marginTop: 'auto',
                    }}
                  >
                    <ExternalLink size={11} />
                    DOI
                  </a>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* List view */}
      {!isLoading && filtered.length > 0 && view === 'list' && (
        <div className="card p-0" style={{ overflowX: 'auto' }}>
          <table className="table table-hover mb-0" style={{ fontSize: '0.84rem' }}>
            <thead>
              <tr>
                <th style={{ fontWeight: 600, color: 'var(--text-muted)', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', borderBottom: '1px solid var(--border)', padding: '10px 16px', background: 'var(--bg-elevated)' }}>
                  Title
                </th>
                <th style={{ fontWeight: 600, color: 'var(--text-muted)', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', borderBottom: '1px solid var(--border)', padding: '10px 16px', background: 'var(--bg-elevated)', whiteSpace: 'nowrap' }}>
                  Authors
                </th>
                <th style={{ fontWeight: 600, color: 'var(--text-muted)', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', borderBottom: '1px solid var(--border)', padding: '10px 16px', background: 'var(--bg-elevated)' }}>
                  Year
                </th>
                <th style={{ fontWeight: 600, color: 'var(--text-muted)', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', borderBottom: '1px solid var(--border)', padding: '10px 16px', background: 'var(--bg-elevated)' }}>
                  Source
                </th>
                <th style={{ fontWeight: 600, color: 'var(--text-muted)', fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.05em', borderBottom: '1px solid var(--border)', padding: '10px 16px', background: 'var(--bg-elevated)' }}>
                  Actions
                </th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((paper) => (
                <tr
                  key={paper.id}
                  style={{ cursor: 'pointer', borderBottom: '1px solid var(--border)' }}
                  onClick={() => setSelectedPaper(paper)}
                >
                  <td style={{ padding: '10px 16px', maxWidth: 380 }}>
                    <div
                      style={{
                        fontWeight: 500,
                        color: 'var(--text-primary)',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                        maxWidth: 360,
                      }}
                    >
                      {paper.title}
                    </div>
                  </td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-secondary)', whiteSpace: 'nowrap', maxWidth: 200 }}>
                    <div style={{ overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: 180 }}>
                      {paper.authors?.slice(0, 2).join(', ')}
                      {(paper.authors?.length ?? 0) > 2 ? ' et al.' : ''}
                    </div>
                  </td>
                  <td style={{ padding: '10px 16px', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                    {paper.year ?? '—'}
                  </td>
                  <td style={{ padding: '10px 16px', whiteSpace: 'nowrap' }}>
                    <span
                      className={`badge ${paper.source === 'arxiv' ? 'badge-accent' : 'badge-muted'}`}
                    >
                      {paper.source}
                    </span>
                  </td>
                  <td style={{ padding: '10px 16px', whiteSpace: 'nowrap' }}>
                    <div style={{ display: 'flex', gap: 6 }} onClick={(e) => e.stopPropagation()}>
                      <button
                        className="btn btn-ghost btn-sm"
                        onClick={() => setSelectedPaper(paper)}
                      >
                        Details
                      </button>
                      {paper.url && (
                        <a
                          href={paper.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="btn btn-ghost btn-sm"
                        >
                          <ExternalLink size={12} />
                        </a>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Detail modal */}
      <PaperModal paper={selectedPaper} onClose={() => setSelectedPaper(null)} />
    </div>
  )
}
