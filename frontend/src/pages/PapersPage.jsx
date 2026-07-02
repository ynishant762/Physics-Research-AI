import React, { useEffect, useState } from 'react'
import { Search, BookOpen, ExternalLink } from 'lucide-react'
import { listPapers, searchPapers } from '../utils/api'
import { useStore } from '../utils/store'
import toast from 'react-hot-toast'

export default function PapersPage() {
  const { currentProject } = useStore()
  const [papers, setPapers] = useState([])
  const [loading, setLoading] = useState(false)
  const [query, setQuery] = useState('')
  const [source, setSource] = useState('')

  const load = async () => {
    setLoading(true)
    try {
      const data = await listPapers({ project_id: currentProject?.id, source: source || undefined })
      setPapers(data)
    } catch {
      toast.error('Failed to load papers')
    } finally {
      setLoading(false)
    }
  }

  const handleSearch = async () => {
    if (!query.trim()) { load(); return }
    setLoading(true)
    try {
      const data = await searchPapers(query, currentProject?.id, 20)
      setPapers(data.papers || [])
    } catch {
      toast.error('Search failed')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { load() }, [currentProject])

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Papers <span>Library</span></h1>
        <p className="page-subtitle">{papers.length} papers indexed</p>
      </div>

      <div className="form-row mb-6">
        <input
          className="input"
          placeholder="Search papers by title, abstract, or topic..."
          value={query}
          onChange={e => setQuery(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleSearch()}
        />
        <select
          className="select"
          style={{ maxWidth: 160 }}
          value={source}
          onChange={e => { setSource(e.target.value); }}
        >
          <option value="">All sources</option>
          <option value="arxiv">arXiv</option>
          <option value="semantic_scholar">Semantic Scholar</option>
          <option value="openalex">OpenAlex</option>
          <option value="upload">Uploaded</option>
        </select>
        <button onClick={handleSearch} className="btn btn-primary" style={{ flexShrink: 0 }}>
          <Search size={15} /> Search
        </button>
      </div>

      {loading ? (
        <div>
          {[1, 2, 3, 4].map(i => (
            <div key={i} className="skeleton-card mb-3">
              <div className="skeleton-line short" style={{ marginBottom: 10 }} />
              <div className="skeleton-line wide" />
              <div className="skeleton-line mid" />
            </div>
          ))}
        </div>
      ) : papers.length === 0 ? (
        <div className="card">
          <div className="empty-state">
            <BookOpen size={36} className="empty-state-icon" />
            <div className="empty-state-title">No papers yet</div>
            <div className="empty-state-desc">Run a literature review to discover papers, or upload PDFs directly.</div>
          </div>
        </div>
      ) : (
        <div className="space-y">
          {papers.map((p, i) => (
            <div key={p.id || i} className="paper-card">
              <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 16 }}>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div className="paper-meta">
                    <span className="tag">{p.source}</span>
                    {p.year && <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.year}</span>}
                    {p.citations > 0 && <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.citations.toLocaleString()} citations</span>}
                    {p.venue && <span style={{ fontSize: 11, color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', maxWidth: 200 }}>{p.venue}</span>}
                  </div>
                  <div className="paper-title">{p.title}</div>
                  {p.authors?.length > 0 && (
                    <div className="paper-authors">
                      {p.authors.slice(0, 4).join(', ')}{p.authors.length > 4 ? ' et al.' : ''}
                    </div>
                  )}
                  {p.abstract && <div className="paper-abstract">{p.abstract}</div>}
                </div>
                {p.url && (
                  <a href={p.url} target="_blank" rel="noopener noreferrer" className="btn-icon" style={{ flexShrink: 0, marginTop: 2 }}>
                    <ExternalLink size={14} />
                  </a>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
