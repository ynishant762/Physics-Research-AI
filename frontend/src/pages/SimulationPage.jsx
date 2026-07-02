import React, { useState, useEffect, useMemo } from 'react'
import { FlaskConical, Play, AlertTriangle, RefreshCw, ChevronDown, ChevronUp } from 'lucide-react'
import { getSimulationCatalog, runSimulation } from '../utils/api'
import toast from 'react-hot-toast'

const CATEGORY_LABELS = {
  classical:      'Classical Mechanics',
  quantum:        'Quantum Mechanics',
  waves:          'Waves & Optics',
  thermodynamics: 'Thermodynamics',
}

const COMPLEXITY_COLORS = {
  low:    'var(--green)',
  medium: 'var(--yellow)',
  high:   'var(--red, #f87171)',
}

const SERIES_COLORS = ['#4f7cff', '#34d399', '#fbbf24', '#a78bfa', '#fb923c', '#22d3ee', '#f43f5e']

// ── SVG Line Chart ────────────────────────────────────────────────────────────

function SVGChart({ seriesGroup, title }) {
  const PAD = { top: 16, right: 16, bottom: 44, left: 52 }
  const W = 480, H = 260
  const iW = W - PAD.left - PAD.right
  const iH = H - PAD.top - PAD.bottom

  const allX = seriesGroup.flatMap(s => s.x)
  const allY = seriesGroup.flatMap(s => s.y)
  const xMin = Math.min(...allX), xMax = Math.max(...allX)
  const yMin = Math.min(...allY), yMax = Math.max(...allY)
  const xRange = xMax - xMin || 1
  const yRange = yMax - yMin || 1

  const px = v => PAD.left + ((v - xMin) / xRange) * iW
  const py = v => PAD.top + iH - ((v - yMin) / yRange) * iH

  const fmt = v => {
    if (Math.abs(v) >= 1e4 || (Math.abs(v) < 0.01 && v !== 0)) return v.toExponential(1)
    return v.toFixed(Math.abs(v) < 1 ? 2 : 1)
  }

  const xTicks = 5, yTicks = 4

  return (
    <div style={{ background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border)', padding: '12px 16px' }}>
      {title && <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 8, textTransform: 'uppercase', letterSpacing: '0.05em' }}>{title}</div>}
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ overflow: 'visible', display: 'block' }}>
        {/* Y grid + ticks */}
        {Array.from({ length: yTicks + 1 }, (_, i) => {
          const yv = yMin + (i / yTicks) * yRange
          const svgY = py(yv)
          return (
            <g key={i}>
              <line x1={PAD.left} x2={PAD.left + iW} y1={svgY} y2={svgY}
                stroke="rgba(255,255,255,0.06)" strokeWidth={1} />
              <text x={PAD.left - 6} y={svgY + 4}
                fill="rgba(255,255,255,0.3)" fontSize={9} textAnchor="end">{fmt(yv)}</text>
            </g>
          )
        })}
        {/* X ticks */}
        {Array.from({ length: xTicks + 1 }, (_, i) => {
          const xv = xMin + (i / xTicks) * xRange
          const svgX = px(xv)
          return (
            <text key={i} x={svgX} y={PAD.top + iH + 14}
              fill="rgba(255,255,255,0.3)" fontSize={9} textAnchor="middle">{fmt(xv)}</text>
          )
        })}
        {/* Axis borders */}
        <line x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={PAD.top + iH}
          stroke="rgba(255,255,255,0.12)" strokeWidth={1} />
        <line x1={PAD.left} x2={PAD.left + iW} y1={PAD.top + iH} y2={PAD.top + iH}
          stroke="rgba(255,255,255,0.12)" strokeWidth={1} />
        {/* Series lines */}
        {seriesGroup.map((s, idx) => {
          const points = s.x.map((x, i) => `${px(x).toFixed(2)},${py(s.y[i]).toFixed(2)}`).join(' ')
          return (
            <polyline key={idx} points={points}
              fill="none" stroke={SERIES_COLORS[idx % SERIES_COLORS.length]}
              strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" opacity={0.9} />
          )
        })}
        {/* Axis labels */}
        <text x={PAD.left + iW / 2} y={H - 4}
          fill="rgba(255,255,255,0.35)" fontSize={9} textAnchor="middle">
          {seriesGroup[0]?.x_label || ''}
        </text>
        <text x={12} y={PAD.top + iH / 2}
          fill="rgba(255,255,255,0.35)" fontSize={9} textAnchor="middle"
          transform={`rotate(-90, 12, ${PAD.top + iH / 2})`}>
          {seriesGroup[0]?.y_label || ''}
        </text>
        {/* Legend (only if multiple series) */}
        {seriesGroup.length > 1 && seriesGroup.map((s, idx) => (
          <g key={idx}>
            <rect x={PAD.left + idx * 90} y={PAD.top + iH + 28}
              width={14} height={2.5} rx={1} fill={SERIES_COLORS[idx % SERIES_COLORS.length]} />
            <text x={PAD.left + idx * 90 + 18} y={PAD.top + iH + 31}
              fill="rgba(255,255,255,0.45)" fontSize={8.5}>{s.name}</text>
          </g>
        ))}
      </svg>
    </div>
  )
}

// ── Simulation result display ─────────────────────────────────────────────────

function SimulationResult({ result }) {
  // Group series by coordinate space (same x_label + y_label = same chart)
  const groups = useMemo(() => {
    if (!result?.series?.length) return []
    const map = new Map()
    for (const s of result.series) {
      const key = `${s.x_label}|${s.y_label}`
      if (!map.has(key)) map.set(key, [])
      map.get(key).push(s)
    }
    return [...map.entries()].map(([key, series]) => ({ key, series }))
  }, [result])

  const scalars = result?.scalars || {}
  const meta    = result?.meta    || {}

  return (
    <div className="space-y">
      {/* Scalar summary bar */}
      {Object.keys(scalars).length > 0 && (
        <div className="stats-bar">
          {Object.entries(scalars).map(([k, v]) => (
            <div key={k} className="stat-item">
              <div className="stat-value" style={{ fontSize: 14 }}>
                {typeof v === 'number' ? (Math.abs(v) >= 1e4 || (Math.abs(v) < 0.001 && v !== 0) ? v.toExponential(3) : v.toFixed(4)) : String(v)}
              </div>
              <div className="stat-label">{k.replace(/_/g, ' ')}</div>
            </div>
          ))}
        </div>
      )}

      {/* Charts — one per coordinate group */}
      {groups.map(({ key, series }) => (
        <SVGChart
          key={key}
          seriesGroup={series}
          title={series.length === 1 ? series[0].name : `${series[0].x_label} vs ${series[0].y_label}`}
        />
      ))}

      {/* Fallback: raw JSON if no series */}
      {!result?.series?.length && (
        <div className="card">
          <div className="section-label">Raw Result</div>
          <pre style={{ fontSize: 12, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', fontFamily: 'var(--mono)' }}>
            {JSON.stringify(result, null, 2)}
          </pre>
        </div>
      )}
    </div>
  )
}

// ── Parameter form ────────────────────────────────────────────────────────────

function ParamForm({ spec, params, onChange }) {
  if (!spec) return null
  return (
    <div>
      <div className="section-label" style={{ marginBottom: 12 }}>Parameters</div>
      <div className="grid-3" style={{ gap: 12 }}>
        {spec.parameters.map(p => (
          <div key={p.name} className="form-group" style={{ marginBottom: 0 }}>
            <label className="form-label" style={{ marginBottom: 4 }}>
              {p.description || p.name}
              {p.unit ? <span style={{ color: 'var(--text-muted)', fontSize: 10, marginLeft: 4 }}>({p.unit})</span> : null}
            </label>
            {p.type === 'bool' ? (
              <select
                className="input"
                value={params[p.name] ? 'true' : 'false'}
                onChange={e => onChange(p.name, e.target.value === 'true')}
              >
                <option value="false">False</option>
                <option value="true">True</option>
              </select>
            ) : (
              <input
                className="input"
                type="number"
                step={p.type === 'int' ? 1 : 'any'}
                min={p.min ?? undefined}
                max={p.max ?? undefined}
                value={params[p.name] ?? p.default}
                onChange={e => {
                  const v = p.type === 'int' ? parseInt(e.target.value, 10) : parseFloat(e.target.value)
                  onChange(p.name, isNaN(v) ? p.default : v)
                }}
              />
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

// ── Simulation card ───────────────────────────────────────────────────────────

function SimCard({ spec, selected, onSelect }) {
  return (
    <button
      className={`action-card${selected ? ' selected' : ''}`}
      style={{ padding: '12px 14px', textAlign: 'left' }}
      onClick={() => onSelect(spec.name)}
    >
      <FlaskConical size={14} className="action-card-icon" style={{ marginBottom: 6 }} />
      <div className="action-card-title" style={{ fontSize: 12, marginBottom: 4 }}>{spec.display_name}</div>
      <div style={{ display: 'flex', gap: 4 }}>
        <span style={{ fontSize: 9, color: COMPLEXITY_COLORS[spec.complexity] || 'var(--text-muted)', fontWeight: 600, letterSpacing: '0.04em', textTransform: 'uppercase' }}>
          {spec.complexity}
        </span>
      </div>
    </button>
  )
}

// ── Main page ─────────────────────────────────────────────────────────────────

export default function SimulationPage() {
  const [catalog, setCatalog]     = useState([])
  const [catLoading, setCatLoading] = useState(true)
  const [activeCategory, setActiveCategory] = useState('classical')
  const [selectedName, setSelectedName] = useState(null)
  const [params, setParams]       = useState({})
  const [loading, setLoading]     = useState(false)
  const [error, setError]         = useState(null)
  const [result, setResult]       = useState(null)
  const [showDesc, setShowDesc]   = useState(false)

  useEffect(() => {
    getSimulationCatalog()
      .then(d => {
        setCatalog(d.simulations || [])
        // Auto-select first classical
        const first = (d.simulations || []).find(s => s.category === 'classical')
        if (first) selectSim(first, d.simulations)
      })
      .catch(() => toast.error('Could not load simulation catalog'))
      .finally(() => setCatLoading(false))
  }, [])

  const categories = useMemo(() => {
    const cats = [...new Set(catalog.map(s => s.category))]
    return cats
  }, [catalog])

  const visibleSims = useMemo(
    () => catalog.filter(s => s.category === activeCategory),
    [catalog, activeCategory]
  )

  const selectedSpec = useMemo(
    () => catalog.find(s => s.name === selectedName) || null,
    [catalog, selectedName]
  )

  function selectSim(spec, allSims = catalog) {
    setSelectedName(spec.name)
    setResult(null)
    setError(null)
    setShowDesc(false)
    const defaults = {}
    spec.parameters.forEach(p => { defaults[p.name] = p.default })
    setParams(defaults)
  }

  const handleSelect = (name) => {
    const spec = catalog.find(s => s.name === name)
    if (spec) selectSim(spec)
  }

  const handleParam = (key, val) => setParams(prev => ({ ...prev, [key]: val }))

  const handleRun = async () => {
    if (!selectedName) { toast.error('Select a simulation first'); return }
    setLoading(true); setError(null); setResult(null)
    try {
      const data = await runSimulation(selectedName, params)
      setResult(data)
    } catch (e) {
      const msg = e.response?.data?.detail || e.message || 'Simulation failed'
      setError(msg)
      toast.error(msg)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Physics <span>Simulation</span></h1>
        <p className="page-subtitle">
          {catLoading ? 'Loading catalog…' : `${catalog.length} simulations across ${categories.length} categories`}
        </p>
      </div>

      {catLoading && (
        <div className="card"><div className="loading-center"><RefreshCw size={16} style={{ animation: 'spin 0.8s linear infinite', color: 'var(--accent)' }} /> Loading catalog…</div></div>
      )}

      {!catLoading && (
        <>
          {/* Category tabs */}
          <div className="tabs mb-6">
            {categories.map(cat => (
              <button
                key={cat}
                className={`tab${activeCategory === cat ? ' active' : ''}`}
                onClick={() => setActiveCategory(cat)}
              >
                {CATEGORY_LABELS[cat] || cat}
              </button>
            ))}
          </div>

          {/* Simulation grid */}
          <div className="card mb-6">
            <div className="grid-3" style={{ gap: 8, marginBottom: selectedSpec ? 20 : 0 }}>
              {visibleSims.map(s => (
                <SimCard key={s.name} spec={s} selected={selectedName === s.name} onSelect={handleSelect} />
              ))}
            </div>

            {selectedSpec && (
              <>
                {/* Description toggle */}
                <div style={{ marginBottom: 16 }}>
                  <button
                    style={{ background: 'none', border: 'none', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text-muted)', padding: 0 }}
                    onClick={() => setShowDesc(d => !d)}
                  >
                    {showDesc ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                    {selectedSpec.display_name} — {showDesc ? 'hide' : 'show'} description
                  </button>
                  {showDesc && (
                    <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.7, marginTop: 8, paddingLeft: 18 }}>
                      {selectedSpec.description}
                    </p>
                  )}
                </div>

                <ParamForm spec={selectedSpec} params={params} onChange={handleParam} />

                <div style={{ marginTop: 20 }}>
                  <button className="btn btn-primary" onClick={handleRun} disabled={loading}>
                    {loading
                      ? <><RefreshCw size={14} style={{ animation: 'spin 0.8s linear infinite' }} /> Running…</>
                      : <><Play size={14} /> Run Simulation</>
                    }
                  </button>
                </div>
              </>
            )}
          </div>
        </>
      )}

      {/* Error */}
      {error && !loading && (
        <div className="error-card">
          <AlertTriangle size={20} />
          <p>{error}</p>
          <button className="btn btn-secondary btn-sm" onClick={handleRun}>Retry</button>
        </div>
      )}

      {/* Loading */}
      {loading && (
        <div className="loading-center" style={{ padding: 32 }}>
          <FlaskConical size={20} style={{ color: 'var(--accent)' }} />
          Running {selectedSpec?.display_name}…
        </div>
      )}

      {/* Results */}
      {!loading && !error && result && (
        <div className="animate-slideUp">
          <SimulationResult result={result} />
        </div>
      )}

      {!catLoading && !loading && !error && !result && !selectedSpec && (
        <div className="card">
          <div className="empty-state">
            <FlaskConical size={36} className="empty-state-icon" />
            <div className="empty-state-title">Select a simulation</div>
            <div className="empty-state-desc">Choose a scenario from the catalog above, tune the parameters, and click Run.</div>
          </div>
        </div>
      )}
    </div>
  )
}
