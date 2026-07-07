import { useState, useMemo } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'
import {
  Cpu, Search, Play, Download, CheckCircle, XCircle, AlertTriangle, Loader2,
} from 'lucide-react'
import KatexRenderer from '@/components/ui/KatexRenderer'
import { api } from '@/api'
import type { PhysicsTool, SimulationResult } from '@/types'

// ── Category labels ───────────────────────────────────────────────────────────

const CATEGORY_LABELS: Record<string, string> = {
  'numerical_methods/ode_solvers':    'ODE Solvers',
  'numerical_methods/root_finding':   'Root Finding',
  'numerical_methods/linear_algebra': 'Linear Algebra',
  'numerical_methods/integration':    'Integration',
  'simulations/mechanics':            'Classical Mechanics',
  'simulations/nbody':                'N-Body / Orbital',
  'simulations/waves_pde':            'Waves & PDE',
  'simulations/quantum':              'Quantum',
  'simulations/statistical':          'Statistical',
  'computational_physics/pde':        'Computational PDE',
  'computational_physics/fem':        'Finite Element',
  'computational_physics/md':         'Molecular Dynamics',
  'computational_physics/monte_carlo':'Monte Carlo',
  'advanced/gravity':                 'Advanced Gravity',
  'advanced/galaxy':                  'Galaxy Formation',
  'advanced/fluids':                  'Fluid Dynamics',
  'advanced/electromagnetics':        'Electromagnetics',
  'advanced/quantum_computing':       'Quantum Computing',
}

function categoryLabel(raw: string): string {
  return CATEGORY_LABELS[raw] ?? raw
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function formatScalar(v: unknown): string {
  if (typeof v === 'number') {
    if (Math.abs(v) >= 1e4 || (Math.abs(v) < 0.001 && v !== 0)) return v.toExponential(3)
    return v.toFixed(4)
  }
  return String(v)
}

function isNumericArray(x: unknown): x is number[] {
  return Array.isArray(x) && x.length > 0 && typeof x[0] === 'number'
}

// ── Chart data extraction ─────────────────────────────────────────────────────

interface ChartSeries {
  xKey: string
  yKey: string
  data: Array<Record<string, number>>
}

function extractChartSeries(result: Record<string, unknown>): ChartSeries | null {
  const xCandidates = ['t', 'time', 'x']
  const yCandidates = ['y', 'positions', 'solution']

  let xKey: string | null = null
  let yKey: string | null = null

  for (const k of xCandidates) {
    if (isNumericArray(result[k])) { xKey = k; break }
  }
  for (const k of yCandidates) {
    if (isNumericArray(result[k])) { yKey = k; break }
  }

  if (!xKey || !yKey) return null

  const xArr = result[xKey] as number[]
  const yArr = result[yKey] as number[]
  const len  = Math.min(xArr.length, yArr.length)

  const data: Array<Record<string, number>> = []
  for (let i = 0; i < len; i++) {
    data.push({ [xKey]: xArr[i], [yKey]: yArr[i] })
  }

  return { xKey, yKey, data }
}

// ── Scalar grid extraction ────────────────────────────────────────────────────

function extractScalars(result: Record<string, unknown>): Array<[string, unknown]> {
  return Object.entries(result)
    .filter(([, v]) => !Array.isArray(v) && typeof v !== 'object')
    .slice(0, 8)
}

// ── Sub-components ────────────────────────────────────────────────────────────

function CategoryBadge({ category }: { category: string }) {
  return (
    <span
      className="badge badge-accent"
      style={{ fontSize: '0.68rem', marginLeft: 6 }}
    >
      {categoryLabel(category)}
    </span>
  )
}

function Spinner() {
  return (
    <Loader2
      size={14}
      style={{ display: 'inline-block', animation: 'spin 0.8s linear infinite', verticalAlign: 'middle' }}
    />
  )
}

// ── Left panel: Tool catalog ──────────────────────────────────────────────────

interface ToolCatalogProps {
  tools: PhysicsTool[]
  selectedTool: PhysicsTool | null
  params: Record<string, unknown>
  loading: boolean
  onSelectTool: (tool: PhysicsTool) => void
  onParamChange: (key: string, value: unknown) => void
  onRun: () => void
}

function ToolCatalog({
  tools,
  selectedTool,
  params,
  loading,
  onSelectTool,
  onParamChange,
  onRun,
}: ToolCatalogProps) {
  const [search, setSearch] = useState('')
  const [categoryFilter, setCategoryFilter] = useState<string>('')

  const categories = useMemo(() => {
    const cats = Array.from(new Set(tools.map((t) => t.category))).sort()
    return cats
  }, [tools])

  const filtered = useMemo(() => {
    const q = search.toLowerCase()
    return tools.filter((t) => {
      const matchSearch =
        !q ||
        t.name.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q)
      const matchCat = !categoryFilter || t.category === categoryFilter
      return matchSearch && matchCat
    })
  }, [tools, search, categoryFilter])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* Search + category filter */}
      <div style={{ display: 'flex', gap: 8 }}>
        <div style={{ position: 'relative', flex: 1 }}>
          <Search
            size={14}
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
            type="text"
            className="form-control"
            placeholder="Search tools…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            style={{ paddingLeft: 32 }}
          />
        </div>
        <select
          className="form-select"
          style={{ width: 'auto', flexShrink: 0 }}
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value)}
        >
          <option value="">All</option>
          {categories.map((c) => (
            <option key={c} value={c}>
              {categoryLabel(c)}
            </option>
          ))}
        </select>
      </div>

      {/* Tool list */}
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: 6,
          maxHeight: selectedTool ? 320 : 520,
          overflowY: 'auto',
          paddingRight: 2,
        }}
      >
        {filtered.length === 0 && (
          <div style={{ color: 'var(--text-muted)', fontSize: '0.84rem', textAlign: 'center', padding: 24 }}>
            No tools match your filters
          </div>
        )}
        {filtered.map((tool) => (
          <div
            key={tool.name}
            className={`tool-card${selectedTool?.name === tool.name ? ' selected' : ''}`}
            onClick={() => onSelectTool(tool)}
          >
            <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 4 }}>
              <span style={{ fontWeight: 500, fontSize: '0.84rem', color: 'var(--text-primary)' }}>
                {tool.name}
              </span>
              <CategoryBadge category={tool.category} />
            </div>
            <p
              style={{
                fontSize: '0.78rem',
                color: 'var(--text-secondary)',
                margin: '4px 0 0',
                lineHeight: 1.4,
              }}
            >
              {tool.description.length > 80
                ? tool.description.slice(0, 80) + '…'
                : tool.description}
            </p>
          </div>
        ))}
      </div>

      {/* Parameter panel */}
      {selectedTool && (
        <div
          className="card"
          style={{ padding: '16px', marginTop: 4 }}
        >
          <div
            style={{
              fontSize: '0.84rem',
              fontWeight: 600,
              color: 'var(--text-primary)',
              marginBottom: 12,
            }}
          >
            {selectedTool.name}
          </div>

          {Object.entries(selectedTool.parameters).length === 0 ? (
            <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
              No parameters required.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
              {Object.entries(selectedTool.parameters).map(([key, spec]) => {
                const label = spec.description
                  ? `${spec.description}${spec.unit ? ` (${spec.unit})` : ''}`
                  : `${key}${spec.unit ? ` (${spec.unit})` : ''}`

                return (
                  <div key={key} className="param-row">
                    <label
                      className="param-label"
                      htmlFor={`param-${key}`}
                      style={{ flex: 1, minWidth: 0 }}
                    >
                      {label}
                    </label>

                    {spec.type === 'boolean' ? (
                      <select
                        id={`param-${key}`}
                        className="form-select"
                        style={{ width: 90, flexShrink: 0, fontSize: '0.8rem' }}
                        value={String(params[key] ?? spec.default ?? false)}
                        onChange={(e) =>
                          onParamChange(key, e.target.value === 'true')
                        }
                      >
                        <option value="true">True</option>
                        <option value="false">False</option>
                      </select>
                    ) : spec.type === 'string' ? (
                      <input
                        id={`param-${key}`}
                        type="text"
                        className="form-control"
                        style={{ width: 120, flexShrink: 0, fontSize: '0.8rem' }}
                        value={String(params[key] ?? spec.default ?? '')}
                        onChange={(e) => onParamChange(key, e.target.value)}
                      />
                    ) : (
                      <input
                        id={`param-${key}`}
                        type="number"
                        step="any"
                        min={spec.min}
                        max={spec.max}
                        className="form-control"
                        style={{ width: 110, flexShrink: 0, fontSize: '0.8rem' }}
                        value={String(params[key] ?? spec.default ?? 0)}
                        onChange={(e) =>
                          onParamChange(
                            key,
                            e.target.value === '' ? '' : Number(e.target.value),
                          )
                        }
                      />
                    )}
                  </div>
                )
              })}
            </div>
          )}

          <button
            className="btn btn-primary"
            style={{ width: '100%', marginTop: 16, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6 }}
            disabled={loading}
            onClick={onRun}
          >
            {loading ? (
              <>
                <Spinner /> Running…
              </>
            ) : (
              <>
                <Play size={14} /> Run Simulation
              </>
            )}
          </button>
        </div>
      )}
    </div>
  )
}

// ── Right panel: Results ──────────────────────────────────────────────────────

interface ResultPanelProps {
  loading: boolean
  error: string | null
  result: SimulationResult | null
  selectedTool: PhysicsTool | null
}

function ResultPanel({ loading, error, result, selectedTool }: ResultPanelProps) {
  // Empty state
  if (!loading && !error && !result) {
    return (
      <div
        className="empty-state"
        style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius)',
          height: '100%',
          minHeight: 420,
        }}
      >
        <Cpu size={40} className="empty-icon" />
        <h5>56 physics tools ready</h5>
        <p>
          {selectedTool
            ? `Configure parameters for "${selectedTool.name}" and press Run Simulation.`
            : 'Select a tool from the catalog, configure its parameters, and run a simulation.'}
        </p>
      </div>
    )
  }

  // Loading
  if (loading) {
    return (
      <div
        style={{
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          justifyContent: 'center',
          gap: 16,
          minHeight: 420,
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius)',
        }}
      >
        <Loader2
          size={36}
          style={{ color: 'var(--accent)', animation: 'spin 1s linear infinite' }}
        />
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', margin: 0 }}>
          Running simulation…
        </p>
      </div>
    )
  }

  // Error
  if (error) {
    return (
      <div
        className="card"
        style={{
          padding: 24,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: 12,
          minHeight: 200,
        }}
      >
        <AlertTriangle size={28} style={{ color: 'var(--danger)' }} />
        <p style={{ color: 'var(--danger)', fontSize: '0.875rem', margin: 0, textAlign: 'center' }}>
          {error}
        </p>
      </div>
    )
  }

  if (!result) return null

  const chartSeries = result.result ? extractChartSeries(result.result) : null
  const scalars     = result.result ? extractScalars(result.result) : []
  const converged   = result.convergence?.converged

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
        <h5 style={{ margin: 0, fontWeight: 600, fontSize: '1rem', color: 'var(--text-primary)' }}>
          {result.name ?? result.function_called ?? selectedTool?.name ?? 'Result'}
        </h5>
        {converged === true && (
          <span className="badge badge-success" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <CheckCircle size={11} /> Converged
          </span>
        )}
        {converged === false && (
          <span className="badge badge-danger" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <XCircle size={11} /> Not converged
          </span>
        )}
      </div>

      {/* Governing equation */}
      {result.equation_latex && (
        <div>
          <div className="section-title" style={{ marginBottom: 6 }}>Governing equation</div>
          <KatexRenderer latex={result.equation_latex} displayMode />
        </div>
      )}

      {/* Metric row */}
      {(result.error_vs_analytical != null ||
        result.convergence?.iterations != null ||
        result.convergence?.final_residual != null) && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
          {result.error_vs_analytical != null && (
            <div
              style={{
                background: 'var(--bg-card)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px 14px',
                minWidth: 130,
              }}
            >
              <div className="section-title" style={{ marginBottom: 2 }}>vs analytical</div>
              <div style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                {Number(result.error_vs_analytical).toExponential(3)}
              </div>
            </div>
          )}
          {result.convergence?.iterations != null && (
            <div
              style={{
                background: 'var(--bg-card)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px 14px',
                minWidth: 130,
              }}
            >
              <div className="section-title" style={{ marginBottom: 2 }}>Iterations</div>
              <div style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                {result.convergence.iterations}
              </div>
            </div>
          )}
          {result.convergence?.final_residual != null && (
            <div
              style={{
                background: 'var(--bg-card)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px 14px',
                minWidth: 130,
              }}
            >
              <div className="section-title" style={{ marginBottom: 2 }}>Final residual</div>
              <div style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                {Number(result.convergence.final_residual).toExponential(3)}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Chart */}
      {chartSeries && (
        <div
          className="card"
          style={{ padding: '16px 16px 8px' }}
        >
          <div className="section-title" style={{ marginBottom: 12 }}>
            {chartSeries.yKey} vs {chartSeries.xKey}
          </div>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={chartSeries.data} margin={{ top: 4, right: 12, bottom: 4, left: 8 }}>
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="var(--border)"
                vertical={false}
              />
              <XAxis
                dataKey={chartSeries.xKey}
                tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: 'var(--border)' }}
              />
              <YAxis
                tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                width={50}
              />
              <Tooltip
                contentStyle={{
                  background: 'var(--bg-elevated)',
                  border: '1px solid var(--border-strong)',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: '0.8rem',
                  color: 'var(--text-primary)',
                }}
                itemStyle={{ color: 'var(--accent)' }}
              />
              <Line
                type="monotone"
                dataKey={chartSeries.yKey}
                stroke="var(--accent)"
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4, fill: 'var(--accent)' }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Scalar grid */}
      {scalars.length > 0 && (
        <div>
          <div className="section-title" style={{ marginBottom: 8 }}>Result values</div>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))',
              gap: 8,
            }}
          >
            {scalars.map(([key, val]) => (
              <div
                key={key}
                style={{
                  background: 'var(--bg-card)',
                  border: '1px solid var(--border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '10px 12px',
                }}
              >
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 4 }}>
                  {key.replace(/_/g, ' ')}
                </div>
                <div style={{ fontSize: '0.95rem', fontWeight: 600, color: 'var(--text-primary)', wordBreak: 'break-all' }}>
                  {formatScalar(val)}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Accuracy statement */}
      {result.accuracy_statement && (
        <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.6, margin: 0 }}>
          {result.accuracy_statement}
        </p>
      )}

      {/* Assumptions */}
      {result.assumptions && result.assumptions.length > 0 && (
        <div>
          <div className="section-title" style={{ marginBottom: 6 }}>Assumptions</div>
          <ul style={{ margin: 0, paddingLeft: 20, display: 'flex', flexDirection: 'column', gap: 4 }}>
            {result.assumptions.map((a, i) => (
              <li key={i} style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                {a}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Download buttons */}
      {(result.plot_path || result.animation_path || result.csv_path) && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          {result.plot_path && (
            <a
              href={result.plot_path}
              download
              className="btn btn-ghost btn-sm"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
            >
              <Download size={13} /> Plot
            </a>
          )}
          {result.animation_path && (
            <a
              href={result.animation_path}
              download
              className="btn btn-ghost btn-sm"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
            >
              <Download size={13} /> Animation
            </a>
          )}
          {result.csv_path && (
            <a
              href={result.csv_path}
              download
              className="btn btn-ghost btn-sm"
              style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
            >
              <Download size={13} /> CSV
            </a>
          )}
        </div>
      )}
    </div>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function Simulation() {
  const [selectedTool, setSelectedTool] = useState<PhysicsTool | null>(null)
  const [params, setParams] = useState<Record<string, unknown>>({})
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [runError, setRunError] = useState<string | null>(null)

  // Load all tools on mount
  const { data: allTools = [] } = useQuery({
    queryKey: ['physics', 'tools'],
    queryFn: () => api.physics.tools(),
    staleTime: 5 * 60 * 1000,
  })

  // Simulation mutation
  const simulate = useMutation({
    mutationFn: ({ query, parameters }: { query: string; parameters: Record<string, unknown> }) =>
      api.physics.simulate(query, parameters),
    onSuccess: (data) => {
      setResult(data)
      setRunError(null)
    },
    onError: (err: Error) => {
      setRunError(err.message ?? 'Simulation failed')
      setResult(null)
    },
  })

  function handleSelectTool(tool: PhysicsTool) {
    setSelectedTool(tool)
    setResult(null)
    setRunError(null)
    // Populate defaults
    const defaults: Record<string, unknown> = {}
    for (const [key, spec] of Object.entries(tool.parameters)) {
      defaults[key] = spec.default ?? ''
    }
    setParams(defaults)
  }

  function handleParamChange(key: string, value: unknown) {
    setParams((prev) => ({ ...prev, [key]: value }))
  }

  function handleRun() {
    if (!selectedTool) return
    setResult(null)
    setRunError(null)
    simulate.mutate({ query: selectedTool.name, parameters: params })
  }

  return (
    <div className="container-fluid" style={{ padding: 0 }}>
      <div className="row g-0" style={{ minHeight: 'calc(100vh - var(--topbar-h))', alignItems: 'flex-start' }}>
        {/* Left panel: tool catalog */}
        <div
          className="col-lg-4"
          style={{
            padding: '20px 16px 20px 0',
            borderRight: '1px solid var(--border)',
            minHeight: 'calc(100vh - var(--topbar-h))',
          }}
        >
          <ToolCatalog
            tools={allTools}
            selectedTool={selectedTool}
            params={params}
            loading={simulate.isPending}
            onSelectTool={handleSelectTool}
            onParamChange={handleParamChange}
            onRun={handleRun}
          />
        </div>

        {/* Right panel: results */}
        <div className="col-lg-8" style={{ padding: '20px 0 20px 20px' }}>
          <ResultPanel
            loading={simulate.isPending}
            error={runError}
            result={result}
            selectedTool={selectedTool}
          />
        </div>
      </div>
    </div>
  )
}
