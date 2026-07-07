import { useCallback, useRef, useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  FlaskConical, Upload, RefreshCw, Trash2, RotateCcw,
  CheckCircle2, XCircle, Loader2, Clock, ChevronRight,
  AlertTriangle, Info, FileText,
} from 'lucide-react'
import { api } from '@/api'

// ── Types ─────────────────────────────────────────────────────────────────────

interface RunSummary {
  run_id: string
  paper_id: string
  paper_title: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  stage: string
  score: number | null
  overall_status: string
  error: string | null
  created_at: string
  updated_at: string
}

interface Discrepancy {
  discrepancy_id: string
  cause_type: string
  description: string
  evidence: string
  severity: 'minor' | 'moderate' | 'major' | 'critical'
  suggested_action: string
}

interface RunDetail extends RunSummary {
  report: {
    paper_title: string
    overall_status: string
    confidence: number
    score: number
    score_breakdown: Record<string, number>
    simulation_success: boolean
    equations_extracted: number
    parameters_extracted: number
    parameters_missing: number
    figures_matched: number
    figures_total: number
    tables_matched: number
    tables_total: number
    avg_numerical_error: number | null
    discrepancies: Discrepancy[]
    missing_information: string[]
    recommendations: string[]
    diagnostic_message: string
  } | null
}

// ── Helpers ───────────────────────────────────────────────────────────────────

const STAGE_ORDER = [
  'paper_analysis',
  'equation_extraction',
  'parameter_extraction',
  'simulation_planning',
  'config_generation',
  'simulation_execution',
  'result_extraction',
  'comparison',
  'discrepancy_analysis',
  'report_generation',
  'completed',
]

const STAGE_LABELS: Record<string, string> = {
  paper_analysis:       'Paper Analysis',
  equation_extraction:  'Equation Extraction',
  parameter_extraction: 'Parameter Extraction',
  simulation_planning:  'Simulation Planning',
  config_generation:    'Config Generation',
  simulation_execution: 'Simulation Execution',
  result_extraction:    'Result Extraction',
  comparison:           'Comparison',
  discrepancy_analysis: 'Discrepancy Analysis',
  report_generation:    'Report Generation',
  completed:            'Completed',
}

function scoreColor(score: number): string {
  if (score >= 80) return 'var(--success)'
  if (score >= 50) return 'var(--warning)'
  return 'var(--danger)'
}

function statusBadgeClass(status: string): string {
  if (status === 'completed') return 'badge-success'
  if (status === 'failed')    return 'badge-danger'
  if (status === 'running')   return 'badge-warning'
  return 'badge-muted'
}

function severityColor(sev: string): string {
  if (sev === 'critical') return 'var(--danger)'
  if (sev === 'major')    return '#f97316'
  if (sev === 'moderate') return 'var(--warning)'
  return 'var(--text-muted)'
}

function relativeTime(iso: string): string {
  const ms = Date.now() - new Date(iso).getTime()
  const s = Math.floor(ms / 1000)
  if (s < 60)  return `${s}s ago`
  const m = Math.floor(s / 60)
  if (m < 60)  return `${m}m ago`
  const h = Math.floor(m / 60)
  if (h < 24)  return `${h}h ago`
  return `${Math.floor(h / 24)}d ago`
}

// ── Sub-components ────────────────────────────────────────────────────────────

function ScoreGauge({ score }: { score: number }) {
  const color = scoreColor(score)
  const pct   = Math.min(100, Math.max(0, score))
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
      <div
        style={{
          width: 88, height: 88, borderRadius: '50%',
          background: `conic-gradient(${color} ${pct * 3.6}deg, var(--bg-card) 0deg)`,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          boxShadow: `0 0 0 4px var(--bg-card)`,
          position: 'relative',
        }}
      >
        <div
          style={{
            width: 64, height: 64, borderRadius: '50%',
            background: 'var(--bg-card)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            flexDirection: 'column',
          }}
        >
          <span style={{ fontSize: '1.4rem', fontWeight: 700, color, lineHeight: 1 }}>
            {Math.round(score)}
          </span>
          <span style={{ fontSize: '0.60rem', color: 'var(--text-muted)' }}>/ 100</span>
        </div>
      </div>
    </div>
  )
}

function ScoreBar({ label, value, max = 100 }: { label: string; value: number; max?: number }) {
  const pct   = Math.round(Math.min(100, (value / max) * 100))
  const color = scoreColor(value)
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
        <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>{label}</span>
        <span style={{ fontSize: '0.78rem', color, fontWeight: 600 }}>{Math.round(value)}</span>
      </div>
      <div style={{ height: 5, background: 'var(--border)', borderRadius: 3, overflow: 'hidden' }}>
        <div style={{ width: `${pct}%`, height: '100%', background: color, borderRadius: 3, transition: 'width 0.5s ease' }} />
      </div>
    </div>
  )
}

function StageTimeline({ currentStage, status }: { currentStage: string; status: string }) {
  const currentIdx = STAGE_ORDER.indexOf(currentStage)
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
      {STAGE_ORDER.filter(s => s !== 'completed').map((stage, i) => {
        const isDone    = currentIdx > i || (status === 'completed')
        const isActive  = currentStage === stage && status === 'running'
        const isFailed  = status === 'failed' && currentStage === stage
        return (
          <div key={stage} style={{ display: 'flex', alignItems: 'flex-start', gap: 10, padding: '5px 0' }}>
            {/* Icon */}
            <div style={{ flexShrink: 0, width: 20, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              {isFailed ? (
                <XCircle size={16} style={{ color: 'var(--danger)' }} />
              ) : isDone ? (
                <CheckCircle2 size={16} style={{ color: 'var(--success)' }} />
              ) : isActive ? (
                <Loader2 size={16} style={{ color: 'var(--accent)', animation: 'spin 1s linear infinite' }} />
              ) : (
                <div style={{ width: 14, height: 14, borderRadius: '50%', border: '2px solid var(--border)', marginTop: 1 }} />
              )}
              {i < STAGE_ORDER.length - 2 && (
                <div style={{ width: 2, flex: 1, minHeight: 8, background: isDone ? 'var(--success)' : 'var(--border)', marginTop: 2, opacity: 0.5 }} />
              )}
            </div>
            {/* Label */}
            <span style={{
              fontSize: '0.82rem',
              color: isFailed ? 'var(--danger)' : isDone ? 'var(--text-primary)' : isActive ? 'var(--accent)' : 'var(--text-muted)',
              fontWeight: isActive || isFailed ? 600 : isDone ? 500 : 400,
              paddingTop: 1,
            }}>
              {STAGE_LABELS[stage] ?? stage}
            </span>
          </div>
        )
      })}
    </div>
  )
}

function MetricsGrid({ report }: { report: NonNullable<RunDetail['report']> }) {
  const metrics = [
    { label: 'Equations',  value: report.equations_extracted,  sub: 'extracted' },
    { label: 'Parameters', value: report.parameters_extracted, sub: 'found' },
    { label: 'Missing',    value: report.parameters_missing,   sub: 'params' },
    { label: 'Figures',    value: `${report.figures_matched}/${report.figures_total}`, sub: 'matched' },
    { label: 'Tables',     value: `${report.tables_matched}/${report.tables_total}`,  sub: 'matched' },
    { label: 'Avg Error',  value: report.avg_numerical_error != null ? `${(report.avg_numerical_error * 100).toFixed(1)}%` : '—', sub: 'numerical' },
  ]
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8 }}>
      {metrics.map(m => (
        <div key={m.label} className="card p-2" style={{ textAlign: 'center' }}>
          <div style={{ fontSize: '1.2rem', fontWeight: 700, color: 'var(--text-primary)', lineHeight: 1.2 }}>{m.value}</div>
          <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>{m.label}</div>
          <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>{m.sub}</div>
        </div>
      ))}
    </div>
  )
}

// ── Drop zone ─────────────────────────────────────────────────────────────────

function DropZone({ onFile }: { onFile: (f: File) => void }) {
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f && f.type === 'application/pdf') onFile(f)
  }, [onFile])

  return (
    <div
      onClick={() => inputRef.current?.click()}
      onDragOver={e => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
      style={{
        border: `2px dashed ${dragOver ? 'var(--accent)' : 'var(--border)'}`,
        borderRadius: 8,
        padding: '24px 16px',
        textAlign: 'center',
        cursor: 'pointer',
        background: dragOver ? 'var(--accent-dim)' : 'transparent',
        transition: 'all 0.2s',
      }}
    >
      <Upload size={24} style={{ color: 'var(--text-muted)', marginBottom: 8 }} />
      <div style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginBottom: 4 }}>
        Drop PDF here or click to browse
      </div>
      <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>PDF files only</div>
      <input ref={inputRef} type="file" accept=".pdf" style={{ display: 'none' }}
        onChange={e => { const f = e.target.files?.[0]; if (f) onFile(f) }} />
    </div>
  )
}

// ── Upload panel ──────────────────────────────────────────────────────────────

function UploadPanel({ onRunStarted }: { onRunStarted: () => void }) {
  const [file, setFile]         = useState<File | null>(null)
  const [title, setTitle]       = useState('')
  const [arxivId, setArxivId]   = useState('')
  const [mode, setMode]         = useState<'file' | 'arxiv'>('file')
  const qc = useQueryClient()

  const mutation = useMutation({
    mutationFn: () =>
      mode === 'file'
        ? api.reproducibility.run(file!, title || undefined, arxivId || undefined)
        : api.reproducibility.runByArxivId(arxivId, title || undefined),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['are-runs'] })
      setFile(null); setTitle(''); setArxivId('')
      onRunStarted()
    },
  })

  const canSubmit = mode === 'file' ? !!file : !!arxivId.trim()

  return (
    <div className="card p-3 mb-3">
      {/* Mode tabs */}
      <div style={{ display: 'flex', gap: 4, marginBottom: 12 }}>
        {(['file', 'arxiv'] as const).map(m => (
          <button
            key={m}
            onClick={() => setMode(m)}
            style={{
              flex: 1, padding: '5px 0', border: 'none', borderRadius: 6,
              fontSize: '0.80rem', fontWeight: 600, cursor: 'pointer',
              background: mode === m ? 'var(--accent)' : 'var(--bg-card)',
              color: mode === m ? '#fff' : 'var(--text-secondary)',
            }}
          >
            {m === 'file' ? 'Upload PDF' : 'arXiv ID'}
          </button>
        ))}
      </div>

      {mode === 'file' ? (
        <>
          {file ? (
            <div
              className="card p-2 mb-2"
              style={{ display: 'flex', alignItems: 'center', gap: 8, borderColor: 'var(--accent)' }}
            >
              <FileText size={16} style={{ color: 'var(--accent)', flexShrink: 0 }} />
              <span style={{ fontSize: '0.82rem', color: 'var(--text-primary)', flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {file.name}
              </span>
              <button
                onClick={() => setFile(null)}
                style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', flexShrink: 0 }}
              >
                <XCircle size={14} />
              </button>
            </div>
          ) : (
            <DropZone onFile={setFile} />
          )}
          <input
            className="form-control mt-2"
            placeholder="Title (optional)"
            value={title}
            onChange={e => setTitle(e.target.value)}
            style={{ fontSize: '0.84rem' }}
          />
        </>
      ) : (
        <>
          <input
            className="form-control mb-2"
            placeholder="e.g. 2301.07041"
            value={arxivId}
            onChange={e => setArxivId(e.target.value)}
            style={{ fontSize: '0.84rem' }}
          />
          <input
            className="form-control"
            placeholder="Title (optional)"
            value={title}
            onChange={e => setTitle(e.target.value)}
            style={{ fontSize: '0.84rem' }}
          />
        </>
      )}

      <button
        className="btn btn-primary mt-2"
        style={{ width: '100%' }}
        disabled={mutation.isPending || !canSubmit}
        onClick={() => mutation.mutate()}
      >
        {mutation.isPending ? (
          <><Loader2 size={13} style={{ marginRight: 6, animation: 'spin 1s linear infinite' }} />Starting…</>
        ) : (
          <><FlaskConical size={13} style={{ marginRight: 6 }} />Run Reproducibility Check</>
        )}
      </button>

      {mutation.isError && (
        <div style={{ marginTop: 8, fontSize: '0.78rem', color: 'var(--danger)' }}>
          {(mutation.error as Error).message}
        </div>
      )}
    </div>
  )
}

// ── Run card (history list item) ──────────────────────────────────────────────

function RunCard({
  run, selected, onClick,
}: {
  run: RunSummary
  selected: boolean
  onClick: () => void
}) {
  const isRunning = run.status === 'running'
  return (
    <div
      onClick={onClick}
      className="card p-3"
      style={{
        cursor: 'pointer',
        marginBottom: 6,
        borderColor: selected ? 'var(--accent)' : 'transparent',
        background: selected ? 'var(--accent-dim)' : 'var(--bg-card)',
        transition: 'all 0.15s',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 8 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--text-primary)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {run.paper_title || run.paper_id || run.run_id}
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 4 }}>
            <span className={`badge ${statusBadgeClass(run.status)}`} style={{ fontSize: '0.65rem' }}>
              {isRunning ? (
                <><Loader2 size={9} style={{ marginRight: 3, animation: 'spin 1s linear infinite' }} />{STAGE_LABELS[run.stage] ?? run.stage}</>
              ) : run.status}
            </span>
            {run.score != null && (
              <span style={{ fontSize: '0.72rem', color: scoreColor(run.score), fontWeight: 600 }}>
                {Math.round(run.score)}
              </span>
            )}
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 4, flexShrink: 0 }}>
          <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
            {relativeTime(run.created_at)}
          </span>
          <ChevronRight size={13} style={{ color: 'var(--text-muted)' }} />
        </div>
      </div>
    </div>
  )
}

// ── Report view ───────────────────────────────────────────────────────────────

function ReportView({ run }: { run: RunDetail }) {
  const qc = useQueryClient()
  const retryMutation = useMutation({
    mutationFn: () => api.reproducibility.retry(run.run_id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['are-runs'] }),
  })
  const deleteMutation = useMutation({
    mutationFn: () => api.reproducibility.delete(run.run_id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['are-runs'] }),
  })

  const report = run.report

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Header */}
      <div className="card p-4">
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: 16 }}>
          {report && <ScoreGauge score={report.score ?? 0} />}
          <div style={{ flex: 1 }}>
            <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: 4 }}>
              {run.paper_title || run.paper_id}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
              <span className={`badge ${statusBadgeClass(run.status)}`} style={{ textTransform: 'capitalize' }}>
                {run.status}
              </span>
              {report && (
                <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                  {report.overall_status}
                </span>
              )}
            </div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
              Run ID: <code style={{ color: 'var(--accent)' }}>{run.run_id}</code>
              &nbsp;·&nbsp;{relativeTime(run.created_at)}
            </div>
          </div>
          {/* Actions */}
          <div style={{ display: 'flex', gap: 6 }}>
            {run.status !== 'running' && (
              <button
                className="btn btn-ghost btn-sm"
                title="Retry"
                onClick={() => retryMutation.mutate()}
                disabled={retryMutation.isPending}
              >
                <RotateCcw size={14} />
              </button>
            )}
            <button
              className="btn btn-ghost btn-sm"
              title="Delete"
              onClick={() => { if (confirm('Delete this run?')) deleteMutation.mutate() }}
              style={{ color: 'var(--danger)' }}
            >
              <Trash2 size={14} />
            </button>
          </div>
        </div>

        {run.status === 'running' && (
          <div style={{ marginTop: 16 }}>
            <StageTimeline currentStage={run.stage} status={run.status} />
          </div>
        )}
      </div>

      {run.status === 'failed' && run.error && (
        <div className="card p-3" style={{ borderColor: 'var(--danger)', background: 'rgba(220,38,38,0.06)' }}>
          <div style={{ display: 'flex', gap: 8 }}>
            <XCircle size={16} style={{ color: 'var(--danger)', flexShrink: 0, marginTop: 1 }} />
            <div>
              <div style={{ fontSize: '0.84rem', fontWeight: 600, color: 'var(--danger)', marginBottom: 4 }}>Pipeline Failed</div>
              <div style={{ fontSize: '0.80rem', color: 'var(--text-secondary)' }}>{run.error}</div>
            </div>
          </div>
        </div>
      )}

      {report && (
        <>
          {/* Metrics grid */}
          <div className="card p-3">
            <div className="section-title mb-3">Metrics</div>
            <MetricsGrid report={report} />
          </div>

          {/* Score breakdown */}
          {Object.keys(report.score_breakdown ?? {}).length > 0 && (
            <div className="card p-3">
              <div className="section-title mb-3">Score Breakdown</div>
              {Object.entries(report.score_breakdown).map(([k, v]) => (
                <ScoreBar key={k} label={k.replace(/_/g, ' ')} value={v} />
              ))}
            </div>
          )}

          {/* Discrepancies */}
          {report.discrepancies?.length > 0 && (
            <div className="card p-0" style={{ overflow: 'hidden' }}>
              <div style={{ padding: '10px 16px', borderBottom: '1px solid var(--border)', background: 'var(--bg-elevated)' }}>
                <div className="section-title mb-0">
                  Discrepancies ({report.discrepancies.length})
                </div>
              </div>
              {report.discrepancies.map((d, i) => (
                <div
                  key={d.discrepancy_id}
                  style={{
                    padding: '12px 16px',
                    borderBottom: i < report.discrepancies.length - 1 ? '1px solid var(--border)' : 'none',
                    borderLeft: `3px solid ${severityColor(d.severity)}`,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                    <span style={{
                      fontSize: '0.68rem', fontWeight: 700, textTransform: 'uppercase',
                      color: severityColor(d.severity), letterSpacing: '0.05em',
                    }}>
                      {d.severity}
                    </span>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'capitalize' }}>
                      {d.cause_type.replace(/_/g, ' ')}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.84rem', color: 'var(--text-primary)', marginBottom: d.suggested_action ? 4 : 0 }}>
                    {d.description}
                  </div>
                  {d.suggested_action && (
                    <div style={{ fontSize: '0.78rem', color: 'var(--accent)' }}>
                      → {d.suggested_action}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}

          {/* Missing information */}
          {report.missing_information?.length > 0 && (
            <div className="card p-3">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                <AlertTriangle size={15} style={{ color: 'var(--warning)' }} />
                <div className="section-title mb-0">Missing Information</div>
              </div>
              <ul style={{ margin: 0, paddingLeft: 20, display: 'flex', flexDirection: 'column', gap: 4 }}>
                {report.missing_information.map((m, i) => (
                  <li key={i} style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>{m}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Recommendations */}
          {report.recommendations?.length > 0 && (
            <div className="card p-3">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                <Info size={15} style={{ color: 'var(--accent)' }} />
                <div className="section-title mb-0">Recommendations</div>
              </div>
              <ul style={{ margin: 0, paddingLeft: 20, display: 'flex', flexDirection: 'column', gap: 4 }}>
                {report.recommendations.map((r, i) => (
                  <li key={i} style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>{r}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Stage timeline for completed runs */}
          {run.status === 'completed' && (
            <div className="card p-3">
              <div className="section-title mb-3">Pipeline Stages</div>
              <StageTimeline currentStage="completed" status="completed" />
            </div>
          )}

          {/* Diagnostic */}
          {report.diagnostic_message && (
            <div className="card p-3" style={{ background: 'var(--bg-elevated)' }}>
              <div className="section-title mb-2">Diagnostic</div>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', margin: 0, lineHeight: 1.6 }}>
                {report.diagnostic_message}
              </p>
            </div>
          )}
        </>
      )}

      {/* Running: show live stage timeline */}
      {run.status === 'running' && !report && (
        <div className="card p-3">
          <div className="section-title mb-3">Pipeline Progress</div>
          <StageTimeline currentStage={run.stage} status="running" />
        </div>
      )}
    </div>
  )
}

// ── Main page ─────────────────────────────────────────────────────────────────

export default function Reproducibility() {
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)

  const { data: runsData, refetch: refetchList } = useQuery({
    queryKey: ['are-runs'],
    queryFn: () => api.reproducibility.list(30),
    refetchInterval: (query) => {
      const runs: RunSummary[] = (query.state.data as { runs: RunSummary[] } | undefined)?.runs ?? []
      return runs.some(r => r.status === 'running') ? 3000 : false
    },
    staleTime: 2000,
  })

  const runs: RunSummary[] = (runsData as { runs: RunSummary[] } | undefined)?.runs ?? []

  const { data: selectedRun } = useQuery({
    queryKey: ['are-run', selectedRunId],
    queryFn: () => api.reproducibility.get(selectedRunId!),
    enabled: !!selectedRunId,
    refetchInterval: (query) => {
      const run = query.state.data as RunDetail | undefined
      return run?.status === 'running' ? 2000 : false
    },
    staleTime: 1500,
  })

  return (
    <div className="page-content">
      <div className="mb-4" style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <FlaskConical size={22} style={{ color: 'var(--accent)' }} />
        <div>
          <h4 className="page-title mb-0">Reproducibility</h4>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>
            Autonomous result reproduction — upload a paper and verify its claims
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', gap: 16, alignItems: 'flex-start' }}>
        {/* ── Left panel ─────────────────────────────────────────────────── */}
        <div style={{ width: 360, flexShrink: 0 }}>
          <UploadPanel onRunStarted={() => refetchList()} />

          {/* Run history */}
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <span className="section-title mb-0">History</span>
            <button
              className="btn btn-ghost btn-sm"
              onClick={() => refetchList()}
              title="Refresh"
            >
              <RefreshCw size={13} />
            </button>
          </div>

          {runs.length === 0 ? (
            <div
              className="card p-4"
              style={{ textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.84rem' }}
            >
              No runs yet. Upload a PDF to get started.
            </div>
          ) : (
            <div style={{ maxHeight: 'calc(100vh - 320px)', overflowY: 'auto' }}>
              {runs.map(run => (
                <RunCard
                  key={run.run_id}
                  run={run}
                  selected={run.run_id === selectedRunId}
                  onClick={() => setSelectedRunId(run.run_id)}
                />
              ))}
            </div>
          )}
        </div>

        {/* ── Right panel ────────────────────────────────────────────────── */}
        <div style={{ flex: 1, minWidth: 0 }}>
          {selectedRun ? (
            <ReportView run={selectedRun as RunDetail} />
          ) : (
            <div
              className="card p-5"
              style={{
                textAlign: 'center', display: 'flex', flexDirection: 'column',
                alignItems: 'center', gap: 12, minHeight: 300, justifyContent: 'center',
              }}
            >
              <FlaskConical size={40} style={{ color: 'var(--text-muted)', opacity: 0.3 }} />
              <div style={{ fontSize: '0.875rem', color: 'var(--text-muted)' }}>
                Select a run from the history to view its report
              </div>
              <div style={{ fontSize: '0.80rem', color: 'var(--text-muted)', maxWidth: 340, lineHeight: 1.6 }}>
                Upload a PDF or enter an arXiv ID to start the 10-stage autonomous reproducibility pipeline
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Spinner keyframes */}
      <style>{`@keyframes spin { from { transform: rotate(0deg) } to { transform: rotate(360deg) } }`}</style>
    </div>
  )
}
