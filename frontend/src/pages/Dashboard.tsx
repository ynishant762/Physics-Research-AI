import { useEffect, useRef, useCallback } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  Activity, Cpu, Database, HardDrive, CheckCircle2, XCircle, AlertCircle,
  Clock, RefreshCw, type LucideIcon,
} from 'lucide-react'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid,
} from 'recharts'
import { api } from '@/api'

// ── Types ──────────────────────────────────────────────────────────────────────

interface AgentRow {
  name: string
  state: string
  requests_processed: number
  success_rate: number
  avg_latency_ms: number
  health_score: number
}

interface IngesterPhase {
  name: string
  last_run_at: string | null
  next_run_eta: string | null
  status?: string
}

interface LogLine {
  level: string
  message: string
  timestamp: string
}

// ── Helpers ────────────────────────────────────────────────────────────────────

function fmtUptime(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`
  const h = Math.floor(seconds / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  return `${h}h ${m}m`
}

function fmtRelTime(iso: string | null): string {
  if (!iso) return '—'
  const diff = Date.now() - new Date(iso).getTime()
  const mins = Math.round(diff / 60_000)
  if (mins < 1) return 'just now'
  if (mins < 60) return `${mins}m ago`
  return `${Math.floor(mins / 60)}h ago`
}

function fmtEta(iso: string | null): string {
  if (!iso) return '—'
  const diff = new Date(iso).getTime() - Date.now()
  if (diff <= 0) return 'soon'
  const mins = Math.round(diff / 60_000)
  if (mins < 60) return `in ${mins}m`
  return `in ${Math.floor(mins / 60)}h`
}

// ── Sub-components ─────────────────────────────────────────────────────────────

interface MetricCardProps {
  label: string
  value: string | null | undefined
  sub?: string
  icon: LucideIcon
  loading?: boolean
}

function MetricCard({ label, value, sub, icon: Icon, loading }: MetricCardProps) {
  return (
    <div className="col-md-3">
      <div className="metric-card">
        <div className="metric-label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Icon size={13} color="var(--text-muted)" />
          {label}
        </div>
        {loading ? (
          <div className="skeleton" style={{ height: 36, marginTop: 6 }} />
        ) : (
          <div className="metric-value">{value ?? '—'}</div>
        )}
        {sub && <div className="metric-sub">{sub}</div>}
      </div>
    </div>
  )
}

function StateBadge({ state }: { state: string }) {
  let cls = 'badge badge-muted'
  if (state === 'running') cls = 'badge badge-accent'
  else if (state === 'error') cls = 'badge badge-danger'
  return <span className={cls} style={{ textTransform: 'capitalize' }}>{state}</span>
}

function SuccessBar({ rate }: { rate: number }) {
  const pct = Math.round(rate * 100)
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
      <div
        style={{
          flex: 1,
          height: 4,
          background: 'var(--bg-base)',
          borderRadius: 2,
          overflow: 'hidden',
        }}
      >
        <div
          style={{
            width: `${pct}%`,
            height: '100%',
            background: 'var(--accent)',
            borderRadius: 2,
          }}
        />
      </div>
      <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', minWidth: 36, textAlign: 'right' }}>
        {pct}%
      </span>
    </div>
  )
}

function LogLevelColor(level: string): string {
  switch (level?.toUpperCase()) {
    case 'DEBUG':   return 'var(--text-muted)'
    case 'INFO':    return 'var(--text-secondary)'
    case 'WARNING': return 'var(--warning)'
    case 'ERROR':   return 'var(--danger)'
    default:        return 'var(--text-secondary)'
  }
}

interface SloIndicatorProps {
  overall?: string
  met?: number
  total?: number
  loading?: boolean
}

function SloIndicator({ overall, met, total, loading }: SloIndicatorProps) {
  let pillColor = 'var(--success)'
  let pillBg    = 'rgba(63,185,80,0.15)'

  if (overall === 'AMBER') { pillColor = 'var(--warning)'; pillBg = 'rgba(210,153,34,0.15)' }
  if (overall === 'RED')   { pillColor = 'var(--danger)';  pillBg = 'rgba(248,81,73,0.15)'  }

  if (loading) return <div className="skeleton" style={{ height: 28, width: 180 }} />

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
      <span
        style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 6,
          background: pillBg,
          color: pillColor,
          borderRadius: 99,
          padding: '4px 12px',
          fontSize: '0.78rem',
          fontWeight: 600,
        }}
      >
        {overall === 'GREEN'  && <CheckCircle2 size={13} />}
        {overall === 'AMBER'  && <AlertCircle  size={13} />}
        {overall === 'RED'    && <XCircle      size={13} />}
        {overall ?? 'UNKNOWN'}
      </span>
      {met !== undefined && total !== undefined && (
        <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
          {met} of {total} SLOs met
        </span>
      )}
    </div>
  )
}

// ── Custom Recharts tooltip ────────────────────────────────────────────────────

function CustomTooltip({ active, payload, label }: {
  active?: boolean
  payload?: Array<{ value: number }>
  label?: string
}) {
  if (!active || !payload?.length) return null
  return (
    <div
      style={{
        background: 'var(--bg-elevated)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-sm)',
        padding: '8px 12px',
        fontSize: '0.8rem',
        color: 'var(--text-primary)',
      }}
    >
      <div style={{ color: 'var(--text-muted)', marginBottom: 2 }}>{label}</div>
      <div style={{ color: 'var(--accent)', fontWeight: 600 }}>
        {Math.round(payload[0].value * 100)}%
      </div>
    </div>
  )
}

// ── Main Dashboard ─────────────────────────────────────────────────────────────

const REFRESH_MS = 30_000

export default function Dashboard() {
  // ── Data queries ─────────────────────────────────────────────────────────────
  const overviewQ = useQuery({
    queryKey: ['dashboard', 'overview'],
    queryFn: api.dashboard.overview,
    refetchInterval: REFRESH_MS,
    retry: 1,
  })

  const agentsQ = useQuery({
    queryKey: ['dashboard', 'agents'],
    queryFn: api.dashboard.agents,
    refetchInterval: REFRESH_MS,
    retry: 1,
  })

  const sloQ = useQuery({
    queryKey: ['observability', 'slo'],
    queryFn: api.observability.slo,
    refetchInterval: REFRESH_MS,
    retry: 1,
  })

  const ingesterQ = useQuery({
    queryKey: ['ingester', 'status'],
    queryFn: api.ingester.status,
    refetchInterval: REFRESH_MS,
    retry: 1,
  })

  const logsQ = useQuery({
    queryKey: ['dashboard', 'logs'],
    queryFn: () => api.dashboard.logs(20),
    refetchInterval: REFRESH_MS,
    retry: 1,
  })

  // ── Manual refresh ────────────────────────────────────────────────────────────
  const refetchAll = useCallback(() => {
    overviewQ.refetch()
    agentsQ.refetch()
    sloQ.refetch()
    ingesterQ.refetch()
    logsQ.refetch()
  }, [overviewQ, agentsQ, sloQ, ingesterQ, logsQ])

  // Fallback interval in case queryFn refetchInterval is insufficient
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  useEffect(() => {
    intervalRef.current = setInterval(refetchAll, REFRESH_MS)
    return () => { if (intervalRef.current) clearInterval(intervalRef.current) }
  }, [refetchAll])

  // ── Derived values ────────────────────────────────────────────────────────────
  const overview    = overviewQ.data
  const agents: AgentRow[] = agentsQ.data?.agents ?? []
  const slo         = sloQ.data
  const ingester    = ingesterQ.data
  const logs: LogLine[]     = (logsQ.data as { logs?: LogLine[] } | undefined)?.logs ?? []

  const phases: IngesterPhase[] = Array.isArray(ingester?.phases)
    ? ingester.phases
    : Object.entries(ingester?.phases ?? {}).map(([name, val]) => ({
        name,
        ...(val as object),
      }))

  const chartData = agents.map((a) => ({
    name: a.name.replace(/[Aa]gent$/, '').trim(),
    rate: a.success_rate,
  }))

  const cacheHitRate = (() => {
    const cache = overview?.cache as Record<string, unknown> | undefined
    if (!cache) return null
    const hr = cache['hit_rate'] ?? cache['hit_ratio'] ?? cache['cache_hit_rate']
    if (hr == null) return null
    return `${(Number(hr) * 100).toFixed(1)}%`
  })()

  const uptimeStr = overview ? fmtUptime(overview.uptime_seconds) : null

  // ── Render ────────────────────────────────────────────────────────────────────
  return (
    <div>
      {/* ── Header ────────────────────────────────────────────────────────────── */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: 20,
        }}
      >
        <div>
          <p className="page-title">System Dashboard</p>
          <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-muted)' }}>
            Real-time health &amp; metrics — auto-refresh every 30s
          </p>
        </div>
        <button
          className="btn btn-ghost btn-sm"
          onClick={refetchAll}
          disabled={overviewQ.isFetching}
          style={{ display: 'flex', alignItems: 'center', gap: 6 }}
        >
          <RefreshCw
            size={13}
            style={overviewQ.isFetching ? { animation: 'spin 600ms linear infinite' } : undefined}
          />
          Refresh
        </button>
      </div>

      {/* ── Metric cards ──────────────────────────────────────────────────────── */}
      <div className="row g-3">
        <MetricCard
          label="Uptime"
          value={uptimeStr}
          icon={Clock}
          loading={overviewQ.isLoading}
          sub={overview?.status ?? undefined}
        />
        <MetricCard
          label="CPU"
          value={overview ? `${(overview.cpu_percent ?? 0).toFixed(1)}%` : null}
          icon={Cpu}
          loading={overviewQ.isLoading}
        />
        <MetricCard
          label="RAM Used"
          value={overview ? `${(overview.ram_used_gb ?? 0).toFixed(1)} GB` : null}
          icon={HardDrive}
          loading={overviewQ.isLoading}
        />
        <MetricCard
          label="Cache Hit Rate"
          value={cacheHitRate ?? '—'}
          icon={Database}
          loading={overviewQ.isLoading}
        />
      </div>

      {/* ── Agent health table ─────────────────────────────────────────────────── */}
      <div className="card mt-4">
        <div style={{ padding: '16px 20px' }}>
          <div
            className="section-title"
            style={{ display: 'flex', alignItems: 'center', gap: 6 }}
          >
            <Activity size={13} />
            Agent Health
          </div>

          {agentsQ.isLoading ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {[...Array(4)].map((_, i) => (
                <div key={i} className="skeleton" style={{ height: 36 }} />
              ))}
            </div>
          ) : agentsQ.isError ? (
            <p style={{ color: 'var(--danger)', fontSize: '0.84rem' }}>
              Failed to load agent data.
            </p>
          ) : agents.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>No agents registered.</p>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table
                className="table table-sm"
                style={{
                  color: 'var(--text-primary)',
                  borderColor: 'var(--border)',
                  marginBottom: 0,
                }}
              >
                <thead>
                  <tr style={{ borderColor: 'var(--border)' }}>
                    {['Agent', 'State', 'Success Rate', 'Avg Latency', 'Health Score'].map((h) => (
                      <th
                        key={h}
                        style={{
                          color: 'var(--text-muted)',
                          fontWeight: 600,
                          fontSize: '0.72rem',
                          textTransform: 'uppercase',
                          letterSpacing: '0.05em',
                          borderColor: 'var(--border)',
                          background: 'transparent',
                        }}
                      >
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {agents.map((agent) => (
                    <tr key={agent.name} style={{ borderColor: 'var(--border)' }}>
                      <td style={{ fontWeight: 500, fontSize: '0.84rem', borderColor: 'var(--border)' }}>
                        {agent.name}
                      </td>
                      <td style={{ borderColor: 'var(--border)' }}>
                        <StateBadge state={agent.state} />
                      </td>
                      <td style={{ minWidth: 160, borderColor: 'var(--border)' }}>
                        <SuccessBar rate={agent.success_rate} />
                      </td>
                      <td
                        style={{
                          fontFamily: 'JetBrains Mono, monospace',
                          fontSize: '0.8rem',
                          color: 'var(--text-secondary)',
                          borderColor: 'var(--border)',
                        }}
                      >
                        {agent.avg_latency_ms != null ? `${agent.avg_latency_ms.toFixed(0)} ms` : '—'}
                      </td>
                      <td
                        style={{
                          fontFamily: 'JetBrains Mono, monospace',
                          fontSize: '0.8rem',
                          color:
                            agent.health_score >= 0.8
                              ? 'var(--success)'
                              : agent.health_score >= 0.5
                              ? 'var(--warning)'
                              : 'var(--danger)',
                          borderColor: 'var(--border)',
                        }}
                      >
                        {((agent.health_score ?? 0) * 100).toFixed(0)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* ── Agent success rate chart ───────────────────────────────────────────── */}
      {chartData.length > 0 && (
        <div className="card mt-4">
          <div style={{ padding: '16px 20px' }}>
            <div className="section-title">Agent Success Rates</div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={chartData} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--border)"
                  vertical={false}
                />
                <XAxis
                  dataKey="name"
                  tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
                  axisLine={{ stroke: 'var(--border)' }}
                  tickLine={false}
                />
                <YAxis
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: 'var(--text-muted)', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  domain={[0, 1]}
                />
                <Tooltip content={<CustomTooltip />} cursor={{ fill: 'var(--bg-card-hover)' }} />
                <Bar dataKey="rate" fill="var(--accent)" radius={[4, 4, 0, 0]} maxBarSize={40} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* ── SLO Status ────────────────────────────────────────────────────────── */}
      <div className="card mt-4">
        <div style={{ padding: '16px 20px' }}>
          <div className="section-title">SLO Status</div>
          <SloIndicator
            overall={slo?.overall}
            met={slo?.slos_met}
            total={(slo?.slos_met ?? 0) + (slo?.slos_violated ?? 0)}
            loading={sloQ.isLoading}
          />
          {sloQ.isError && (
            <p style={{ color: 'var(--danger)', fontSize: '0.82rem', marginTop: 8, marginBottom: 0 }}>
              Could not load SLO data.
            </p>
          )}
        </div>
      </div>

      {/* ── Ingester phases ───────────────────────────────────────────────────── */}
      <div className="card mt-4">
        <div style={{ padding: '16px 20px' }}>
          <div className="section-title">Knowledge Ingester Phases</div>
          {ingesterQ.isLoading ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {[...Array(4)].map((_, i) => (
                <div key={i} className="skeleton" style={{ height: 32 }} />
              ))}
            </div>
          ) : ingesterQ.isError ? (
            <p style={{ color: 'var(--danger)', fontSize: '0.84rem' }}>Failed to load ingester status.</p>
          ) : phases.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>No phases configured.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 0 }}>
              {phases.map((phase, idx) => (
                <div
                  key={phase.name ?? idx}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '10px 0',
                    borderBottom: idx < phases.length - 1 ? '1px solid var(--border)' : 'none',
                    gap: 12,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <div
                      className="status-dot"
                      style={{
                        background:
                          phase.status === 'running'
                            ? 'var(--accent)'
                            : phase.status === 'error'
                            ? 'var(--danger)'
                            : 'var(--success)',
                      }}
                    />
                    <span style={{ fontSize: '0.84rem', color: 'var(--text-primary)', fontWeight: 500, textTransform: 'capitalize' }}>
                      {String(phase.name ?? '').replace(/_/g, ' ')}
                    </span>
                  </div>
                  <div style={{ display: 'flex', gap: 20, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    <span>Last: {fmtRelTime(phase.last_run_at)}</span>
                    <span>Next: {fmtEta(phase.next_run_eta)}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* ── Recent Logs ───────────────────────────────────────────────────────── */}
      <div className="card mt-4" style={{ marginBottom: 24 }}>
        <div style={{ padding: '16px 20px' }}>
          <div className="section-title" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            Recent Logs
            {logsQ.isFetching && (
              <div className="pai-spinner" style={{ width: 12, height: 12, borderWidth: 1.5 }} />
            )}
          </div>
          {logsQ.isLoading ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {[...Array(6)].map((_, i) => (
                <div key={i} className="skeleton" style={{ height: 20 }} />
              ))}
            </div>
          ) : logsQ.isError ? (
            <p style={{ color: 'var(--danger)', fontSize: '0.84rem' }}>Failed to load logs.</p>
          ) : logs.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem' }}>No recent logs.</p>
          ) : (
            <div
              style={{
                background: 'var(--bg-input)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                maxHeight: 320,
                overflowY: 'auto',
                fontFamily: 'JetBrains Mono, monospace',
                fontSize: '0.78rem',
              }}
            >
              {logs.slice(0, 20).map((log, i) => (
                <div
                  key={i}
                  style={{
                    display: 'flex',
                    gap: 12,
                    padding: '5px 14px',
                    borderBottom: i < logs.length - 1 ? '1px solid var(--border)' : 'none',
                    lineHeight: 1.5,
                  }}
                >
                  <span style={{ color: 'var(--text-muted)', flexShrink: 0, fontSize: '0.72rem' }}>
                    {log.timestamp ? new Date(log.timestamp).toLocaleTimeString() : ''}
                  </span>
                  <span
                    style={{
                      flexShrink: 0,
                      fontWeight: 600,
                      fontSize: '0.72rem',
                      color: LogLevelColor(log.level),
                      minWidth: 52,
                    }}
                  >
                    [{(log.level ?? 'INFO').toUpperCase()}]
                  </span>
                  <span style={{ color: LogLevelColor(log.level), wordBreak: 'break-all' }}>
                    {log.message}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
