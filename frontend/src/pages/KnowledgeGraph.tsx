import { useState, useEffect, useCallback, useRef } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  ReactFlow, Background, Controls, MiniMap,
  useNodesState, useEdgesState, MarkerType,
  type Node, type Edge, type NodeMouseHandler,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Search, Network, Trash2, Plus, RefreshCw, Loader2, X } from 'lucide-react'
import { api } from '@/api'
import KatexRenderer from '@/components/ui/KatexRenderer'

// ── Closed-vocab types ────────────────────────────────────────────────────────

type NodeType =
  | 'Axiom' | 'Theory' | 'Model' | 'Equation' | 'Concept'
  | 'Phenomenon' | 'Experiment' | 'Paper' | 'Method' | 'Constant' | 'Hypothesis'

type EdgeRelation =
  | 'derives_from' | 'requires' | 'generalizes' | 'special_case_of'
  | 'applies_to' | 'predicts' | 'measured_by' | 'supports'
  | 'contradicts' | 'analogous_to' | 'cites' | 'extends'

interface KGNode {
  id: string
  type: NodeType
  label: string
  summary: string
  domain: string
  equations: string[]
  tags: string[]
  confidence: number
  source_refs: string[]
  cluster_hint: string
}

interface KGEdge {
  id: string
  source_id: string
  target_id: string
  relation: EdgeRelation
  rationale: string
  weight: number
}

interface KGGraph {
  nodes: KGNode[]
  edges: KGEdge[]
  meta: { node_count: number; edge_count: number }
}

// ── Type palette ──────────────────────────────────────────────────────────────

const TYPE_PALETTE: Record<string, { border: string; bg: string; text: string; badge: string }> = {
  Axiom:      { border: '#d4a017', bg: 'rgba(212,160,23,0.10)',  text: '#d4a017', badge: '#d4a017' },
  Theory:     { border: '#a855f7', bg: 'rgba(168,85,247,0.10)',  text: '#a855f7', badge: '#a855f7' },
  Model:      { border: '#3b82f6', bg: 'rgba(59,130,246,0.10)', text: '#3b82f6', badge: '#3b82f6' },
  Equation:   { border: '#10b981', bg: 'rgba(16,185,129,0.10)', text: '#10b981', badge: '#10b981' },
  Concept:    { border: '#06b6d4', bg: 'rgba(6,182,212,0.10)',  text: '#06b6d4', badge: '#06b6d4' },
  Phenomenon: { border: '#f97316', bg: 'rgba(249,115,22,0.10)', text: '#f97316', badge: '#f97316' },
  Experiment: { border: '#ef4444', bg: 'rgba(239,68,68,0.10)',  text: '#ef4444', badge: '#ef4444' },
  Paper:      { border: '#6b7280', bg: 'rgba(107,114,128,0.10)',text: '#9ca3af', badge: '#6b7280' },
  Method:     { border: '#14b8a6', bg: 'rgba(20,184,166,0.10)', text: '#14b8a6', badge: '#14b8a6' },
  Constant:   { border: '#eab308', bg: 'rgba(234,179,8,0.10)',  text: '#eab308', badge: '#eab308' },
  Hypothesis: { border: '#ec4899', bg: 'rgba(236,72,153,0.10)', text: '#ec4899', badge: '#ec4899' },
}

const RELATION_COLORS: Record<string, string> = {
  derives_from:   '#3b82f6',
  requires:       '#f97316',
  generalizes:    '#a855f7',
  special_case_of:'#a855f7',
  applies_to:     '#06b6d4',
  predicts:       '#10b981',
  measured_by:    '#eab308',
  supports:       '#22c55e',
  contradicts:    '#ef4444',
  analogous_to:   '#ec4899',
  cites:          '#6b7280',
  extends:        '#14b8a6',
}

const NODE_TYPES_LIST: NodeType[] = [
  'Axiom','Theory','Model','Equation','Concept',
  'Phenomenon','Experiment','Paper','Method','Constant','Hypothesis',
]

const RELATION_LIST: EdgeRelation[] = [
  'derives_from','requires','generalizes','special_case_of',
  'applies_to','predicts','measured_by','supports',
  'contradicts','analogous_to','cites','extends',
]

// ── Layout: domain-cluster aware ──────────────────────────────────────────────
// Nodes are grouped by domain, each domain gets a cluster center arranged in a
// ring. Within each cluster, nodes fan out in a mini-spiral. This prevents the
// "one big hairball" look from a flat spiral layout.

function clusterLayout(nodes: KGNode[]): { x: number; y: number }[] {
  const groups = new Map<string, number[]>()
  nodes.forEach((n, i) => {
    const key = n.domain || n.cluster_hint || 'General'
    if (!groups.has(key)) groups.set(key, [])
    groups.get(key)!.push(i)
  })

  const positions: { x: number; y: number }[] = new Array(nodes.length)
  const groupKeys = Array.from(groups.keys())
  const numGroups = groupKeys.length
  // Scale ring radius by group count so clusters don't overlap
  const ringRadius = Math.max(280, numGroups * 95)
  const phi = (1 + Math.sqrt(5)) / 2

  groupKeys.forEach((key, gi) => {
    const indices = groups.get(key)!
    const groupAngle = (2 * Math.PI * gi) / numGroups - Math.PI / 2
    const cx = Math.cos(groupAngle) * ringRadius
    const cy = Math.sin(groupAngle) * ringRadius
    const spread = Math.max(60, Math.sqrt(indices.length) * 55)

    indices.forEach((nodeIdx, j) => {
      const r = j === 0 ? 0 : Math.sqrt(j) * spread * 0.5
      const theta = 2 * Math.PI * j / (phi * phi)
      positions[nodeIdx] = { x: cx + Math.cos(theta) * r, y: cy + Math.sin(theta) * r }
    })
  })

  return positions
}

// ── Build RF elements from KGGraph ────────────────────────────────────────────

function buildRFElements(
  kgNodes: KGNode[],
  kgEdges: KGEdge[],
  selectedId: string | null,
): { nodes: Node[]; edges: Edge[] } {
  const positions = clusterLayout(kgNodes)

  // Degree map — hub nodes get bigger
  const degreeMap = new Map<string, number>()
  kgEdges.forEach(e => {
    degreeMap.set(e.source_id, (degreeMap.get(e.source_id) ?? 0) + 1)
    degreeMap.set(e.target_id, (degreeMap.get(e.target_id) ?? 0) + 1)
  })
  const maxDeg = Math.max(...Array.from(degreeMap.values()), 1)

  // Edges connected to selected node — only these show their label
  const selectedEdgeIds = selectedId
    ? new Set(kgEdges.filter(e => e.source_id === selectedId || e.target_id === selectedId).map(e => e.id))
    : new Set<string>()

  const nodes: Node[] = kgNodes.map((n, i) => {
    const pal = TYPE_PALETTE[n.type] ?? TYPE_PALETTE.Concept
    const isSelected = n.id === selectedId
    const deg = degreeMap.get(n.id) ?? 0
    const degRatio = deg / maxDeg
    // Hub nodes are wider; low-confidence nodes are more transparent
    const minW = 70 + degRatio * 60
    const opacity = Math.max(0.45, n.confidence)
    const fontSize = isSelected ? 12 : 10 + degRatio * 2

    return {
      id: n.id,
      position: positions[i],
      data: { label: n.label, nodeType: n.type },
      style: {
        background: pal.bg,
        border: `${isSelected ? 2 : 1}px solid ${pal.border}`,
        borderRadius: n.type === 'Hypothesis' ? 14 : 6,
        borderStyle: n.type === 'Hypothesis' ? 'dashed' : 'solid',
        padding: '4px 8px',
        color: 'var(--text-primary)',
        fontSize,
        fontWeight: isSelected ? 700 : degRatio > 0.5 ? 600 : 400,
        boxShadow: isSelected ? `0 0 14px ${pal.border}66` : degRatio > 0.6 ? `0 0 6px ${pal.border}33` : 'none',
        minWidth: minW,
        maxWidth: 150,
        textAlign: 'center' as const,
        cursor: 'pointer',
        opacity,
        transition: 'border-color 150ms ease, box-shadow 150ms ease',
        userSelect: 'none' as const,
      },
    }
  })

  const nodeSet = new Set(kgNodes.map(n => n.id))

  const edges: Edge[] = kgEdges
    .filter(e => nodeSet.has(e.source_id) && nodeSet.has(e.target_id))
    .map(e => {
      const color = RELATION_COLORS[e.relation] ?? 'var(--accent)'
      const isHighlighted = selectedEdgeIds.has(e.id)
      const opacity = isHighlighted ? 0.9 : Math.max(0.12, e.weight * 0.35)
      return {
        id: e.id,
        source: e.source_id,
        target: e.target_id,
        // Labels only on highlighted edges — hiding them globally is the biggest
        // single clutter reduction possible on a dense graph
        ...(isHighlighted ? {
          label: e.relation.replace(/_/g, ' '),
          labelStyle: { fontSize: 9, fill: color, fontWeight: 700 },
          labelBgStyle: { fill: 'var(--bg-card)', fillOpacity: 0.9 },
        } : {}),
        style: {
          stroke: color,
          strokeOpacity: opacity,
          strokeWidth: isHighlighted ? Math.max(1.5, e.weight * 2) : 1,
        },
        markerEnd: { type: MarkerType.ArrowClosed, color, width: isHighlighted ? 14 : 10, height: isHighlighted ? 14 : 10 },
        animated: isHighlighted && e.relation === 'derives_from',
      }
    })

  return { nodes, edges }
}

// ── Debounce ──────────────────────────────────────────────────────────────────

function useDebounced<T>(value: T, delay: number): T {
  const [v, setV] = useState(value)
  useEffect(() => {
    const t = setTimeout(() => setV(value), delay)
    return () => clearTimeout(t)
  }, [value, delay])
  return v
}

// ── Type badge ────────────────────────────────────────────────────────────────

function TypeBadge({ type }: { type: string }) {
  const pal = TYPE_PALETTE[type] ?? TYPE_PALETTE.Concept
  return (
    <span style={{
      fontSize: '0.68rem', fontWeight: 700, letterSpacing: '0.04em',
      padding: '2px 7px', borderRadius: 4,
      background: pal.bg, color: pal.badge, border: `1px solid ${pal.border}55`,
    }}>
      {type}
    </span>
  )
}

// ── Node inspector ────────────────────────────────────────────────────────────

function NodeInspector({
  node, edges, onDelete,
}: {
  node: KGNode | null
  edges: KGEdge[]
  onDelete: (id: string) => void
}) {
  if (!node) return (
    <div style={{ padding: '16px 12px', color: 'var(--text-muted)', fontSize: '0.78rem', lineHeight: 1.6 }}>
      Click a node to inspect it. Typed nodes carry summaries, equations, confidence, and source references.
    </div>
  )

  const myEdges = edges.filter(e => e.source_id === node.id || e.target_id === node.id)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--text-primary)', lineHeight: 1.3, marginBottom: 4 }}>
            {node.label}
          </div>
          <TypeBadge type={node.type} />
        </div>
        <button
          onClick={() => onDelete(node.id)}
          style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', flexShrink: 0, padding: 2 }}
          title="Delete node"
        >
          <Trash2 size={13} />
        </button>
      </div>

      {/* Confidence */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
          <span style={{ fontSize: '0.70rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Confidence</span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-secondary)' }}>{Math.round(node.confidence * 100)}%</span>
        </div>
        <div style={{ height: 4, background: 'var(--border)', borderRadius: 2, overflow: 'hidden' }}>
          <div style={{
            width: `${node.confidence * 100}%`, height: '100%', borderRadius: 2,
            background: node.confidence >= 0.8 ? 'var(--success)' : node.confidence >= 0.5 ? 'var(--warning)' : 'var(--danger)',
          }} />
        </div>
      </div>

      {/* Summary */}
      {node.summary && (
        <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          {node.summary}
        </p>
      )}

      {/* Equations */}
      {node.equations?.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <div style={{ fontSize: '0.70rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Equations</div>
          {node.equations.map((eq, i) => (
            <div key={i} style={{ background: 'var(--bg-elevated)', borderRadius: 6, padding: '6px 10px', overflowX: 'auto' }}>
              <KatexRenderer latex={eq} displayMode />
            </div>
          ))}
        </div>
      )}

      {/* Domain + tags */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
        {node.domain && (
          <span style={{ fontSize: '0.68rem', padding: '2px 7px', borderRadius: 4, background: 'var(--bg-card)', color: 'var(--text-secondary)', border: '1px solid var(--border)' }}>
            {node.domain}
          </span>
        )}
        {node.tags?.map(t => (
          <span key={t} style={{ fontSize: '0.68rem', padding: '2px 7px', borderRadius: 4, background: 'var(--accent-dim)', color: 'var(--accent)' }}>
            {t}
          </span>
        ))}
      </div>

      {/* Edges */}
      {myEdges.length > 0 && (
        <div>
          <div style={{ fontSize: '0.70rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 6 }}>
            Relations ({myEdges.length})
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {myEdges.slice(0, 6).map(e => {
              const isOut = e.source_id === node.id
              const color = RELATION_COLORS[e.relation] ?? 'var(--accent)'
              return (
                <div key={e.id} style={{ fontSize: '0.72rem', display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span style={{ color, fontWeight: 600, fontFamily: 'monospace', flexShrink: 0 }}>
                    {isOut ? '→' : '←'}
                  </span>
                  <span style={{ color, flexShrink: 0 }}>{e.relation.replace(/_/g, ' ')}</span>
                  <span style={{ color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {isOut ? e.target_id : e.source_id}
                  </span>
                </div>
              )
            })}
            {myEdges.length > 6 && (
              <div style={{ fontSize: '0.70rem', color: 'var(--text-muted)' }}>+{myEdges.length - 6} more</div>
            )}
          </div>
        </div>
      )}

      {/* Source refs */}
      {node.source_refs?.length > 0 && (
        <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
          Sources: {node.source_refs.join(', ')}
        </div>
      )}
    </div>
  )
}

// ── Build panel ───────────────────────────────────────────────────────────────

function BuildPanel({ onBuilt }: { onBuilt: () => void }) {
  const [text, setText] = useState('')
  const [sourceRef, setSourceRef] = useState('')
  const [domain, setDomain] = useState('')

  const mutation = useMutation({
    mutationFn: () => api.kg.build(text, sourceRef || 'manual', domain),
    onSuccess: () => { setText(''); setSourceRef(''); onBuilt() },
  })

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8, padding: '12px 12px 0' }}>
      <div style={{ fontSize: '0.70rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', fontWeight: 600 }}>
        Build from text
      </div>
      <textarea
        className="form-control"
        rows={4}
        placeholder="Paste a paper abstract, derivation, or hypothesis…"
        value={text}
        onChange={e => setText(e.target.value)}
        style={{ fontSize: '0.78rem', resize: 'vertical' }}
      />
      <input
        className="form-control"
        placeholder="Source ref (DOI, paper ID…)"
        value={sourceRef}
        onChange={e => setSourceRef(e.target.value)}
        style={{ fontSize: '0.78rem' }}
      />
      <input
        className="form-control"
        placeholder="Domain (optional)"
        value={domain}
        onChange={e => setDomain(e.target.value)}
        style={{ fontSize: '0.78rem' }}
      />
      <button
        className="btn btn-primary btn-sm"
        disabled={mutation.isPending || !text.trim()}
        onClick={() => mutation.mutate()}
        style={{ width: '100%' }}
      >
        {mutation.isPending
          ? <><Loader2 size={12} style={{ marginRight: 5, animation: 'spin 1s linear infinite' }} />Building…</>
          : <><Plus size={12} style={{ marginRight: 5 }} />Build Graph</>}
      </button>
      {mutation.isError && (
        <div style={{ fontSize: '0.72rem', color: 'var(--danger)' }}>
          {(mutation.error as Error).message}
        </div>
      )}
      {mutation.isSuccess && (
        <div style={{ fontSize: '0.72rem', color: 'var(--success)' }}>
          Added {(mutation.data as { nodes_added?: number }).nodes_added ?? '?'} nodes
        </div>
      )}
    </div>
  )
}

// ── Skeleton / empty states ───────────────────────────────────────────────────

function GraphSkeleton() {
  return (
    <div style={{ position: 'absolute', inset: 0, background: 'var(--bg-base)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 10 }}>
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14 }}>
        <Network size={32} style={{ color: 'var(--text-muted)', opacity: 0.4 }} />
        <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem', margin: 0 }}>Loading knowledge graph…</p>
        <div style={{ width: 200, height: 4, borderRadius: 2, background: 'var(--border)', overflow: 'hidden' }}>
          <div style={{ width: '60%', height: '100%', background: 'var(--accent)', borderRadius: 2, animation: 'shimmer 1.5s infinite' }} />
        </div>
      </div>
    </div>
  )
}

// ── Legend ────────────────────────────────────────────────────────────────────

function Legend() {
  return (
    <div style={{
      position: 'absolute', bottom: 12, left: 12, zIndex: 5,
      background: 'var(--bg-elevated)', border: '1px solid var(--border)',
      borderRadius: 8, padding: '8px 12px', display: 'flex', flexWrap: 'wrap', gap: 6, maxWidth: 340,
    }}>
      {NODE_TYPES_LIST.map(t => {
        const pal = TYPE_PALETTE[t]
        return (
          <span key={t} style={{
            fontSize: '0.64rem', padding: '1px 6px', borderRadius: 3,
            background: pal.bg, color: pal.badge, border: `1px solid ${pal.border}55`,
            fontWeight: 600,
          }}>{t}</span>
        )
      })}
    </div>
  )
}

// ── Main page ─────────────────────────────────────────────────────────────────

export default function KnowledgeGraph() {
  const qc = useQueryClient()
  const [searchQuery, setSearchQuery]   = useState('')
  const [domainFilter, setDomainFilter] = useState('')
  const [typeFilter, setTypeFilter]     = useState('')
  const [selectedId, setSelectedId]     = useState<string | null>(null)
  const [showBuild, setShowBuild]       = useState(false)
  const [nodeLimit, setNodeLimit]       = useState(80)

  const debouncedSearch = useDebounced(searchQuery, 400)

  // ── Data — polls every 30 s so the graph stays live while the ingester runs

  const { data: graphData, isLoading, isError, isFetching } = useQuery({
    queryKey: ['kg-graph', domainFilter],
    queryFn: () => api.kg.graph(domainFilter, '', 400),
    staleTime: 20_000,
    refetchInterval: 30_000,
  })

  const { data: searchData } = useQuery({
    queryKey: ['kg-search', debouncedSearch],
    queryFn: () => api.kg.search(debouncedSearch),
    enabled: debouncedSearch.length >= 2,
    staleTime: 15_000,
  })

  const { data: statsData } = useQuery({
    queryKey: ['kg-stats'],
    queryFn: () => api.kg.stats(),
    staleTime: 60_000,
  })

  const allNodes: KGNode[] = (graphData as KGGraph | undefined)?.nodes ?? []
  const allEdges: KGEdge[] = (graphData as KGGraph | undefined)?.edges ?? []

  // Apply type filter + search, sort by confidence desc, then cap to nodeLimit.
  // Sorting ensures that if we're capping we always show the highest-quality nodes.
  const activeNodes = (() => {
    let pool = allNodes
    if (debouncedSearch && searchData) {
      const ids = new Set(((searchData as { nodes: KGNode[] }).nodes ?? []).map(n => n.id))
      pool = allNodes.filter(n => ids.has(n.id))
    }
    if (typeFilter) pool = pool.filter(n => n.type === typeFilter)
    pool = [...pool].sort((a, b) => b.confidence - a.confidence)
    if (!debouncedSearch) pool = pool.slice(0, nodeLimit)
    return pool
  })()

  const activeNodeIds = new Set(activeNodes.map(n => n.id))
  const activeEdges = allEdges.filter(e => activeNodeIds.has(e.source_id) && activeNodeIds.has(e.target_id))

  // Distinct domains from loaded nodes
  const domains = Array.from(new Set(allNodes.map(n => n.domain).filter(Boolean))).sort()

  // ── React Flow ────────────────────────────────────────────────────────────

  const [rfNodes, setRfNodes, onNodesChange] = useNodesState<Node>([])
  const [rfEdges, setRfEdges, onEdgesChange] = useEdgesState<Edge>([])

  useEffect(() => {
    const { nodes, edges } = buildRFElements(activeNodes, activeEdges, selectedId)
    setRfNodes(nodes)
    setRfEdges(edges)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeNodes.length, activeEdges.length, typeFilter, debouncedSearch, selectedId])

  const handleNodeClick: NodeMouseHandler = useCallback((_e, node) => {
    setSelectedId(prev => prev === node.id ? null : node.id)
  }, [])

  const selectedNode = activeNodes.find(n => n.id === selectedId) ?? null

  // ── Delete node ───────────────────────────────────────────────────────────

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.kg.deleteNode(id),
    onSuccess: () => {
      setSelectedId(null)
      qc.invalidateQueries({ queryKey: ['kg-graph'] })
      qc.invalidateQueries({ queryKey: ['kg-stats'] })
    },
  })

  const seedMutation = useMutation({
    mutationFn: () => api.kg.seed(),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['kg-graph'] })
      qc.invalidateQueries({ queryKey: ['kg-stats'] })
    },
  })

  // ── Render ────────────────────────────────────────────────────────────────

  const stats = statsData as { node_count?: number; edge_count?: number } | undefined

  return (
    <div style={{ display: 'flex', gap: 0, height: 'calc(100vh - var(--topbar-h))', overflow: 'hidden' }}>
      {/* ── Left panel ─────────────────────────────────────────────────────── */}
      <div style={{
        width: 272, flexShrink: 0, borderRight: '1px solid var(--border)',
        display: 'flex', flexDirection: 'column', overflow: 'hidden',
      }}>
        {/* Search + filters */}
        <div style={{ padding: '12px 12px 0', display: 'flex', flexDirection: 'column', gap: 8 }}>
          {/* Search */}
          <div style={{ position: 'relative' }}>
            <Search size={12} style={{ position: 'absolute', left: 8, top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
            <input className="form-control" value={searchQuery} onChange={e => setSearchQuery(e.target.value)}
              placeholder="Search nodes…" style={{ paddingLeft: 26, fontSize: '0.80rem' }} />
            {searchQuery && (
              <button onClick={() => setSearchQuery('')} style={{ position: 'absolute', right: 8, top: '50%', transform: 'translateY(-50%)', background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', padding: 0 }}>
                <X size={12} />
              </button>
            )}
          </div>

          {/* Domain filter */}
          <select className="form-select" value={domainFilter} onChange={e => setDomainFilter(e.target.value)} style={{ fontSize: '0.80rem' }}>
            <option value="">All domains</option>
            {domains.map(d => <option key={d} value={d}>{d}</option>)}
          </select>

          {/* Type filter */}
          <select className="form-select" value={typeFilter} onChange={e => setTypeFilter(e.target.value)} style={{ fontSize: '0.80rem' }}>
            <option value="">All types</option>
            {NODE_TYPES_LIST.map(t => <option key={t} value={t}>{t}</option>)}
          </select>

          {/* Stats bar */}
          <div style={{ display: 'flex', gap: 8 }}>
            {[
              { label: 'Nodes', value: stats?.node_count ?? activeNodes.length },
              { label: 'Edges', value: stats?.edge_count ?? activeEdges.length },
            ].map(s => (
              <div key={s.label} style={{ flex: 1, background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 6, padding: '5px 8px', textAlign: 'center' }}>
                <div style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)' }}>{s.value}</div>
                <div style={{ fontSize: '0.64rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>{s.label}</div>
              </div>
            ))}
            <button className="btn btn-ghost btn-sm" onClick={() => qc.invalidateQueries({ queryKey: ['kg-graph'] })} title="Refresh" style={{ flexShrink: 0 }}>
              <RefreshCw size={13} />
            </button>
          </div>

          {/* Live indicator */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{
              width: 7, height: 7, borderRadius: '50%', flexShrink: 0,
              background: isFetching ? '#f59e0b' : '#10b981',
              boxShadow: isFetching ? '0 0 6px #f59e0b' : '0 0 6px #10b981',
              animation: 'pulse 2s ease-in-out infinite',
            }} />
            <span style={{ fontSize: '0.70rem', color: 'var(--text-muted)' }}>
              {isFetching ? 'Syncing with ingester…' : 'Live · refreshes every 30s'}
            </span>
          </div>

          {/* Node limit slider */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3 }}>
              <span style={{ fontSize: '0.70rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Visible nodes
              </span>
              <span style={{ fontSize: '0.70rem', color: 'var(--text-secondary)', fontWeight: 600 }}>
                {Math.min(nodeLimit, allNodes.length)} / {allNodes.length}
              </span>
            </div>
            <input
              type="range" min={20} max={400} step={20}
              value={nodeLimit}
              onChange={e => setNodeLimit(Number(e.target.value))}
              style={{ width: '100%', accentColor: 'var(--accent)' }}
            />
          </div>

          {/* Build toggle */}
          <button
            className={`btn btn-sm ${showBuild ? 'btn-primary' : 'btn-ghost'}`}
            onClick={() => setShowBuild(v => !v)}
            style={{ width: '100%', justifyContent: 'center' }}
          >
            <Plus size={12} style={{ marginRight: 5 }} />
            {showBuild ? 'Cancel' : 'Build from text'}
          </button>
        </div>

        {/* Build panel or inspector */}
        <div style={{ flex: 1, overflowY: 'auto', padding: '0 0 12px' }}>
          {showBuild
            ? <BuildPanel onBuilt={() => { setShowBuild(false); qc.invalidateQueries({ queryKey: ['kg-graph'] }) }} />
            : <div style={{ padding: '0 12px' }}>
                <div style={{ height: 12 }} />
                <NodeInspector
                  node={selectedNode}
                  edges={activeEdges}
                  onDelete={id => { if (confirm('Delete this node and all its edges?')) deleteMutation.mutate(id) }}
                />
              </div>
          }
        </div>
      </div>

      {/* ── Right: React Flow canvas ──────────────────────────────────────── */}
      <div style={{ flex: 1, position: 'relative' }}>
        {isLoading && <GraphSkeleton />}

        {isError && (
          <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--bg-base)', zIndex: 10 }}>
            <div className="card" style={{ padding: '24px 32px', textAlign: 'center', color: 'var(--danger)', display: 'flex', flexDirection: 'column', gap: 8, alignItems: 'center' }}>
              <Network size={28} style={{ opacity: 0.6 }} />
              <p style={{ margin: 0, fontWeight: 600 }}>Failed to load graph</p>
              <p style={{ margin: 0, fontSize: '0.8rem', color: 'var(--text-muted)' }}>Check that the backend is running.</p>
            </div>
          </div>
        )}

        {!isLoading && !isError && activeNodes.length === 0 && (
          <div style={{ position: 'absolute', inset: 0, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14, color: 'var(--text-muted)', textAlign: 'center', maxWidth: 340 }}>
              <Network size={40} style={{ opacity: 0.25 }} />
              <p style={{ margin: 0, fontSize: '0.84rem', fontWeight: 600, color: 'var(--text-secondary)' }}>No nodes yet.</p>
              <p style={{ margin: 0, fontSize: '0.78rem', lineHeight: 1.6 }}>
                Seed canonical physics laws and equations, or use "Build from text" to extract nodes from a paper abstract.
              </p>
              <button
                className="btn btn-primary btn-sm"
                onClick={() => seedMutation.mutate()}
                disabled={seedMutation.isPending}
                style={{ pointerEvents: 'auto' }}
              >
                {seedMutation.isPending
                  ? <><Loader2 size={12} style={{ marginRight: 5, animation: 'spin 1s linear infinite' }} />Seeding…</>
                  : <><Plus size={12} style={{ marginRight: 5 }} />Seed canonical physics facts</>}
              </button>
              {seedMutation.isSuccess && (
                <span style={{ fontSize: '0.72rem', color: 'var(--success)' }}>
                  Seeded {(seedMutation.data as { seeded_nodes?: number }).seeded_nodes ?? '?'} nodes
                </span>
              )}
            </div>
          </div>
        )}

        <ReactFlow
          nodes={rfNodes} edges={rfEdges}
          onNodesChange={onNodesChange} onEdgesChange={onEdgesChange}
          onNodeClick={handleNodeClick}
          fitView minZoom={0.1} maxZoom={2.5}
          style={{ background: 'var(--bg-base)' }}
          proOptions={{ hideAttribution: false }}
        >
          <Background color="var(--border)" gap={24} size={1} />
          <Controls style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)' }} />
          <MiniMap nodeColor={node => {
            const kgNode = activeNodes.find(n => n.id === node.id)
            return kgNode ? (TYPE_PALETTE[kgNode.type]?.border ?? 'var(--accent)') : 'var(--accent-dim)'
          }} maskColor="rgba(0,0,0,0.55)" style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)' }} />
        </ReactFlow>

        <Legend />
      </div>

      <style>{`
        @keyframes spin  { from { transform:rotate(0deg) } to { transform:rotate(360deg) } }
        @keyframes pulse { 0%,100% { opacity:1 } 50% { opacity:0.4 } }
      `}</style>
    </div>
  )
}
