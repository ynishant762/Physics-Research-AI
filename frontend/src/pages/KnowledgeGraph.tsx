import { useState, useEffect, useCallback, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  useNodesState,
  useEdgesState,
  type Node,
  type Edge,
  type NodeMouseHandler,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Search, Network } from 'lucide-react'
import { api } from '@/api'
import type { Concept } from '@/types'

// ── Layout helpers ────────────────────────────────────────────────────────────

/** Arrange N nodes on a spiral / sunflower pattern to avoid overlapping. */
function spiralLayout(count: number, spreadX = 280, spreadY = 180): { x: number; y: number }[] {
  const positions: { x: number; y: number }[] = []
  const phi = (1 + Math.sqrt(5)) / 2  // golden ratio
  for (let i = 0; i < count; i++) {
    const r     = Math.sqrt(i + 1) * Math.max(spreadX, spreadY) * 0.38
    const theta = 2 * Math.PI * i / (phi * phi)
    positions.push({ x: Math.cos(theta) * r, y: Math.sin(theta) * r })
  }
  return positions
}

// ── Node style builders ───────────────────────────────────────────────────────

function nodeStyle(selected: boolean): React.CSSProperties {
  return {
    background:  'var(--bg-card)',
    border:      selected ? '1.5px solid var(--accent)' : '1px solid var(--border)',
    borderRadius: 8,
    padding:     '8px 12px',
    color:       'var(--text-primary)',
    fontSize:    11,
    boxShadow:   selected ? '0 0 10px var(--accent-glow)' : 'none',
    cursor:      'pointer',
    transition:  'border-color 150ms ease, box-shadow 150ms ease',
    minWidth:    80,
    textAlign:   'center' as const,
    userSelect:  'none' as const,
  }
}

const DEFAULT_EDGE_STYLE: React.CSSProperties = {
  stroke:        'var(--accent)',
  strokeOpacity: 0.3,
  strokeWidth:   1,
}

// ── Domain badge ──────────────────────────────────────────────────────────────

const DOMAIN_COLORS: Record<string, { bg: string; text: string }> = {
  mechanics:       { bg: 'rgba(88,166,255,0.12)',  text: '#58a6ff' },
  quantum:         { bg: 'rgba(168,85,247,0.12)',  text: '#a855f7' },
  electromagnetism:{ bg: 'rgba(0,230,118,0.12)',   text: '#00e676' },
  thermodynamics:  { bg: 'rgba(255,107,107,0.12)', text: '#ff6b6b' },
  relativity:      { bg: 'rgba(210,153,34,0.12)',  text: '#d29922' },
  optics:          { bg: 'rgba(63,185,80,0.12)',   text: '#3fb950' },
}

function domainColor(domain: string) {
  const lower = domain.toLowerCase()
  for (const [key, val] of Object.entries(DOMAIN_COLORS)) {
    if (lower.includes(key)) return val
  }
  return { bg: 'var(--accent-dim)', text: 'var(--accent)' }
}

function DomainBadge({ domain }: { domain: string }) {
  const { bg, text } = domainColor(domain)
  return (
    <span
      style={{
        fontSize: '0.68rem',
        fontWeight: 500,
        background: bg,
        color: text,
        borderRadius: 'var(--radius-sm)',
        padding: '2px 7px',
        display: 'inline-block',
      }}
    >
      {domain}
    </span>
  )
}

// ── Concept inspector ─────────────────────────────────────────────────────────

interface InspectorProps {
  concept: Concept | null
  relCount: number
}

function ConceptInspector({ concept, relCount }: InspectorProps) {
  if (!concept) return null
  return (
    <div
      className="card"
      style={{ padding: '14px 16px', marginTop: 12, flexShrink: 0, display: 'flex', flexDirection: 'column', gap: 8 }}
    >
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
        <p
          style={{
            margin: 0,
            fontSize: '0.92rem',
            fontWeight: 700,
            color: 'var(--text-primary)',
            lineHeight: 1.3,
            flex: 1,
          }}
        >
          {concept.name}
        </p>
        <DomainBadge domain={concept.domain} />
      </div>

      {concept.description && (
        <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
          {concept.description}
        </p>
      )}

      <p style={{ margin: 0, fontSize: '0.72rem', color: 'var(--text-muted)' }}>
        {relCount} relation{relCount !== 1 ? 's' : ''}
      </p>
    </div>
  )
}

// ── Skeleton ──────────────────────────────────────────────────────────────────

function GraphSkeleton() {
  return (
    <div
      style={{
        position: 'absolute',
        inset: 0,
        background: 'var(--bg-base)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 10,
        borderRadius: 'var(--radius)',
      }}
    >
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14 }}>
        <Network size={32} style={{ color: 'var(--text-muted)', opacity: 0.4 }} />
        <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem', margin: 0 }}>
          Loading knowledge graph…
        </p>
        <div
          style={{
            width: 200,
            height: 4,
            borderRadius: 2,
            background: 'var(--border)',
            overflow: 'hidden',
          }}
        >
          <div
            style={{
              width: '60%',
              height: '100%',
              background: 'var(--accent)',
              borderRadius: 2,
              animation: 'shimmer 1.5s infinite',
            }}
          />
        </div>
      </div>
    </div>
  )
}

// ── Debounce hook ─────────────────────────────────────────────────────────────

function useDebounced<T>(value: T, delay: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay)
    return () => clearTimeout(timer)
  }, [value, delay])
  return debounced
}

// ── Build graph elements from concepts ────────────────────────────────────────

function buildGraph(concepts: Concept[], selectedId: string | null): { nodes: Node[]; edges: Edge[] } {
  const positions = spiralLayout(concepts.length)

  const nodes: Node[] = concepts.map((c, i) => ({
    id:       c.name,
    position: positions[i],
    data:     { label: c.name },
    style:    nodeStyle(c.name === selectedId),
  }))

  // Build edges from shared domain pairs (rough relation approximation)
  const edges: Edge[] = []
  const seen = new Set<string>()

  for (let i = 0; i < concepts.length; i++) {
    for (let j = i + 1; j < concepts.length; j++) {
      if (concepts[i].domain === concepts[j].domain) {
        const edgeId = `${concepts[i].name}__${concepts[j].name}`
        if (!seen.has(edgeId) && edges.length < 200) {
          seen.add(edgeId)
          edges.push({
            id:     edgeId,
            source: concepts[i].name,
            target: concepts[j].name,
            style:  DEFAULT_EDGE_STYLE,
            animated: false,
          })
        }
      }
    }
  }

  return { nodes, edges }
}

// ── Main Page ─────────────────────────────────────────────────────────────────

export default function KnowledgeGraph() {
  const [searchQuery,  setSearchQuery]  = useState('')
  const [domainFilter, setDomainFilter] = useState<string>('all')
  const [selectedName, setSelectedName] = useState<string | null>(null)

  const debouncedSearch = useDebounced(searchQuery, 500)

  // ── Data ──────────────────────────────────────────────────────────────────

  const { data: allData, isLoading, isError } = useQuery({
    queryKey: ['concepts-all'],
    queryFn:  () => api.discovery.concepts(undefined, 80),
    staleTime: 120_000,
  })

  const { data: searchData } = useQuery({
    queryKey: ['concepts-search', debouncedSearch],
    queryFn:  () => api.discovery.searchConcepts(debouncedSearch, 30),
    enabled:  debouncedSearch.length > 0,
    staleTime: 30_000,
  })

  const allConcepts: Concept[] = allData?.concepts ?? []

  // Derive domain list from all concepts
  const domains = Array.from(new Set(allConcepts.map((c) => c.domain))).sort()

  // Concepts to show: if search active, use search results; else filter by domain
  const activeConcepts: Concept[] = (() => {
    if (debouncedSearch && searchData) {
      const results: Concept[] = searchData.concepts ?? searchData ?? []
      return results
    }
    if (domainFilter !== 'all') {
      return allConcepts.filter((c) => c.domain === domainFilter)
    }
    return allConcepts
  })()

  // ── React Flow state ──────────────────────────────────────────────────────

  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])

  // Rebuild graph when concepts or selection changes
  useEffect(() => {
    if (activeConcepts.length === 0) return
    const { nodes: newNodes, edges: newEdges } = buildGraph(activeConcepts, selectedName)
    setNodes(newNodes)
    setEdges(newEdges)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeConcepts.length, domainFilter, debouncedSearch, selectedName])

  // Update selected node style without full rebuild
  useEffect(() => {
    setNodes((prev) =>
      prev.map((n) => ({
        ...n,
        style: nodeStyle(n.id === selectedName),
      })),
    )
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedName])

  // ── Handlers ──────────────────────────────────────────────────────────────

  const handleNodeClick: NodeMouseHandler = useCallback((_event, node) => {
    setSelectedName((prev) => (prev === node.id ? null : node.id))
  }, [])

  const selectedConcept = activeConcepts.find((c) => c.name === selectedName) ?? null

  // Count relations for selected concept
  const relCount = edges.filter(
    (e) => e.source === selectedName || e.target === selectedName,
  ).length

  // ── Render ────────────────────────────────────────────────────────────────

  return (
    <div
      style={{
        display: 'flex',
        gap: 0,
        height: 'calc(100vh - var(--topbar-h))',
        overflow: 'hidden',
      }}
    >
      {/* ── Left panel ───────────────────────────────────────────────────── */}
      <div
        style={{
          width: 260,
          flexShrink: 0,
          borderRight: '1px solid var(--border)',
          padding: '16px 14px',
          display: 'flex',
          flexDirection: 'column',
          gap: 12,
          overflowY: 'auto',
        }}
      >
        {/* Search */}
        <div style={{ position: 'relative' }}>
          <Search
            size={13}
            style={{
              position: 'absolute',
              left: 9,
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--text-muted)',
            }}
          />
          <input
            className="form-control"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search concepts…"
            style={{ paddingLeft: 28, fontSize: '0.82rem' }}
          />
        </div>

        {/* Domain filter */}
        <select
          className="form-select"
          value={domainFilter}
          onChange={(e) => {
            setDomainFilter(e.target.value)
            setSearchQuery('')
          }}
          style={{ fontSize: '0.82rem' }}
        >
          <option value="all">All domains</option>
          {domains.map((d) => (
            <option key={d} value={d}>{d}</option>
          ))}
        </select>

        {/* Node count badge */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '6px 10px',
            background: 'var(--bg-card)',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Visible nodes</span>
          <span className="badge badge-accent">{activeConcepts.length}</span>
        </div>

        {/* Concept inspector */}
        <ConceptInspector concept={selectedConcept} relCount={relCount} />

        {!selectedName && (
          <p style={{ margin: 0, fontSize: '0.75rem', color: 'var(--text-muted)', lineHeight: 1.5 }}>
            Click a node in the graph to inspect it.
          </p>
        )}
      </div>

      {/* ── Right: React Flow canvas ──────────────────────────────────────── */}
      <div style={{ flex: 1, position: 'relative' }}>
        {isLoading && <GraphSkeleton />}

        {isError && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: 'var(--bg-base)',
              zIndex: 10,
            }}
          >
            <div
              className="card"
              style={{
                padding: '24px 32px',
                textAlign: 'center',
                color: 'var(--danger)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
                alignItems: 'center',
              }}
            >
              <Network size={28} style={{ opacity: 0.6 }} />
              <p style={{ margin: 0, fontWeight: 600 }}>Failed to load concepts</p>
              <p style={{ margin: 0, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Check that the backend is running.
              </p>
            </div>
          </div>
        )}

        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onNodeClick={handleNodeClick}
          fitView
          minZoom={0.2}
          maxZoom={2}
          style={{ background: 'var(--bg-base)' }}
          proOptions={{ hideAttribution: false }}
        >
          <Background color="var(--border)" gap={24} size={1} />

          <Controls
            style={{
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
            }}
          />

          <MiniMap
            nodeColor={() => 'var(--accent-dim)'}
            maskColor="rgba(0,0,0,0.55)"
            style={{
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
            }}
          />
        </ReactFlow>

        {/* Empty overlay when no concepts after loading */}
        {!isLoading && !isError && activeConcepts.length === 0 && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              pointerEvents: 'none',
            }}
          >
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: 10,
                color: 'var(--text-muted)',
              }}
            >
              <Network size={36} style={{ opacity: 0.3 }} />
              <p style={{ margin: 0, fontSize: '0.84rem' }}>
                {debouncedSearch ? 'No concepts match your search.' : 'No concepts available.'}
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
