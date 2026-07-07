import { useState, useRef, useCallback, useEffect } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import {
  Calculator, Sparkles, Sigma, ChevronsLeftRight, Layers, BookOpen,
  ImagePlus, X, Copy, CheckCircle, Upload, Search, Loader2,
} from 'lucide-react'
import KatexRenderer from '@/components/ui/KatexRenderer'
import { api } from '@/api'

// ── Types ─────────────────────────────────────────────────────────────────────

interface ExtractedEquation {
  latex: string
  description?: string
}

interface ExtractResult {
  equations: ExtractedEquation[]
  constants?: unknown[]
}

interface SolveResult {
  solutions: string[]
  count: number
}

interface TransformResult {
  simplified_latex?: string
  expanded_latex?: string
  factored_latex?: string
}

interface SymbolsResult {
  symbols: string[]
}

interface EquivResult {
  equivalent: boolean
  difference?: string
}

interface ImageExtractResult {
  equations: ExtractedEquation[]
  count: number
}

interface ConstantsData {
  constants: Record<string, { value: number | string; unit: string }>
  count: number
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function Spinner({ size = 14 }: { size?: number }) {
  return (
    <Loader2
      size={size}
      style={{
        display: 'inline-block',
        animation: 'spin 0.8s linear infinite',
        verticalAlign: 'middle',
        flexShrink: 0,
      }}
    />
  )
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)

  function handleCopy() {
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    })
  }

  return (
    <button
      onClick={handleCopy}
      title="Copy"
      style={{
        background: 'none',
        border: 'none',
        cursor: 'pointer',
        color: copied ? 'var(--success)' : 'var(--text-muted)',
        padding: '2px 4px',
        borderRadius: 'var(--radius-sm)',
        display: 'inline-flex',
        alignItems: 'center',
        transition: 'color var(--transition)',
      }}
    >
      {copied ? <CheckCircle size={13} /> : <Copy size={13} />}
    </button>
  )
}

// ── Constants modal ───────────────────────────────────────────────────────────

function ConstantsModal({ onClose }: { onClose: () => void }) {
  const [search, setSearch] = useState('')
  const [copiedKey, setCopiedKey] = useState<string | null>(null)

  const { data, isLoading } = useQuery<ConstantsData>({
    queryKey: ['math', 'constants'],
    queryFn: () => api.math.constants(),
    staleTime: 10 * 60 * 1000,
  })

  const constants = data?.constants ?? {}

  const filtered = Object.entries(constants).filter(([name]) =>
    !search || name.toLowerCase().includes(search.toLowerCase()),
  )

  function copyValue(name: string, val: number | string) {
    navigator.clipboard.writeText(String(val)).then(() => {
      setCopiedKey(name)
      setTimeout(() => setCopiedKey(null), 1500)
    })
  }

  // Close on Escape
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(0,0,0,0.6)',
        zIndex: 9000,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 24,
        animation: 'fadeIn 100ms ease',
      }}
      onClick={(e) => { if (e.target === e.currentTarget) onClose() }}
    >
      <div
        className="modal-content"
        style={{ width: 500, maxWidth: '100%', maxHeight: '80vh', display: 'flex', flexDirection: 'column' }}
      >
        {/* Header */}
        <div
          className="modal-header"
          style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '14px 18px' }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookOpen size={16} style={{ color: 'var(--accent)' }} />
            <span style={{ fontWeight: 600, fontSize: '0.95rem', color: 'var(--text-primary)' }}>
              Physical Constants
            </span>
            {data?.count != null && (
              <span className="badge badge-muted">{data.count}</span>
            )}
          </div>
          <button
            onClick={onClose}
            style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--text-muted)', padding: 4 }}
          >
            <X size={16} />
          </button>
        </div>

        {/* Search */}
        <div style={{ padding: '10px 18px', borderBottom: '1px solid var(--border)' }}>
          <div style={{ position: 'relative' }}>
            <Search
              size={13}
              style={{
                position: 'absolute',
                left: 9,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-muted)',
                pointerEvents: 'none',
              }}
            />
            <input
              type="text"
              className="form-control"
              placeholder="Search constants…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              style={{ paddingLeft: 30, fontSize: '0.84rem' }}
              autoFocus
            />
          </div>
        </div>

        {/* List */}
        <div style={{ overflowY: 'auto', flex: 1 }}>
          {isLoading && (
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 32, gap: 10, color: 'var(--text-muted)' }}>
              <Spinner size={16} /> Loading…
            </div>
          )}
          {!isLoading && filtered.length === 0 && (
            <div style={{ textAlign: 'center', padding: 32, color: 'var(--text-muted)', fontSize: '0.84rem' }}>
              No constants match
            </div>
          )}
          {filtered.map(([name, { value, unit }]) => (
            <div
              key={name}
              onClick={() => copyValue(name, value)}
              title="Click to copy value"
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '9px 18px',
                borderBottom: '1px solid var(--border)',
                cursor: 'pointer',
                transition: 'background var(--transition)',
              }}
              onMouseEnter={(e) => ((e.currentTarget as HTMLDivElement).style.background = 'var(--bg-card)')}
              onMouseLeave={(e) => ((e.currentTarget as HTMLDivElement).style.background = 'transparent')}
            >
              <div>
                <span style={{ fontWeight: 500, fontSize: '0.84rem', color: 'var(--text-primary)', fontFamily: 'JetBrains Mono, monospace' }}>
                  {name}
                </span>
                <span style={{ marginLeft: 10, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                  {String(value)}
                </span>
                {unit && (
                  <span style={{ marginLeft: 6, fontSize: '0.74rem', color: 'var(--text-muted)' }}>
                    {unit}
                  </span>
                )}
              </div>
              {copiedKey === name ? (
                <CheckCircle size={13} style={{ color: 'var(--success)' }} />
              ) : (
                <Copy size={13} style={{ color: 'var(--text-muted)', opacity: 0.5 }} />
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

// ── Text tab ──────────────────────────────────────────────────────────────────

function TextTab() {
  const [input, setInput] = useState('')
  const [solveEq, setSolveEq] = useState('')
  const [solveVar, setSolveVar] = useState('')
  const [equivA, setEquivA] = useState('')
  const [equivB, setEquivB] = useState('')

  // Per-operation results
  const [extractResult, setExtractResult] = useState<ExtractResult | null>(null)
  const [simplifyResult, setSimplifyResult] = useState<TransformResult | null>(null)
  const [expandResult, setExpandResult] = useState<TransformResult | null>(null)
  const [factorResult, setFactorResult] = useState<TransformResult | null>(null)
  const [symbolsResult, setSymbolsResult] = useState<SymbolsResult | null>(null)
  const [solveResult, setSolveResult] = useState<SolveResult | null>(null)
  const [equivResult, setEquivResult] = useState<EquivResult | null>(null)

  // Per-operation loading
  const [loadExtract, setLoadExtract]   = useState(false)
  const [loadSimplify, setLoadSimplify] = useState(false)
  const [loadExpand, setLoadExpand]     = useState(false)
  const [loadFactor, setLoadFactor]     = useState(false)
  const [loadSymbols, setLoadSymbols]   = useState(false)
  const [loadSolve, setLoadSolve]       = useState(false)
  const [loadEquiv, setLoadEquiv]       = useState(false)

  const latex = input.trim()

  async function runExtract() {
    if (!latex) return
    setLoadExtract(true); setExtractResult(null)
    try { setExtractResult(await api.math.extract(latex)) } finally { setLoadExtract(false) }
  }

  async function runSimplify() {
    if (!latex) return
    setLoadSimplify(true); setSimplifyResult(null)
    try { setSimplifyResult(await api.math.simplify(latex)) } finally { setLoadSimplify(false) }
  }

  async function runExpand() {
    if (!latex) return
    setLoadExpand(true); setExpandResult(null)
    try { setExpandResult(await api.math.expand(latex)) } finally { setLoadExpand(false) }
  }

  async function runFactor() {
    if (!latex) return
    setLoadFactor(true); setFactorResult(null)
    try { setFactorResult(await api.math.factor(latex)) } finally { setLoadFactor(false) }
  }

  async function runSymbols() {
    if (!latex) return
    setLoadSymbols(true); setSymbolsResult(null)
    try { setSymbolsResult(await api.math.symbols(latex)) } finally { setLoadSymbols(false) }
  }

  async function runSolve() {
    if (!solveEq.trim() || !solveVar.trim()) return
    setLoadSolve(true); setSolveResult(null)
    try { setSolveResult(await api.math.solve(solveEq, solveVar)) } finally { setLoadSolve(false) }
  }

  async function runEquiv() {
    if (!equivA.trim() || !equivB.trim()) return
    setLoadEquiv(true); setEquivResult(null)
    try { setEquivResult(await api.math.equivalent(equivA, equivB)) } finally { setLoadEquiv(false) }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Main textarea */}
      <div>
        <label style={{ display: 'block', fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: 6, fontWeight: 500 }}>
          LaTeX equation or text
        </label>
        <textarea
          className="form-control"
          rows={5}
          placeholder="Enter LaTeX equation or text containing equations…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: '0.875rem', resize: 'vertical' }}
        />
      </div>

      {/* Action buttons row */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
        <button
          className="btn btn-outline-primary btn-sm"
          onClick={runExtract}
          disabled={!latex || loadExtract}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
        >
          {loadExtract ? <Spinner /> : <Sparkles size={13} />} Extract Equations
        </button>
        <button
          className="btn btn-outline-primary btn-sm"
          onClick={runSimplify}
          disabled={!latex || loadSimplify}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
        >
          {loadSimplify ? <Spinner /> : <Sigma size={13} />} Simplify
        </button>
        <button
          className="btn btn-outline-primary btn-sm"
          onClick={runExpand}
          disabled={!latex || loadExpand}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
        >
          {loadExpand ? <Spinner /> : <ChevronsLeftRight size={13} />} Expand
        </button>
        <button
          className="btn btn-outline-primary btn-sm"
          onClick={runFactor}
          disabled={!latex || loadFactor}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
        >
          {loadFactor ? <Spinner /> : <Layers size={13} />} Factor
        </button>
        <button
          className="btn btn-outline-primary btn-sm"
          onClick={runSymbols}
          disabled={!latex || loadSymbols}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
        >
          {loadSymbols ? <Spinner /> : <Calculator size={13} />} Find Symbols
        </button>
      </div>

      {/* Extract result */}
      {extractResult && (
        <div className="card" style={{ padding: 16 }}>
          <div className="section-title" style={{ marginBottom: 10 }}>
            Extracted Equations ({extractResult.equations.length})
          </div>
          {extractResult.equations.length === 0 && (
            <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)', margin: 0 }}>No equations found.</p>
          )}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {extractResult.equations.map((eq, i) => (
              <div key={i} style={{ position: 'relative' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 500 }}>
                    Eq. {i + 1}
                  </span>
                  {eq.description && (
                    <span className="badge badge-muted">{eq.description}</span>
                  )}
                  <CopyButton text={eq.latex} />
                </div>
                <KatexRenderer latex={eq.latex} displayMode />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Simplify result */}
      {simplifyResult?.simplified_latex && (
        <div className="card" style={{ padding: 16 }}>
          <div className="section-title" style={{ marginBottom: 8 }}>Simplified</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: 4 }}>Before</div>
              <KatexRenderer latex={latex} displayMode />
            </div>
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--success)', marginBottom: 4 }}>After</div>
              <KatexRenderer latex={simplifyResult.simplified_latex} displayMode />
            </div>
          </div>
        </div>
      )}

      {/* Expand result */}
      {expandResult?.expanded_latex && (
        <div className="card" style={{ padding: 16 }}>
          <div className="section-title" style={{ marginBottom: 8 }}>Expanded</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: 4 }}>Before</div>
              <KatexRenderer latex={latex} displayMode />
            </div>
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--success)', marginBottom: 4 }}>After</div>
              <KatexRenderer latex={expandResult.expanded_latex} displayMode />
            </div>
          </div>
        </div>
      )}

      {/* Factor result */}
      {factorResult?.factored_latex && (
        <div className="card" style={{ padding: 16 }}>
          <div className="section-title" style={{ marginBottom: 8 }}>Factored</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: 4 }}>Before</div>
              <KatexRenderer latex={latex} displayMode />
            </div>
            <div>
              <div style={{ fontSize: '0.72rem', color: 'var(--success)', marginBottom: 4 }}>After</div>
              <KatexRenderer latex={factorResult.factored_latex} displayMode />
            </div>
          </div>
        </div>
      )}

      {/* Symbols result */}
      {symbolsResult && (
        <div className="card" style={{ padding: 16 }}>
          <div className="section-title" style={{ marginBottom: 10 }}>Symbols</div>
          {symbolsResult.symbols.length === 0 ? (
            <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)', margin: 0 }}>No symbols found.</p>
          ) : (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {symbolsResult.symbols.map((sym) => (
                <span key={sym} className="badge badge-accent" style={{ fontSize: '0.8rem', padding: '5px 10px' }}>
                  {sym}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Solve section */}
      <div className="card" style={{ padding: 16 }}>
        <div className="section-title" style={{ marginBottom: 12 }}>Solve for Variable</div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'flex-end' }}>
          <div style={{ flex: 2, minWidth: 160 }}>
            <label style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
              Equation (LaTeX)
            </label>
            <input
              type="text"
              className="form-control"
              placeholder="e.g. x^2 + 3x + 2 = 0"
              value={solveEq}
              onChange={(e) => setSolveEq(e.target.value)}
              style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: '0.84rem' }}
            />
          </div>
          <div style={{ flex: 1, minWidth: 80 }}>
            <label style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
              Variable
            </label>
            <input
              type="text"
              className="form-control"
              placeholder="x"
              value={solveVar}
              onChange={(e) => setSolveVar(e.target.value)}
              style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: '0.84rem' }}
            />
          </div>
          <button
            className="btn btn-primary btn-sm"
            onClick={runSolve}
            disabled={!solveEq.trim() || !solveVar.trim() || loadSolve}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 5, height: 36 }}
          >
            {loadSolve ? <Spinner /> : <Calculator size={13} />} Solve
          </button>
        </div>

        {solveResult && (
          <div style={{ marginTop: 14 }}>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: 8 }}>
              {solveResult.count} solution{solveResult.count !== 1 ? 's' : ''}
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {solveResult.solutions.map((sol, i) => (
                <div key={i} style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', minWidth: 20 }}>
                    {i + 1}.
                  </span>
                  <KatexRenderer latex={sol} />
                  <CopyButton text={sol} />
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Check Equivalence section */}
      <div className="card" style={{ padding: 16 }}>
        <div className="section-title" style={{ marginBottom: 12 }}>Check Equivalence</div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'flex-end' }}>
          <div style={{ flex: 1, minWidth: 120 }}>
            <label style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
              Expression A
            </label>
            <input
              type="text"
              className="form-control"
              placeholder="e.g. (x+1)^2"
              value={equivA}
              onChange={(e) => setEquivA(e.target.value)}
              style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: '0.84rem' }}
            />
          </div>
          <div style={{ flex: 1, minWidth: 120 }}>
            <label style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>
              Expression B
            </label>
            <input
              type="text"
              className="form-control"
              placeholder="e.g. x^2 + 2x + 1"
              value={equivB}
              onChange={(e) => setEquivB(e.target.value)}
              style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: '0.84rem' }}
            />
          </div>
          <button
            className="btn btn-outline-primary btn-sm"
            onClick={runEquiv}
            disabled={!equivA.trim() || !equivB.trim() || loadEquiv}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 5, height: 36 }}
          >
            {loadEquiv ? <Spinner /> : <CheckCircle size={13} />} Check
          </button>
        </div>

        {equivResult && (
          <div
            style={{
              marginTop: 12,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '10px 14px',
              borderRadius: 'var(--radius-sm)',
              background: equivResult.equivalent
                ? 'rgba(63,185,80,0.08)'
                : 'rgba(248,81,73,0.08)',
              border: `1px solid ${equivResult.equivalent ? 'var(--success)' : 'var(--danger)'}`,
            }}
          >
            <CheckCircle
              size={14}
              style={{ color: equivResult.equivalent ? 'var(--success)' : 'var(--danger)' }}
            />
            <span style={{ fontSize: '0.84rem', fontWeight: 500, color: equivResult.equivalent ? 'var(--success)' : 'var(--danger)' }}>
              {equivResult.equivalent ? 'Equivalent' : 'Not equivalent'}
            </span>
            {equivResult.difference && !equivResult.equivalent && (
              <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginLeft: 4 }}>
                — difference: <KatexRenderer latex={equivResult.difference} />
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

// ── Image tab ─────────────────────────────────────────────────────────────────

function ImageTab() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [result, setResult] = useState<ImageExtractResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  function handleFileSelect(f: File) {
    setFile(f)
    setResult(null)
    setError(null)
    const reader = new FileReader()
    reader.onload = (e) => setPreview(e.target?.result as string)
    reader.readAsDataURL(f)
  }

  function onInputChange(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0]
    if (f) handleFileSelect(f)
  }

  const onDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(true)
  }, [])

  const onDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
  }, [])

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setIsDragging(false)
    const f = e.dataTransfer.files?.[0]
    if (f && f.type.startsWith('image/')) handleFileSelect(f)
  }, [])

  function clearImage() {
    setFile(null)
    setPreview(null)
    setResult(null)
    setError(null)
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  async function handleUpload() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const data: ImageExtractResult = await api.math.extractFromImage(file)
      setResult(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Extraction failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Drop zone or preview */}
      {!preview ? (
        <div
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          onClick={() => fileInputRef.current?.click()}
          style={{
            border: `2px dashed ${isDragging ? 'var(--accent)' : 'var(--border-strong)'}`,
            borderRadius: 'var(--radius)',
            padding: '48px 24px',
            textAlign: 'center',
            cursor: 'pointer',
            background: isDragging ? 'var(--accent-dim)' : 'var(--bg-card)',
            transition: 'all var(--transition)',
            userSelect: 'none',
          }}
        >
          <ImagePlus
            size={32}
            style={{ color: isDragging ? 'var(--accent)' : 'var(--text-muted)', marginBottom: 12 }}
          />
          <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', margin: '0 0 4px' }}>
            Drop image or click to upload
          </p>
          <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
            PNG, JPEG, WebP — max 10 MB
          </p>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={onInputChange}
            style={{ display: 'none' }}
          />
        </div>
      ) : (
        <div style={{ position: 'relative' }}>
          <img
            src={preview}
            alt="Uploaded equation"
            style={{
              width: '100%',
              maxHeight: 320,
              objectFit: 'contain',
              borderRadius: 'var(--radius)',
              border: '1px solid var(--border)',
              display: 'block',
            }}
          />
          <button
            onClick={clearImage}
            title="Remove image"
            style={{
              position: 'absolute',
              top: 8,
              right: 8,
              width: 28,
              height: 28,
              borderRadius: '50%',
              background: 'rgba(0,0,0,0.65)',
              border: 'none',
              cursor: 'pointer',
              color: '#fff',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <X size={14} />
          </button>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 6 }}>
            {file?.name}
          </div>
        </div>
      )}

      {/* Upload button */}
      <button
        className="btn btn-primary"
        onClick={handleUpload}
        disabled={!file || loading}
        style={{ display: 'inline-flex', alignItems: 'center', gap: 6, alignSelf: 'flex-start' }}
      >
        {loading ? (
          <>
            <Spinner /> Extracting…
          </>
        ) : (
          <>
            <Upload size={14} /> Extract Equations from Image
          </>
        )}
      </button>

      {/* Error */}
      {error && (
        <div
          style={{
            padding: '12px 16px',
            background: 'rgba(248,81,73,0.08)',
            border: '1px solid var(--danger)',
            borderRadius: 'var(--radius-sm)',
            fontSize: '0.84rem',
            color: 'var(--danger)',
          }}
        >
          {error}
        </div>
      )}

      {/* Results */}
      {result && (
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 14 }}>
            <CheckCircle size={14} style={{ color: 'var(--success)' }} />
            <span style={{ fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
              {result.count} equation{result.count !== 1 ? 's' : ''} extracted
            </span>
          </div>

          {result.equations.length === 0 ? (
            <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)', margin: 0 }}>
              No equations detected in the image.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {result.equations.map((eq, i) => (
                <div key={i}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Eq. {i + 1}</span>
                    {eq.description && (
                      <span className="badge badge-muted">{eq.description}</span>
                    )}
                    <CopyButton text={eq.latex} />
                  </div>
                  <KatexRenderer latex={eq.latex} displayMode />
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function MathSolver() {
  const [activeTab, setActiveTab] = useState<'text' | 'image'>('text')
  const [showConstants, setShowConstants] = useState(false)

  return (
    <div style={{ maxWidth: 900, margin: '0 auto' }}>
      {/* Page header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <Calculator size={20} style={{ color: 'var(--accent)' }} />
          <h4 className="page-title" style={{ margin: 0 }}>Math Solver</h4>
        </div>
        <button
          className="btn btn-ghost btn-sm"
          onClick={() => setShowConstants(true)}
          style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
        >
          <BookOpen size={14} /> Physical Constants
        </button>
      </div>

      {/* Tabs */}
      <ul className="nav nav-tabs" style={{ marginBottom: 20 }}>
        <li className="nav-item">
          <button
            className={`nav-link${activeTab === 'text' ? ' active' : ''}`}
            onClick={() => setActiveTab('text')}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, border: 'none', background: 'none', cursor: 'pointer' }}
          >
            <Calculator size={14} /> Text Input
          </button>
        </li>
        <li className="nav-item">
          <button
            className={`nav-link${activeTab === 'image' ? ' active' : ''}`}
            onClick={() => setActiveTab('image')}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, border: 'none', background: 'none', cursor: 'pointer' }}
          >
            <ImagePlus size={14} /> Image Upload
          </button>
        </li>
      </ul>

      {/* Tab content */}
      {activeTab === 'text'  && <TextTab />}
      {activeTab === 'image' && <ImageTab />}

      {/* Constants modal */}
      {showConstants && (
        <ConstantsModal onClose={() => setShowConstants(false)} />
      )}
    </div>
  )
}
