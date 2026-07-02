import React, { useState, useCallback } from 'react'
import { Calculator, Sparkles, Copy, AlertTriangle, ImagePlus, X, CheckCircle2 } from 'lucide-react'
import { useDropzone } from 'react-dropzone'
import { extractEquations, extractEquationsFromImage } from '../utils/api'
import toast from 'react-hot-toast'

function EquationBlock({ eq, index }) {
  const handleCopy = () => {
    navigator.clipboard.writeText(eq.latex || eq.equation || eq)
    toast.success('Copied!')
  }
  const eqText = typeof eq === 'string' ? eq : (eq.latex || eq.equation || '')
  const desc   = typeof eq === 'object' ? (eq.description || eq.classification) : null
  return (
    <div className="card-sm" style={{ position: 'relative' }}>
      <div className="code-block-header">
        <span className="code-block-label">Eq. {index + 1}{desc && desc !== 'unknown' ? ` — ${desc}` : ''}</span>
        <button className="btn-icon" style={{ padding: '3px 7px' }} onClick={handleCopy} title="Copy">
          <Copy size={12} />
        </button>
      </div>
      <div className="code-block" style={{ margin: 0, border: 'none', padding: '8px 0 0' }}>
        {eqText}
      </div>
    </div>
  )
}

function ConstantTag({ name, value }) {
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '8px 12px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border)' }}>
      <span style={{ fontWeight: 600, fontSize: 12, color: 'var(--cyan)', fontFamily: 'var(--mono)' }}>{name}</span>
      <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>= {value}</span>
    </div>
  )
}

function SkeletonLoader() {
  return (
    <div className="space-y animate-fadeIn">
      {[1, 2, 3].map(i => (
        <div key={i} className="skeleton-card">
          <div className="skeleton-line short" style={{ marginBottom: 10 }} />
          <div className="skeleton-line mid" />
        </div>
      ))}
    </div>
  )
}

// ── Image upload tab ──────────────────────────────────────────────────────────

function ImageUploadTab() {
  const [preview, setPreview] = useState(null)
  const [file, setFile]       = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult]   = useState(null)
  const [error, setError]     = useState(null)

  const onDrop = useCallback((accepted) => {
    const f = accepted[0]
    if (!f) return
    setFile(f)
    setResult(null)
    setError(null)
    const reader = new FileReader()
    reader.onload = e => setPreview(e.target.result)
    reader.readAsDataURL(f)
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'] },
    maxFiles: 1,
  })

  const handleExtract = async () => {
    if (!file) { toast.error('Upload an image first'); return }
    setLoading(true); setError(null); setResult(null)
    try {
      const data = await extractEquationsFromImage(file)
      setResult(data)
      if (!data.success) {
        setError(data.error || 'Extraction failed')
      }
    } catch (e) {
      setError(e.response?.data?.detail || e.message || 'Extraction failed')
    } finally {
      setLoading(false)
    }
  }

  const clearImage = () => { setFile(null); setPreview(null); setResult(null); setError(null) }

  return (
    <div>
      {/* Dropzone */}
      {!preview ? (
        <div
          {...getRootProps()}
          style={{
            border: `2px dashed ${isDragActive ? 'var(--accent)' : 'var(--border)'}`,
            borderRadius: 'var(--radius-sm)',
            padding: '40px 20px',
            textAlign: 'center',
            cursor: 'pointer',
            background: isDragActive ? 'rgba(79,124,255,0.05)' : 'transparent',
            transition: 'all 0.15s',
            marginBottom: 16,
          }}
        >
          <input {...getInputProps()} />
          <ImagePlus size={28} style={{ color: 'var(--text-muted)', marginBottom: 10 }} />
          <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginBottom: 4 }}>
            {isDragActive ? 'Drop image here' : 'Drag & drop an image of equations, or click to browse'}
          </p>
          <p style={{ fontSize: 11, color: 'var(--text-muted)' }}>PNG, JPEG, WebP supported · max 10 MB</p>
        </div>
      ) : (
        <div style={{ position: 'relative', marginBottom: 16 }}>
          <img
            src={preview}
            alt="Uploaded"
            style={{ width: '100%', maxHeight: 300, objectFit: 'contain', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border)' }}
          />
          <button
            onClick={clearImage}
            style={{ position: 'absolute', top: 8, right: 8, background: 'rgba(0,0,0,0.6)', border: 'none', borderRadius: '50%', width: 24, height: 24, display: 'flex', alignItems: 'center', justifyContent: 'center', cursor: 'pointer', color: '#fff' }}
          >
            <X size={12} />
          </button>
          <div style={{ marginTop: 8, fontSize: 12, color: 'var(--text-muted)' }}>{file?.name}</div>
        </div>
      )}

      <button
        className="btn btn-primary"
        onClick={handleExtract}
        disabled={loading || !file}
      >
        {loading
          ? <><span style={{ animation: 'spin 0.8s linear infinite', display: 'inline-block', marginRight: 6 }}>⟳</span> Extracting…</>
          : <><Sparkles size={14} /> Extract Equations from Image</>
        }
      </button>

      {/* Vision model info */}
      {!result && !loading && (
        <p style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 10, lineHeight: 1.6 }}>
          Requires a vision-capable Ollama model (llava, llama3.2-vision, etc.).<br />
          Install one with: <code style={{ fontFamily: 'var(--mono)', background: 'var(--bg-surface)', padding: '1px 5px', borderRadius: 3 }}>ollama pull llava</code>
        </p>
      )}

      {loading && <SkeletonLoader />}

      {error && !loading && (
        <div className="error-card" style={{ marginTop: 16 }}>
          <AlertTriangle size={18} />
          <p>{error}</p>
        </div>
      )}

      {result?.success && !loading && (
        <div className="animate-slideUp space-y" style={{ marginTop: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <CheckCircle2 size={14} color="var(--green)" />
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              {result.count} equation{result.count !== 1 ? 's' : ''} extracted · model: {result.model_used}
            </span>
          </div>
          {result.equations?.length > 0 ? (
            <div className="card">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 14 }}>
                <Calculator size={16} color="var(--accent)" />
                <h3 style={{ fontSize: 14, fontWeight: 700, color: 'var(--text-primary)' }}>
                  Extracted Equations ({result.count})
                </h3>
              </div>
              <div className="space-y-sm">
                {result.equations.map((eq, i) => <EquationBlock key={i} eq={eq} index={i} />)}
              </div>
            </div>
          ) : (
            <div className="card">
              <p style={{ fontSize: 13, color: 'var(--text-muted)' }}>No equations detected in the image.</p>
              {result.raw_response && (
                <pre style={{ fontSize: 12, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', marginTop: 8 }}>{result.raw_response}</pre>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Text equation tab (original) ──────────────────────────────────────────────

function TextEquationTab() {
  const [input, setInput]   = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError]   = useState(null)
  const [result, setResult] = useState(null)

  const handleSolve = async () => {
    if (!input.trim()) { toast.error('Enter an equation or problem'); return }
    setLoading(true); setError(null); setResult(null)
    try {
      const data = await extractEquations(input)
      setResult(data)
    } catch (e) {
      setError(e.message || 'Failed to process equations')
    } finally {
      setLoading(false)
    }
  }

  const equations = result?.equations || []
  const solution  = result?.solution  || result?.steps || []
  const constants = result?.constants || result?.identified_constants || {}

  return (
    <div>
      <div className="form-group">
        <label className="form-label">Equation or Problem Description</label>
        <textarea
          className="textarea"
          style={{ minHeight: 120, fontSize: 14 }}
          placeholder="e.g. An electron moves with velocity 0.8c. Calculate its relativistic kinetic energy using E=mc^2 and the Lorentz factor γ = 1/√(1-v²/c²)..."
          value={input}
          onChange={e => setInput(e.target.value)}
        />
      </div>
      <button className="btn btn-primary" onClick={handleSolve} disabled={loading || !input.trim()}>
        {loading
          ? <><span style={{ animation: 'spin 0.8s linear infinite', display: 'inline-block', marginRight: 6 }}>⟳</span> Solving...</>
          : <><Sparkles size={14} /> Extract & Solve</>
        }
      </button>

      {loading && <div style={{ marginTop: 16 }}><SkeletonLoader /></div>}

      {error && !loading && (
        <div className="error-card" style={{ marginTop: 16 }}>
          <AlertTriangle size={20} />
          <p>{error}</p>
          <button className="btn btn-secondary btn-sm" onClick={handleSolve}>Retry</button>
        </div>
      )}

      {!loading && !error && result && (
        <div className="animate-slideUp space-y" style={{ marginTop: 16 }}>
          {equations.length > 0 && (
            <div className="card">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 14 }}>
                <Calculator size={16} color="var(--accent)" />
                <h3 style={{ fontSize: 14, fontWeight: 700, color: 'var(--text-primary)' }}>
                  Extracted Equations ({equations.length})
                </h3>
              </div>
              <div className="space-y-sm">
                {equations.map((eq, i) => <EquationBlock key={i} eq={eq} index={i} />)}
              </div>
            </div>
          )}

          {Object.keys(constants).length > 0 && (
            <div className="card">
              <div style={{ marginBottom: 12, fontSize: 14, fontWeight: 700, color: 'var(--text-primary)' }}>
                Physical Constants Identified
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                {Object.entries(constants).map(([k, v]) => <ConstantTag key={k} name={k} value={v} />)}
              </div>
            </div>
          )}

          {(Array.isArray(solution) ? solution.length > 0 : solution) && (
            <div className="card">
              <div style={{ marginBottom: 14, fontSize: 14, fontWeight: 700, color: 'var(--text-primary)' }}>
                Step-by-Step Solution
              </div>
              {Array.isArray(solution) ? (
                <div className="space-y-sm">
                  {solution.map((step, i) => (
                    <div key={i} style={{ display: 'flex', gap: 12, padding: '10px 12px', background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)' }}>
                      <span style={{ fontWeight: 700, color: 'var(--accent)', fontSize: 12, flexShrink: 0, fontFamily: 'var(--mono)', minWidth: 20 }}>{i + 1}.</span>
                      <span style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                        {typeof step === 'string' ? step : (step.step || step.description || JSON.stringify(step))}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <pre style={{ fontSize: 13, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', lineHeight: 1.7 }}>{solution}</pre>
              )}
            </div>
          )}

          {equations.length === 0 && Object.keys(constants).length === 0 && (
            <div className="card">
              <div style={{ marginBottom: 12, fontSize: 14, fontWeight: 700, color: 'var(--text-primary)' }}>Result</div>
              <pre style={{ fontSize: 13, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', lineHeight: 1.7, fontFamily: 'var(--mono)' }}>
                {JSON.stringify(result, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function MathPage() {
  const [activeTab, setActiveTab] = useState('text')

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Math <span>Solver</span></h1>
        <p className="page-subtitle">Extract and solve physics equations from text or images</p>
      </div>

      <div className="card mb-6">
        <div className="tabs" style={{ borderBottom: 'none', marginBottom: 20 }}>
          <button className={`tab${activeTab === 'text' ? ' active' : ''}`} onClick={() => setActiveTab('text')}>
            <Calculator size={13} /> Text Input
          </button>
          <button className={`tab${activeTab === 'image' ? ' active' : ''}`} onClick={() => setActiveTab('image')}>
            <ImagePlus size={13} /> Image Upload
          </button>
        </div>

        {activeTab === 'text'  && <TextEquationTab />}
        {activeTab === 'image' && <ImageUploadTab />}
      </div>

      {activeTab === 'text' && (
        <div className="card">
          <div className="empty-state">
            <Calculator size={36} className="empty-state-icon" />
            <div className="empty-state-title">Math Solver ready</div>
            <div className="empty-state-desc">Describe a physics problem or paste equations and I'll extract, identify, and solve them step by step.</div>
          </div>
        </div>
      )}
    </div>
  )
}
