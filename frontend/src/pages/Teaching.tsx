import { useState, useEffect, useRef, type ReactNode } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import {
  BookOpen,
  Lightbulb,
  HelpCircle,
  Dumbbell,
  Map,
  ChevronDown,
  ChevronUp,
  CheckCircle,
  AlertTriangle,
  XCircle,
} from 'lucide-react'
import { api } from '@/api'

type Level = 'beginner' | 'intermediate' | 'advanced' | 'expert'
type Action = 'explain' | 'analogy' | 'questions' | 'exercises' | 'learning-path'

// ── Side panel: Prerequisites ──────────────────────────────────────────────────
function PrerequisitesPanel({ concept }: { concept: string }) {
  const { data, isLoading } = useQuery({
    queryKey: ['teaching', 'prerequisites', concept],
    queryFn: () => api.teaching.prerequisites(concept),
    enabled: concept.trim().length > 2,
    staleTime: 120_000,
  })

  return (
    <div className="card p-3 mb-3">
      <div className="section-title mb-2" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <BookOpen size={13} />
        Prerequisites
      </div>
      {!concept.trim() || concept.trim().length <= 2 ? (
        <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
          Enter a concept to see prerequisites.
        </p>
      ) : isLoading ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {[1, 2, 3].map((i) => (
            <div
              key={i}
              style={{ height: 12, background: 'var(--border)', borderRadius: 4, width: `${60 + i * 10}%` }}
            />
          ))}
        </div>
      ) : data?.tiers && Array.isArray(data.tiers) ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {data.tiers.map((tier: { level: string; concepts: string[] }, i: number) => (
            <div key={i}>
              <div style={{ fontSize: '0.70rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 4 }}>
                {tier.level}
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                {tier.concepts?.map((c: string) => (
                  <span key={c} className="badge badge-muted">{c}</span>
                ))}
              </div>
            </div>
          ))}
        </div>
      ) : data?.prerequisites && Array.isArray(data.prerequisites) ? (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
          {data.prerequisites.map((c: any, i: number) => {
            const label = typeof c === 'string' ? c : (c.concept ?? c.name ?? String(c))
            return <span key={i} className="badge badge-muted">{label}</span>
          })}
        </div>
      ) : (
        <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
          No prerequisites found.
        </p>
      )}
    </div>
  )
}

// ── Side panel: Related Concepts ───────────────────────────────────────────────
function RelatedPanel({
  concept,
  onSelect,
}: {
  concept: string
  onSelect: (c: string) => void
}) {
  const { data, isLoading } = useQuery({
    queryKey: ['teaching', 'related', concept],
    queryFn: () => api.teaching.related(concept),
    enabled: concept.trim().length > 2,
    staleTime: 120_000,
  })

  const rawRelated: any[] = data?.related_concepts ?? data?.related ?? []
  const related = rawRelated.map((c: any) =>
    typeof c === 'string' ? c : (c.concept ?? c.name ?? String(c))
  )

  return (
    <div className="card p-3">
      <div className="section-title mb-2" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <Lightbulb size={13} />
        Related Concepts
      </div>
      {!concept.trim() || concept.trim().length <= 2 ? (
        <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>
          Enter a concept to see related topics.
        </p>
      ) : isLoading ? (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {[80, 100, 65, 90, 75].map((w, i) => (
            <div key={i} style={{ height: 22, width: w, background: 'var(--border)', borderRadius: 4 }} />
          ))}
        </div>
      ) : related.length === 0 ? (
        <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', margin: 0 }}>No related concepts found.</p>
      ) : (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {related.map((c: string) => (
            <button
              key={c}
              className="badge badge-accent"
              style={{ cursor: 'pointer', border: 'none', fontSize: '0.72rem', padding: '4px 8px' }}
              onClick={() => onSelect(c)}
            >
              {c}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

// ── Exercise item with check-answer ───────────────────────────────────────────
interface Exercise {
  problem: string
  hints?: string[]
  solution?: string
}

function ExerciseItem({ exercise, index }: { exercise: Exercise; index: number }) {
  const [open, setOpen] = useState(false)
  const [showHints, setShowHints] = useState(false)
  const [showSolution, setShowSolution] = useState(false)
  const [answer, setAnswer] = useState('')
  const [verdict, setVerdict] = useState<{ verdict: string; feedback: string } | null>(null)

  const checkMutation = useMutation({
    mutationFn: () =>
      api.teaching.checkExercise(exercise.problem, answer),
    onSuccess: (data: { verdict?: string; feedback?: string }) => {
      setVerdict({
        verdict: data.verdict ?? 'unknown',
        feedback: data.feedback ?? '',
      })
    },
  })

  const verdictColor =
    verdict?.verdict === 'correct'
      ? 'badge-success'
      : verdict?.verdict === 'partial'
      ? 'badge-warning'
      : 'badge-danger'

  return (
    <div className="card mb-2" style={{ overflow: 'hidden' }}>
      <div
        style={{
          padding: '12px 16px',
          cursor: 'pointer',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
        }}
        onClick={() => setOpen((v) => !v)}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span
            style={{
              width: 24,
              height: 24,
              borderRadius: '50%',
              background: 'var(--accent-dim)',
              color: 'var(--accent)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontSize: '0.72rem',
              fontWeight: 700,
              flexShrink: 0,
            }}
          >
            {index + 1}
          </span>
          <span style={{ fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)' }}>
            {exercise.problem.length > 100
              ? exercise.problem.slice(0, 100) + '…'
              : exercise.problem}
          </span>
        </div>
        {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </div>

      {open && (
        <div style={{ padding: '0 16px 16px', borderTop: '1px solid var(--border)' }}>
          {/* Full problem */}
          <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', marginTop: 12, lineHeight: 1.6 }}>
            {exercise.problem}
          </p>

          {/* Hints toggle */}
          {exercise.hints && exercise.hints.length > 0 && (
            <div className="mb-2">
              <button
                className="btn btn-ghost btn-sm"
                onClick={() => setShowHints((v) => !v)}
              >
                {showHints ? 'Hide Hints' : 'Show Hints'}
                {showHints ? <ChevronUp size={12} style={{ marginLeft: 4 }} /> : <ChevronDown size={12} style={{ marginLeft: 4 }} />}
              </button>
              {showHints && (
                <ul style={{ marginTop: 8, paddingLeft: 20, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                  {exercise.hints.map((h, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>{h}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {/* Solution toggle */}
          {exercise.solution && (
            <div className="mb-3">
              <button
                className="btn btn-ghost btn-sm"
                onClick={() => setShowSolution((v) => !v)}
              >
                {showSolution ? 'Hide Solution' : 'Show Solution'}
                {showSolution ? <ChevronUp size={12} style={{ marginLeft: 4 }} /> : <ChevronDown size={12} style={{ marginLeft: 4 }} />}
              </button>
              {showSolution && (
                <div
                  style={{
                    marginTop: 8,
                    padding: '10px 14px',
                    background: 'var(--bg-card)',
                    border: '1px solid var(--border)',
                    borderLeft: '3px solid var(--accent)',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.84rem',
                    color: 'var(--text-secondary)',
                  }}
                >
                  {exercise.solution}
                </div>
              )}
            </div>
          )}

          {/* Check answer */}
          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12, marginTop: 4 }}>
            <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 8 }}>
              Check Your Answer
            </div>
            <textarea
              className="form-control mb-2"
              rows={3}
              placeholder="Write your solution here…"
              value={answer}
              onChange={(e) => setAnswer(e.target.value)}
            />
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <button
                className="btn btn-primary btn-sm"
                onClick={() => checkMutation.mutate()}
                disabled={checkMutation.isPending || !answer.trim()}
              >
                {checkMutation.isPending ? 'Checking…' : 'Check Answer'}
              </button>
              {verdict && (
                <>
                  <span className={`badge ${verdictColor}`} style={{ textTransform: 'capitalize' }}>
                    {verdict.verdict === 'correct' && <CheckCircle size={10} style={{ marginRight: 3 }} />}
                    {verdict.verdict === 'partial' && <AlertTriangle size={10} style={{ marginRight: 3 }} />}
                    {verdict.verdict === 'incorrect' && <XCircle size={10} style={{ marginRight: 3 }} />}
                    {verdict.verdict}
                  </span>
                  <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>{verdict.feedback}</span>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

// ── Results section ────────────────────────────────────────────────────────────
function ResultsSection({ action, data }: { action: Action; data: Record<string, any> }) {
  if (action === 'explain') {
    return (
      <div>
        {data.explanation && (
          <p style={{ fontSize: '0.9rem', lineHeight: 1.7, color: 'var(--text-secondary)', marginBottom: 16 }}>
            {String(data.explanation)}
          </p>
        )}
        {Array.isArray(data.key_points) && data.key_points.length > 0 && (
          <div className="mb-3">
            <div className="section-title mb-2">Key Points</div>
            <ul style={{ paddingLeft: 20, fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              {(data.key_points as string[]).map((pt, i) => (
                <li key={i} style={{ marginBottom: 4 }}>{pt}</li>
              ))}
            </ul>
          </div>
        )}
        {data.analogy && (
          <div className="mb-3">
            <div className="section-title mb-2">Analogy</div>
            <blockquote
              style={{
                borderLeft: '3px solid var(--accent)',
                paddingLeft: 14,
                color: 'var(--text-secondary)',
                fontSize: '0.875rem',
                lineHeight: 1.65,
                margin: 0,
                fontStyle: 'italic',
              }}
            >
              {String(data.analogy)}
            </blockquote>
          </div>
        )}
        {Array.isArray(data.misconceptions) && data.misconceptions.length > 0 && (
          <div className="mb-3">
            <div className="section-title mb-2">Common Misconceptions</div>
            <ul style={{ paddingLeft: 20, fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              {(data.misconceptions as string[]).map((m, i) => (
                <li key={i} style={{ marginBottom: 4 }}>{m}</li>
              ))}
            </ul>
          </div>
        )}
        {Array.isArray(data.next_steps) && data.next_steps.length > 0 && (
          <div>
            <div className="section-title mb-2">Next Steps</div>
            <ol style={{ paddingLeft: 20, fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.65 }}>
              {(data.next_steps as string[]).map((s, i) => (
                <li key={i} style={{ marginBottom: 4 }}>{s}</li>
              ))}
            </ol>
          </div>
        )}
      </div>
    )
  }

  if (action === 'analogy') {
    const text = (data.analogy as string) ?? (data.content as string) ?? JSON.stringify(data)
    return (
      <div
        className="card p-4"
        style={{
          borderLeft: '4px solid var(--accent)',
          background: 'var(--accent-dim)',
        }}
      >
        <blockquote
          style={{
            margin: 0,
            fontSize: '1.05rem',
            lineHeight: 1.7,
            color: 'var(--text-primary)',
            fontStyle: 'italic',
          }}
        >
          {text}
        </blockquote>
        {data.explanation && (
          <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginTop: 12, marginBottom: 0 }}>
            {String(data.explanation)}
          </p>
        )}
      </div>
    )
  }

  if (action === 'questions') {
    const qs: string[] = Array.isArray(data.questions)
      ? (data.questions as string[])
      : []
    return (
      <ol style={{ paddingLeft: 20, fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.75 }}>
        {qs.map((q, i) => (
          <li key={i} style={{ marginBottom: 10, paddingLeft: 4 }}>
            {q}
          </li>
        ))}
      </ol>
    )
  }

  if (action === 'exercises') {
    const exercises: Exercise[] = Array.isArray(data.exercises)
      ? (data.exercises as Exercise[])
      : []
    return (
      <div>
        {exercises.map((ex, i) => (
          <ExerciseItem key={i} exercise={ex} index={i} />
        ))}
      </div>
    )
  }

  if (action === 'learning-path') {
    const steps: Array<{
      milestone?: string
      title?: string
      study_hours?: number
      resources?: string[]
      description?: string
    }> = Array.isArray(data.steps)
      ? (data.steps as typeof steps)
      : Array.isArray(data.learning_path)
      ? (data.learning_path as typeof steps)
      : []
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        {steps.map((step, i) => (
          <div
            key={i}
            className="card p-3"
            style={{ display: 'flex', gap: 12, alignItems: 'flex-start' }}
          >
            <div
              style={{
                width: 32,
                height: 32,
                borderRadius: '50%',
                background: 'var(--accent)',
                color: 'var(--bg-base)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontWeight: 700,
                fontSize: '0.82rem',
                flexShrink: 0,
              }}
            >
              {i + 1}
            </div>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                <span style={{ fontWeight: 600, fontSize: '0.9rem', color: 'var(--text-primary)' }}>
                  {step.milestone ?? step.title ?? `Step ${i + 1}`}
                </span>
                {step.study_hours && (
                  <span className="badge badge-accent" style={{ fontSize: '0.68rem' }}>
                    {step.study_hours}h
                  </span>
                )}
              </div>
              {step.description && (
                <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', margin: '0 0 8px', lineHeight: 1.55 }}>
                  {step.description}
                </p>
              )}
              {Array.isArray(step.resources) && step.resources.length > 0 && (
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  <span style={{ fontWeight: 600 }}>Resources: </span>
                  {(step.resources as string[]).join(', ')}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
    )
  }

  return null
}

// ── Main component ─────────────────────────────────────────────────────────────
export default function Teaching() {
  const [concept, setConcept] = useState('')
  const [level, setLevel] = useState<Level>('intermediate')
  const [lastAction, setLastAction] = useState<Action | null>(null)
  const [result, setResult] = useState<Record<string, unknown> | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const [debouncedConcept, setDebouncedConcept] = useState('')

  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current)
    debounceRef.current = setTimeout(() => {
      if (concept.trim().length > 2) setDebouncedConcept(concept.trim())
    }, 800)
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current)
    }
  }, [concept])

  const runAction = async (action: Action) => {
    if (!concept.trim()) return
    setLoading(true)
    setError(null)
    setLastAction(action)
    setResult(null)
    try {
      let data: Record<string, unknown>
      if (action === 'explain') {
        data = await api.teaching.explain(concept, level)
      } else if (action === 'analogy') {
        data = await api.teaching.analogy(concept)
      } else if (action === 'questions') {
        data = await api.teaching.questions(concept, 5)
      } else if (action === 'exercises') {
        data = await api.teaching.exercises(concept, level, 3)
      } else {
        data = await api.teaching.learningPath(concept, level)
      }
      setResult(data)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }

  const actionButtons: Array<{ key: Action; label: string; icon: ReactNode }> = [
    { key: 'explain', label: 'Explain', icon: <BookOpen size={15} /> },
    { key: 'analogy', label: 'Analogy', icon: <Lightbulb size={15} /> },
    { key: 'questions', label: 'Socratic Questions', icon: <HelpCircle size={15} /> },
    { key: 'exercises', label: 'Exercises', icon: <Dumbbell size={15} /> },
    { key: 'learning-path', label: 'Learning Path', icon: <Map size={15} /> },
  ]

  return (
    <div className="page-content">
      <div className="mb-4">
        <h4 className="page-title mb-0">Teaching Agent</h4>
        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 2 }}>
          AI-powered physics concept explanations, exercises, and learning paths
        </div>
      </div>

      <div className="row g-3">
        {/* ── Main panel (2/3) ─────────────────────────────────────────────── */}
        <div className="col-lg-8">
          {/* Concept input */}
          <div className="card p-3 mb-3">
            <div className="mb-3">
              <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: 6 }}>
                Concept
              </label>
              <input
                className="form-control"
                placeholder="e.g. Quantum entanglement, General relativity, Entropy…"
                value={concept}
                onChange={(e) => setConcept(e.target.value)}
                style={{ fontSize: '1rem' }}
              />
            </div>
            <div>
              <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: 6 }}>
                Level
              </label>
              <select
                className="form-select"
                style={{ maxWidth: 200 }}
                value={level}
                onChange={(e) => setLevel(e.target.value as Level)}
              >
                <option value="beginner">Beginner</option>
                <option value="intermediate">Intermediate</option>
                <option value="advanced">Advanced</option>
                <option value="expert">Expert</option>
              </select>
            </div>
          </div>

          {/* Action buttons */}
          <div className="row g-2 mb-3">
            {actionButtons.map(({ key, label, icon }) => (
              <div key={key} className="col-6 col-sm-4 col-md">
                <button
                  className={`btn w-100 ${lastAction === key && result ? 'btn-primary' : 'btn-ghost'}`}
                  onClick={() => runAction(key)}
                  disabled={loading || !concept.trim()}
                  style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 6, fontSize: '0.82rem' }}
                >
                  {icon}
                  {label}
                </button>
              </div>
            ))}
          </div>

          {/* Results */}
          {loading && (
            <div className="card p-4 text-center" style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
              <div style={{ marginBottom: 8 }}>
                <div
                  style={{
                    width: 32,
                    height: 32,
                    border: '3px solid var(--border)',
                    borderTop: '3px solid var(--accent)',
                    borderRadius: '50%',
                    animation: 'spin 0.8s linear infinite',
                    margin: '0 auto 10px',
                  }}
                />
              </div>
              Generating{' '}
              {lastAction
                ? actionButtons.find((a) => a.key === lastAction)?.label.toLowerCase()
                : ''}
              …
            </div>
          )}

          {error && !loading && (
            <div className="card p-3" style={{ border: '1px solid var(--danger)', background: 'rgba(248,81,73,0.08)' }}>
              <div style={{ color: 'var(--danger)', fontSize: '0.875rem' }}>{error}</div>
            </div>
          )}

          {!loading && result && lastAction && (
            <div className="card p-4">
              <div className="section-title mb-3" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                {actionButtons.find((a) => a.key === lastAction)?.icon}
                {actionButtons.find((a) => a.key === lastAction)?.label}
                {' — '}
                <span style={{ color: 'var(--text-primary)', textTransform: 'none', fontWeight: 500, fontSize: '0.84rem' }}>
                  {concept}
                </span>
              </div>
              <ResultsSection action={lastAction} data={result} />
            </div>
          )}

          {!loading && !result && !error && (
            <div className="empty-state">
              <BookOpen size={36} className="empty-icon" />
              <h5>Ready to Teach</h5>
              <p>Enter a physics concept above and pick an action to get started.</p>
            </div>
          )}
        </div>

        {/* ── Side panels (1/3) ───────────────────────────────────────────── */}
        <div className="col-lg-4">
          <PrerequisitesPanel concept={debouncedConcept} />
          <RelatedPanel
            concept={debouncedConcept}
            onSelect={(c) => setConcept(c)}
          />
        </div>
      </div>
    </div>
  )
}
