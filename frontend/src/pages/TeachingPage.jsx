import React, { useState, useEffect, useRef } from 'react'
import {
  GraduationCap, Sparkles, BookOpen, GitBranch, List, AlertTriangle,
  Clock, ChevronDown, ChevronUp, Loader2, Dumbbell, BookOpenCheck, CheckCircle2,
} from 'lucide-react'
import { explainConcept, getLessonPlan, generateExercises, getSocraticQuestions } from '../utils/api'
import toast from 'react-hot-toast'

const LEVELS = ['Beginner', 'Undergraduate', 'Graduate', 'Expert']

// Map display labels → backend values
const LEVEL_MAP = {
  Beginner: 'beginner',
  Undergraduate: 'intermediate',
  Graduate: 'advanced',
  Expert: 'expert',
}

function LoadingCard({ elapsed }) {
  const messages = [
    'Consulting the teaching agent…',
    'Preparing explanation…',
    'Structuring concepts…',
    'Almost ready…',
  ]
  const msg = messages[Math.min(Math.floor(elapsed / 8), messages.length - 1)]
  return (
    <div className="card animate-fadeIn">
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
        <Clock size={14} style={{ color: 'var(--accent)' }} />
        <span style={{ fontSize: 12, color: 'var(--text-muted)', fontFamily: 'var(--mono)' }}>{elapsed}s</span>
        <span style={{ fontSize: 13, color: 'var(--text-secondary)' }}>{msg}</span>
      </div>
      <div className="skeleton-line wide" style={{ marginBottom: 12 }} />
      <div className="skeleton-line mid" style={{ marginBottom: 8 }} />
      <div className="skeleton-line wide" style={{ marginBottom: 8 }} />
      <div className="skeleton-line short" />
    </div>
  )
}

function SkeletonLoader() {
  return (
    <div className="card animate-fadeIn">
      <div className="skeleton-line wide" style={{ marginBottom: 12 }} />
      <div className="skeleton-line mid" style={{ marginBottom: 8 }} />
      <div className="skeleton-line wide" style={{ marginBottom: 8 }} />
      <div className="skeleton-line short" />
    </div>
  )
}

// ── Interactive lesson section ─────────────────────────────────────────────────

function ExerciseCard({ ex, index }) {
  const [showAnswer, setShowAnswer] = useState(false)
  return (
    <div style={{ background: 'var(--bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border)', overflow: 'hidden' }}>
      <div style={{ padding: '12px 14px' }}>
        <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
          <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--accent)', fontFamily: 'var(--mono)' }}>Q{index + 1}</span>
          {ex.difficulty && <span className="badge badge-gray">{ex.difficulty}</span>}
        </div>
        <p style={{ fontSize: 13, color: 'var(--text-primary)', lineHeight: 1.6 }}>{ex.problem || ex.question}</p>
        {ex.hints?.length > 0 && (
          <div style={{ marginTop: 8 }}>
            {ex.hints.map((h, i) => (
              <p key={i} style={{ fontSize: 11.5, color: 'var(--yellow)', marginTop: 3 }}>💡 {h}</p>
            ))}
          </div>
        )}
      </div>
      {(ex.solution || ex.answer) && (
        <div style={{ borderTop: '1px solid var(--border)' }}>
          <button
            onClick={() => setShowAnswer(s => !s)}
            style={{ width: '100%', padding: '8px 14px', background: 'none', border: 'none', cursor: 'pointer', display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text-muted)' }}
          >
            <CheckCircle2 size={12} color="var(--green)" />
            {showAnswer ? 'Hide answer' : 'Show answer'}
            {showAnswer ? <ChevronUp size={11} style={{ marginLeft: 'auto' }} /> : <ChevronDown size={11} style={{ marginLeft: 'auto' }} />}
          </button>
          {showAnswer && (
            <div style={{ padding: '10px 14px', background: 'rgba(52,211,153,0.05)', borderTop: '1px solid rgba(52,211,153,0.15)' }}>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6 }}>{ex.solution || ex.answer}</p>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function LessonSection({ sec, index, level, topic }) {
  const [open, setOpen] = useState(index === 0)
  const [explainLoading, setExplainLoading] = useState(false)
  const [exerciseLoading, setExerciseLoading] = useState(false)
  const [explanation, setExplanation] = useState(null)
  const [exercises, setExercises] = useState(null)

  const handleExplain = async () => {
    if (explanation) { setOpen(true); return }
    setExplainLoading(true)
    try {
      const data = await explainConcept(sec.title, level)
      setExplanation(data)
      setOpen(true)
    } catch { toast.error('Could not load explanation') }
    finally { setExplainLoading(false) }
  }

  const handleExercises = async () => {
    if (exercises) return
    setExerciseLoading(true)
    try {
      const data = await generateExercises(sec.title || topic, level, 3)
      setExercises(data?.exercises || [])
    } catch { toast.error('Could not generate exercises') }
    finally { setExerciseLoading(false) }
  }

  const sectionColors = ['#4f7cff', '#34d399', '#fbbf24', '#a78bfa', '#fb923c', '#22d3ee']
  const color = sectionColors[index % sectionColors.length]

  return (
    <div style={{ borderRadius: 'var(--radius-sm)', border: '1px solid var(--border)', overflow: 'hidden', background: 'var(--bg-card)' }}>
      {/* Header */}
      <div
        style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '13px 16px', cursor: 'pointer', borderLeft: `3px solid ${color}` }}
        onClick={() => setOpen(o => !o)}
      >
        <div style={{ width: 24, height: 24, borderRadius: '50%', background: `${color}22`, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
          <span style={{ fontSize: 11, fontWeight: 700, color }}>{index + 1}</span>
        </div>
        <span style={{ flex: 1, fontSize: 13.5, fontWeight: 600, color: 'var(--text-primary)' }}>{sec.title}</span>
        {sec.duration && <span className="badge badge-gray">{sec.duration} min</span>}
        {open ? <ChevronUp size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} /> : <ChevronDown size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />}
      </div>

      {open && (
        <div style={{ padding: '12px 16px 16px', borderTop: '1px solid var(--border)' }}>
          {/* Overview */}
          <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.7, marginBottom: 14 }}>{sec.content}</p>

          {/* Action buttons */}
          <div style={{ display: 'flex', gap: 8, marginBottom: 16, flexWrap: 'wrap' }}>
            <button
              className="btn btn-secondary btn-sm"
              onClick={handleExplain}
              disabled={explainLoading}
              style={{ display: 'flex', alignItems: 'center', gap: 5 }}
            >
              {explainLoading
                ? <><Loader2 size={11} style={{ animation: 'spin 0.8s linear infinite' }} /> Loading...</>
                : <><BookOpenCheck size={12} /> {explanation ? 'Re-read explanation' : 'Full explanation'}</>
              }
            </button>
            <button
              className="btn btn-secondary btn-sm"
              onClick={handleExercises}
              disabled={exerciseLoading}
              style={{ display: 'flex', alignItems: 'center', gap: 5 }}
            >
              {exerciseLoading
                ? <><Loader2 size={11} style={{ animation: 'spin 0.8s linear infinite' }} /> Generating...</>
                : <><Dumbbell size={12} /> {exercises ? 'Practice problems' : 'Generate practice'}</>
              }
            </button>
          </div>

          {/* Explanation */}
          {explanation && (
            <div style={{ marginBottom: 14, padding: '12px 14px', background: 'rgba(79,124,255,0.05)', borderRadius: 'var(--radius-sm)', border: '1px solid rgba(79,124,255,0.15)' }}>
              <div style={{ fontSize: 11, color: 'var(--accent)', fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase', marginBottom: 8 }}>Explanation</div>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.7 }}>{explanation.explanation}</p>
              {explanation.analogy && (
                <p style={{ fontSize: 12, color: 'var(--yellow)', marginTop: 10 }}>💡 Analogy: {explanation.analogy}</p>
              )}
              {explanation.key_points?.length > 0 && (
                <div style={{ marginTop: 10 }}>
                  {explanation.key_points.map((pt, i) => (
                    <p key={i} style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4 }}>• {pt}</p>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Exercises */}
          {exercises?.length > 0 && (
            <div>
              <div style={{ fontSize: 11, color: 'var(--green)', fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase', marginBottom: 8 }}>Practice Problems</div>
              <div className="space-y-sm">
                {exercises.map((ex, i) => <ExerciseCard key={i} ex={ex} index={i} />)}
              </div>
            </div>
          )}
          {exercises?.length === 0 && !exerciseLoading && (
            <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>No exercises generated. Try again.</p>
          )}
        </div>
      )}
    </div>
  )
}

function LessonPlanView({ result, level, topic, duration, displayLevel }) {
  return (
    <div className="animate-slideUp space-y">
      {/* Header card */}
      <div className="card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16, paddingBottom: 14, borderBottom: '1px solid var(--border)' }}>
          <List size={18} color="var(--accent)" />
          <h2 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', flex: 1 }}>
            {result.title || topic}
          </h2>
          <span className="badge badge-accent">{displayLevel}</span>
          <span className="badge badge-gray">{duration} min</span>
        </div>

        {result.objectives?.length > 0 && (
          <div style={{ marginBottom: result.materials?.length ? 16 : 0 }}>
            <div className="section-label">Learning Objectives</div>
            <ul style={{ listStyle: 'none', padding: 0, margin: 0 }}>
              {result.objectives.map((obj, i) => (
                <li key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: 13, color: 'var(--text-secondary)', marginBottom: 6 }}>
                  <span style={{ color: 'var(--green)', fontWeight: 700, flexShrink: 0, marginTop: 1 }}>{i + 1}.</span>
                  {obj}
                </li>
              ))}
            </ul>
          </div>
        )}

        {result.materials?.length > 0 && (
          <div>
            <div className="section-label">Materials Needed</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {result.materials.map((m, i) => <span key={i} className="tag">{m}</span>)}
            </div>
          </div>
        )}
      </div>

      {/* Interactive sections */}
      {result.sections?.length > 0 && (
        <div>
          <div className="section-label">Lesson Sections — click to explore</div>
          <div className="space-y">
            {result.sections.map((sec, i) => (
              <LessonSection key={i} sec={sec} index={i} level={level} topic={topic} />
            ))}
          </div>
        </div>
      )}

      {/* Assessment */}
      {result.assessment && (
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
            <CheckCircle2 size={14} color="var(--green)" />
            <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>Assessment</span>
          </div>
          <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6 }}>{result.assessment}</p>
        </div>
      )}

      {!result.sections && result.plan && (
        <div className="card">
          <pre style={{ fontSize: 13, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap', lineHeight: 1.7 }}>
            {typeof result.plan === 'string' ? result.plan : JSON.stringify(result, null, 2)}
          </pre>
        </div>
      )}
    </div>
  )
}

export default function TeachingPage() {
  const [activeTab, setActiveTab] = useState('explain')
  const [level, setLevel] = useState('Undergraduate')
  const [concept, setConcept] = useState('')
  const [topic, setTopic] = useState('')
  const [duration, setDuration] = useState(60)
  const [loading, setLoading] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [lessonResult, setLessonResult] = useState(null)
  const timerRef = useRef(null)

  const startTimer = () => {
    setElapsed(0)
    timerRef.current = setInterval(() => setElapsed(s => s + 1), 1000)
  }
  const stopTimer = () => clearInterval(timerRef.current)

  const handleExplain = async () => {
    if (!concept.trim()) { toast.error('Enter a concept'); return }
    setLoading(true); setError(null); setResult(null); startTimer()
    try {
      const data = await explainConcept(concept, LEVEL_MAP[level] || 'intermediate')
      setResult(data)
    } catch (e) {
      const detail = e.response?.data?.detail || e.message || 'Failed to get explanation'
      setError(detail)
    } finally {
      setLoading(false); stopTimer()
    }
  }

  const handleLessonPlan = async () => {
    if (!topic.trim()) { toast.error('Enter a topic'); return }
    setLoading(true); setError(null); setLessonResult(null); startTimer()
    try {
      const data = await getLessonPlan(topic, LEVEL_MAP[level] || 'intermediate', duration)
      setLessonResult(data)
    } catch (e) {
      const detail = e.response?.data?.detail || e.message || 'Failed to generate lesson plan'
      setError(detail)
    } finally {
      setLoading(false); stopTimer()
    }
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1 className="page-title">Teaching <span>Agent</span></h1>
        <p className="page-subtitle">Get physics concepts explained at your level, with lesson plans</p>
      </div>

      {/* Level selector */}
      <div className="card mb-6">
        <label className="form-label">Knowledge Level</label>
        <div className="pill-tabs mb-6">
          {LEVELS.map(l => (
            <button key={l} className={`pill-tab${level === l ? ' active' : ''}`} onClick={() => setLevel(l)}>
              {l}
            </button>
          ))}
        </div>

        <div className="tabs" style={{ borderBottom: 'none', marginBottom: 16 }}>
          <button className={`tab${activeTab === 'explain' ? ' active' : ''}`} onClick={() => setActiveTab('explain')}>
            <BookOpen size={13} /> Explanation
          </button>
          <button className={`tab${activeTab === 'lesson' ? ' active' : ''}`} onClick={() => setActiveTab('lesson')}>
            <List size={13} /> Lesson Plan
          </button>
        </div>

        {activeTab === 'explain' && (
          <div>
            <div className="form-group">
              <label className="form-label">Physics Concept</label>
              <div className="form-row">
                <input
                  className="input"
                  placeholder="e.g. Quantum entanglement, Schrödinger equation, Black hole thermodynamics..."
                  value={concept}
                  onChange={e => setConcept(e.target.value)}
                  onKeyDown={e => e.key === 'Enter' && handleExplain()}
                />
                <button className="btn btn-primary" style={{ flexShrink: 0 }} onClick={handleExplain} disabled={loading || !concept.trim()}>
                  {loading ? 'Thinking...' : <><Sparkles size={14} /> Explain</>}
                </button>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'lesson' && (
          <div>
            <div className="form-group">
              <label className="form-label">Topic</label>
              <input
                className="input"
                placeholder="e.g. Introduction to Quantum Mechanics, Special Relativity..."
                value={topic}
                onChange={e => setTopic(e.target.value)}
              />
            </div>
            <div className="form-group">
              <label className="form-label">Duration (minutes)</label>
              <input
                className="input"
                type="number"
                min="15"
                max="240"
                style={{ maxWidth: 140 }}
                value={duration}
                onChange={e => setDuration(Number(e.target.value))}
              />
            </div>
            <button className="btn btn-primary" onClick={handleLessonPlan} disabled={loading || !topic.trim()}>
              {loading ? 'Generating...' : <><List size={14} /> Generate Lesson Plan</>}
            </button>
          </div>
        )}
      </div>

      {/* Loading */}
      {loading && <LoadingCard elapsed={elapsed} />}

      {/* Error */}
      {error && !loading && (
        <div className="error-card">
          <AlertTriangle size={20} />
          <p>{error}</p>
          <button className="btn btn-secondary btn-sm" onClick={activeTab === 'explain' ? handleExplain : handleLessonPlan}>
            Retry
          </button>
        </div>
      )}

      {/* Explanation result */}
      {!loading && !error && result && activeTab === 'explain' && (
        <div className="animate-slideUp space-y">
          <div className="card">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
              <GraduationCap size={18} color="var(--accent)" />
              <h2 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)' }}>
                {result.concept || concept}
              </h2>
              <span className="badge badge-accent" style={{ marginLeft: 'auto' }}>{level}</span>
            </div>
            <p style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.8 }}>
              {result.explanation}
            </p>
          </div>

          {result.prerequisites?.length > 0 && (
            <div className="card">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                <BookOpen size={15} color="var(--purple)" />
                <h3 style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-primary)' }}>Prerequisites</h3>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                {result.prerequisites.map((p, i) => (
                  <span key={i} className="badge badge-purple">{p}</span>
                ))}
              </div>
            </div>
          )}

          {result.related_equations?.length > 0 && (
            <div className="card">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
                <GitBranch size={15} color="var(--cyan)" />
                <h3 style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-primary)' }}>Related Equations</h3>
              </div>
              <div className="space-y-sm">
                {result.related_equations.map((eq, i) => (
                  <div key={i} className="code-block">{eq}</div>
                ))}
              </div>
            </div>
          )}

          {result.concept_map && (
            <div className="card">
              <div style={{ marginBottom: 10, fontSize: 14, fontWeight: 600, color: 'var(--text-primary)' }}>Concept Map</div>
              <pre style={{ fontSize: 12, color: 'var(--text-secondary)', fontFamily: 'var(--mono)', whiteSpace: 'pre-wrap', lineHeight: 1.7 }}>
                {typeof result.concept_map === 'string' ? result.concept_map : JSON.stringify(result.concept_map, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}

      {/* Lesson plan result */}
      {!loading && !error && lessonResult && activeTab === 'lesson' && (
        <LessonPlanView result={lessonResult} level={LEVEL_MAP[level] || 'intermediate'} topic={topic} duration={duration} displayLevel={level} />
      )}

      {!loading && !error && !result && !lessonResult && (
        <div className="card">
          <div className="empty-state">
            <GraduationCap size={36} className="empty-state-icon" />
            <div className="empty-state-title">Ready to teach</div>
            <div className="empty-state-desc">Enter a physics concept and select your knowledge level to get a tailored explanation.</div>
          </div>
        </div>
      )}
    </div>
  )
}
