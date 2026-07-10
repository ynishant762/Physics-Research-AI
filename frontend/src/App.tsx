import { Component, type ReactNode, type ErrorInfo } from 'react'
import { Routes, Route, Navigate } from 'react-router-dom'
import Shell from '@/components/layout/Shell'

class PageErrorBoundary extends Component<
  { children: ReactNode },
  { error: Error | null }
> {
  state = { error: null }
  static getDerivedStateFromError(error: Error) { return { error } }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[PageErrorBoundary]', error, info)
  }
  render() {
    if (this.state.error) {
      return (
        <div style={{
          display: 'flex', flexDirection: 'column', alignItems: 'center',
          justifyContent: 'center', height: '100%', gap: 12, padding: 32,
        }}>
          <div style={{ fontSize: '1.5rem', opacity: 0.3 }}>⚠</div>
          <h5 style={{ color: 'var(--text-secondary)', margin: 0 }}>
            Page error
          </h5>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.84rem', margin: 0 }}>
            {(this.state.error as Error).message}
          </p>
          <button
            className="btn btn-ghost btn-sm"
            onClick={() => this.setState({ error: null })}
          >
            Retry
          </button>
        </div>
      )
    }
    return this.props.children
  }
}
import Dashboard      from '@/pages/Dashboard'
import Research       from '@/pages/Research'
import Papers         from '@/pages/Papers'
import Teaching       from '@/pages/Teaching'
import MathSolver     from '@/pages/MathSolver'
import Simulation     from '@/pages/Simulation'
import Verification   from '@/pages/Verification'
import Hypotheses     from '@/pages/Hypotheses'
import Notebook       from '@/pages/Notebook'
import Upload         from '@/pages/Upload'
import Settings       from '@/pages/Settings'
import KnowledgeGraph from '@/pages/KnowledgeGraph'
import Ask            from '@/pages/Ask'
import Contradictions from '@/pages/Contradictions'
import Temporal       from '@/pages/Temporal'
import Analogies      from '@/pages/Analogies'
import ActiveLearning from '@/pages/ActiveLearning'
import Equations        from '@/pages/Equations'
import Reproducibility  from '@/pages/Reproducibility'
import Pipeline         from '@/pages/Pipeline'

export default function App() {
  return (
    <Shell>
      <PageErrorBoundary>
      <Routes>
        <Route path="/"                element={<Navigate to="/dashboard" replace />} />
        <Route path="/dashboard"       element={<Dashboard />} />
        <Route path="/research"        element={<Research />} />
        <Route path="/ask"             element={<Ask />} />
        <Route path="/papers"          element={<Papers />} />
        <Route path="/teaching"        element={<Teaching />} />
        <Route path="/math"            element={<MathSolver />} />
        <Route path="/simulation"      element={<Simulation />} />
        <Route path="/verification"    element={<Verification />} />
        <Route path="/hypotheses"      element={<Hypotheses />} />
        <Route path="/notebook"        element={<Notebook />} />
        <Route path="/upload"          element={<Upload />} />
        <Route path="/knowledge"       element={<KnowledgeGraph />} />
        <Route path="/contradictions"  element={<Contradictions />} />
        <Route path="/temporal"        element={<Temporal />} />
        <Route path="/analogies"       element={<Analogies />} />
        <Route path="/active-learning" element={<ActiveLearning />} />
        <Route path="/equations"        element={<Equations />} />
        <Route path="/reproducibility" element={<Reproducibility />} />
        <Route path="/pipeline"        element={<Pipeline />} />
        <Route path="/settings"        element={<Settings />} />
        <Route path="*"                element={<Navigate to="/dashboard" replace />} />
      </Routes>
      </PageErrorBoundary>
    </Shell>
  )
}
