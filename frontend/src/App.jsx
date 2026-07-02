import React, { useEffect } from 'react'
import { Routes, Route } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import Sidebar from './components/Sidebar'
import TopBar from './components/TopBar'
import ResearchPage from './pages/ResearchPage'
import UploadPage from './pages/UploadPage'
import PapersPage from './pages/PapersPage'
import HypothesesPage from './pages/HypothesesPage'
import DashboardPage from './pages/DashboardPage'
import TeachingPage from './pages/TeachingPage'
import MathPage from './pages/MathPage'
import SimulationPage from './pages/SimulationPage'
import VerificationPage from './pages/VerificationPage'
import NotebookPage from './pages/NotebookPage'
import ArtifactsPage from './pages/ArtifactsPage'
import KnowledgeGraphPage from './pages/KnowledgeGraphPage'
import PluginsPage from './pages/PluginsPage'
import GuidePage from './pages/GuidePage'
import { useStore } from './utils/store'
import { listProjects } from './utils/api'
import { useWebSocket } from './hooks/useWebSocket'

// Page title map
const PAGE_TITLES = {
  '/': 'Research Chat',
  '/papers': 'Papers Library',
  '/teaching': 'Teaching Agent',
  '/math': 'Math Solver',
  '/simulation': 'Simulation',
  '/verification': 'Verification',
  '/hypotheses': 'Hypotheses',
  '/notebook': 'Research Notebook',
  '/artifacts': 'Artifacts',
  '/knowledge-graph': 'Knowledge Graph',
  '/upload': 'Upload Data',
  '/plugins': 'Plugins',
  '/dashboard': 'Dashboard',
  '/guide': 'User Guide',
}

export default function App() {
  const { sidebarOpen, setProjects } = useStore()
  useWebSocket()

  useEffect(() => {
    listProjects().then(setProjects).catch(console.error)
  }, [])

  return (
    <div className="app-shell">
      <Sidebar />
      <div className={`main-content${sidebarOpen ? '' : ' sidebar-collapsed'}`}>
        <TopBar pageTitles={PAGE_TITLES} />
        <Routes>
          <Route path="/" element={<ResearchPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/papers" element={<PapersPage />} />
          <Route path="/hypotheses" element={<HypothesesPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/teaching" element={<TeachingPage />} />
          <Route path="/math" element={<MathPage />} />
          <Route path="/simulation" element={<SimulationPage />} />
          <Route path="/verification" element={<VerificationPage />} />
          <Route path="/notebook" element={<NotebookPage />} />
          <Route path="/artifacts" element={<ArtifactsPage />} />
          <Route path="/knowledge-graph" element={<KnowledgeGraphPage />} />
          <Route path="/plugins" element={<PluginsPage />} />
          <Route path="/guide" element={<GuidePage />} />
        </Routes>
      </div>
      <Toaster
        position="bottom-right"
        toastOptions={{
          style: {
            background: '#111427',
            color: '#f0f2ff',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: '10px',
            fontSize: '13px',
          },
        }}
      />
    </div>
  )
}
