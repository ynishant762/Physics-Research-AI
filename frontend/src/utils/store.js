import { create } from 'zustand'

export const useStore = create((set, get) => ({
  // Projects
  projects: [],
  currentProject: null,
  setProjects: (projects) => set({ projects }),
  setCurrentProject: (project) => set({ currentProject: project }),

  // Agent activity
  agentLog: [],
  activeAgents: {},
  addAgentLog: (entry) => set(state => ({
    agentLog: [entry, ...state.agentLog].slice(0, 100)
  })),
  setAgentStatus: (agent, status) => set(state => ({
    activeAgents: { ...state.activeAgents, [agent]: status }
  })),
  clearAgents: () => set({ activeAgents: {}, agentLog: [] }),

  // Streaming text
  streamText: '',
  isStreaming: false,
  appendStream: (token) => set(state => ({ streamText: state.streamText + token })),
  clearStream: () => set({ streamText: '', isStreaming: false }),
  setStreaming: (v) => set({ isStreaming: v }),

  // Research results
  results: null,
  setResults: (results) => set({ results }),

  // Papers
  papers: [],
  setPapers: (papers) => set({ papers }),
  addPapers: (newPapers) => set(state => {
    const existing = new Set(state.papers.map(p => p.title?.toLowerCase()))
    const unique = newPapers.filter(p => !existing.has(p.title?.toLowerCase()))
    return { papers: [...state.papers, ...unique] }
  }),

  // UI
  activeTab: 'research',
  setActiveTab: (tab) => set({ activeTab: tab }),
  sidebarOpen: true,
  toggleSidebar: () => set(state => ({ sidebarOpen: !state.sidebarOpen })),

  // WebSocket
  ws: null,
  wsConnected: false,
  setWs: (ws) => set({ ws }),
  setWsConnected: (v) => set({ wsConnected: v }),

  // Thinking steps (per-agent pipeline tracking)
  thinkingSteps: {},
  addThinkingEvent: (agent, status, message, data) => set(state => {
    const now = Date.now()
    const existing = state.thinkingSteps[agent]
    return {
      thinkingSteps: {
        ...state.thinkingSteps,
        [agent]: {
          agent,
          status,
          messages: existing
            ? [...existing.messages, { message, data, ts: now }]
            : [{ message, data, ts: now }],
          startTime: existing?.startTime ?? (status === 'running' ? now : null),
          endTime: (status === 'done' || status === 'error') ? now : (existing?.endTime ?? null),
        }
      }
    }
  }),
  clearThinking: () => set({ thinkingSteps: {} }),
}))
