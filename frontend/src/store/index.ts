import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Theme, Project } from '@/types'

interface ThemeStore {
  theme: Theme
  setTheme: (t: Theme) => void
}

export const useThemeStore = create<ThemeStore>()(
  persist(
    (set) => ({
      theme: 'slate-ion',
      setTheme: (theme) => {
        document.documentElement.setAttribute('data-theme', theme)
        set({ theme })
      },
    }),
    { name: 'pai-theme' },
  ),
)

interface ProjectStore {
  activeProject: Project | null
  projects: Project[]
  setActiveProject: (p: Project | null) => void
  setProjects: (ps: Project[]) => void
}

export const useProjectStore = create<ProjectStore>()((set) => ({
  activeProject: null,
  projects: [],
  setActiveProject: (activeProject) => set({ activeProject }),
  setProjects: (projects) => set({ projects }),
}))

interface SidebarStore {
  collapsed: boolean
  toggle: () => void
}

export const useSidebarStore = create<SidebarStore>()((set) => ({
  collapsed: false,
  toggle: () => set((s) => ({ collapsed: !s.collapsed })),
}))
