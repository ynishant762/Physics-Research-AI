import { useThemeStore } from '@/store'
import type { Theme } from '@/types'

interface Swatch {
  id: Theme
  color: string
  label: string
}

const SWATCHES: Swatch[] = [
  { id: 'slate-ion',       color: '#58a6ff', label: 'Slate Ion' },
  { id: 'obsidian-green',  color: '#00e676', label: 'Obsidian Green' },
  { id: 'graphite-violet', color: '#a855f7', label: 'Graphite Violet' },
  { id: 'deep-space',      color: '#ff6b6b', label: 'Deep Space' },
]

export default function ThemeToggle() {
  const { theme, setTheme } = useThemeStore()

  return (
    <div
      style={{ display: 'flex', alignItems: 'center', gap: '6px' }}
      title="Switch theme"
    >
      {SWATCHES.map((swatch) => (
        <div
          key={swatch.id}
          className={`theme-swatch${theme === swatch.id ? ' active' : ''}`}
          style={{ background: swatch.color }}
          title={swatch.label}
          role="button"
          aria-label={`Switch to ${swatch.label} theme`}
          aria-pressed={theme === swatch.id}
          onClick={() => setTheme(swatch.id)}
        />
      ))}
    </div>
  )
}
