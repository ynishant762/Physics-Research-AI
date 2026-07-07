import katex from 'katex'

interface KatexRendererProps {
  latex: string
  displayMode?: boolean
  className?: string
}

export default function KatexRenderer({
  latex,
  displayMode = false,
  className,
}: KatexRendererProps) {
  let html: string | null = null

  try {
    html = katex.renderToString(latex, {
      displayMode,
      throwOnError: false,
    })
  } catch {
    // Fallback rendered below
  }

  if (html === null) {
    return <code>{latex}</code>
  }

  if (displayMode) {
    return (
      <div
        className={['katex-block', className].filter(Boolean).join(' ')}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    )
  }

  return (
    <span
      className={className}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
