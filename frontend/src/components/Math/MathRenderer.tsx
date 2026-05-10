import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import type { ReactNode } from 'react'
import 'katex/dist/katex.min.css'

/**
 * Props for the MathRenderer component.
 *
 * @param children - Alternatively, raw markdown string via `raw` prop.
 * @param raw - Raw markdown string to render (preferred).
 */
interface MathRendererProps {
  children?: ReactNode
  raw?: string
}

/**
 * MathRenderer renders markdown with LaTeX math support via KaTeX.
 *
 * Uses remark-math to parse `$...$` (inline) and `$$...$$` (display) math,
 * then rehype-katex to render them. This avoids the ReactMarkdown vs MathJax
 * conflict where ReactMarkdown breaks apart LaTeX delimiters containing
 * Markdown special characters like `{}`, `_`, `*`.
 */
export default function MathRenderer({ children, raw }: MathRendererProps) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex]}
    >
      {raw ?? (typeof children === 'string' ? children : '')}
    </ReactMarkdown>
  )
}
