import { MathJax } from 'better-react-mathjax'
import type { ReactNode } from 'react'

/**
 * Props for the MathRenderer component.
 *
 * @param children - The rendered React node tree (e.g. output of ReactMarkdown)
 *                   whose text may contain `$...$` (inline) or `$$...$$` (block)
 *                   LaTeX delimiters.
 */
interface MathRendererProps {
  children: ReactNode
}

/**
 * MathRenderer wraps rendered content and applies MathJax typesetting to any
 * LaTeX formulas found in the DOM output.
 *
 * It uses `dynamic` mode so that MathJax scans the wrapped DOM for `$...$`
 * (inline) and `$$...$$` (block) delimiters and replaces them with rendered
 * formulas. The MathJax configuration in `main.tsx` enables these delimiters.
 *
 * Usage:
 * ```tsx
 * <MathRenderer>
 *   <ReactMarkdown>{content}</ReactMarkdown>
 * </MathRenderer>
 * ```
 */
export default function MathRenderer({ children }: MathRendererProps) {
  return (
    <MathJax dynamic>
      {children}
    </MathJax>
  )
}
