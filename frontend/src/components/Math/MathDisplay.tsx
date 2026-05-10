import katex from 'katex'
import 'katex/dist/katex.min.css'

/**
 * Props for the MathDisplay component.
 *
 * @param latex - The LaTeX string to render (without delimiters).
 * @param displayMode - 'block' for display math ($$...$$), 'inline' for inline math ($...$).
 *                      Defaults to 'block'.
 */
interface MathDisplayProps {
  latex: string
  displayMode?: 'block' | 'inline'
}

/**
 * MathDisplay renders a single LaTeX formula using KaTeX.
 *
 * Supports two rendering modes:
 * - **block**: Standalone display equations.
 * - **inline**: Inline math embedded within text.
 *
 * For rendering mixed content (text with embedded formulas), use `MathRenderer` instead.
 */
export default function MathDisplay({ latex, displayMode = 'block' }: MathDisplayProps) {
  const html = katex.renderToString(latex, {
    displayMode: displayMode === 'block',
    throwOnError: false,
  })

  return <span dangerouslySetInnerHTML={{ __html: html }} />
}
