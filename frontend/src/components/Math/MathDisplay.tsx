import { MathJax } from 'better-react-mathjax'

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
 * MathDisplay renders a single LaTeX formula using MathJax.
 *
 * Supports two rendering modes:
 * - **block**: Wraps the formula in `$$...$$` for standalone display equations.
 * - **inline**: Wraps the formula in `$...$` for inline math embedded within text.
 *
 * For rendering mixed content (text with embedded formulas), use `MathRenderer` instead.
 *
 * This component relies on the `MathJaxContext` provider set up at the app root (see `main.tsx`).
 */
export default function MathDisplay({ latex, displayMode = 'block' }: MathDisplayProps) {
  const delimiter = displayMode === 'inline' ? '$' : '$$'

  return (
    <MathJax dynamic inline={displayMode === 'inline'}>
      {`${delimiter}${latex}${delimiter}`}
    </MathJax>
  )
}
