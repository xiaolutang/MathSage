import { useRef, useEffect } from 'react'
import hljs from 'highlight.js'

/**
 * CodeBlock renders a syntax-highlighted code block using highlight.js.
 *
 * @param language - Optional language identifier for syntax highlighting.
 * @param children - The code content to display.
 */
export function CodeBlock({ language, children }: { language?: string; children: string }) {
  const codeRef = useRef<HTMLElement>(null)

  useEffect(() => {
    if (codeRef.current) {
      hljs.highlightElement(codeRef.current)
    }
  }, [children])

  return (
    <div className="relative group my-2">
      <div className="bg-slate-900 rounded-lg overflow-hidden">
        {language && (
          <div className="flex items-center justify-between px-4 py-1.5 bg-slate-800 text-slate-400 text-xs">
            <span>{language}</span>
          </div>
        )}
        <pre className="p-4 overflow-x-auto text-sm">
          <code ref={codeRef} className={language ? `language-${language}` : ''}>
            {children}
          </code>
        </pre>
      </div>
    </div>
  )
}
