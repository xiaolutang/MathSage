import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import type { Citation, Message } from '../../types'
import { CodeBlock } from './CodeBlock'
import { CitationList } from './CitationCard'
import MathRenderer from '../Math/MathRenderer'

/**
 * Placeholder handler for viewing original citation images.
 * Logs the citation to the console. Will be replaced with actual image
 * viewer logic in a future task (e.g. modal/lightbox component).
 */
function handleViewImage(citation: Citation) {
  // TODO: Replace with actual image viewer modal when F007 is implemented
  console.log('[CitationCard] View original image requested:', citation)
}

/**
 * MessageItem renders a single chat message with appropriate styling.
 *
 * User messages appear right-aligned with blue background.
 * Assistant messages appear left-aligned with white background, supporting
 * Markdown rendering, LaTeX math formulas via MathJax, and citation cards.
 */
export function MessageItem({ message }: { message: Message }) {
  const isUser = message.role === 'user'

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-4`}>
      <div
        className={`max-w-[80%] rounded-2xl px-4 py-3 ${
          isUser
            ? 'bg-blue-600 text-white'
            : 'bg-white text-gray-800 border border-gray-200 shadow-sm'
        }`}
      >
        {/* Message content */}
        {isUser ? (
          <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">
            {message.content}
          </p>
        ) : (
          <div className="prose prose-sm max-w-none prose-headings:mt-3 prose-headings:mb-1.5 prose-p:my-1.5 prose-ul:my-1.5 prose-ol:my-1.5 prose-li:my-0.5 prose-pre:my-0">
            <MathRenderer>
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  code({ className, children, ...props }) {
                    const match = /language-(\w+)/.exec(className || '')
                    const isInline = !match && !className
                    if (isInline) {
                      return (
                        <code
                          className={`px-1.5 py-0.5 rounded text-xs font-mono ${
                            isUser ? 'bg-blue-500' : 'bg-gray-100 text-gray-800'
                          }`}
                          {...props}
                        >
                          {children}
                        </code>
                      )
                    }
                    return (
                      <CodeBlock language={match?.[1]}>
                        {String(children).replace(/\n$/, '')}
                      </CodeBlock>
                    )
                  },
                }}
              >
                {message.content}
              </ReactMarkdown>
            </MathRenderer>
          </div>
        )}

        {/* Citations */}
        {!isUser && message.citations && message.citations.length > 0 && (
          <CitationList citations={message.citations} onViewImage={handleViewImage} />
        )}
      </div>
    </div>
  )
}
