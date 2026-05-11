import { useState } from 'react'
import type { Citation } from '../../types'

/**
 * Props for a single CitationCard.
 *
 * @param citation - The citation data to display.
 * @param index - 1-based index for numbering display.
 * @param onViewImage - Optional callback to view the original page/image.
 */
interface CitationCardProps {
  citation: Citation
  index: number
  onViewImage?: (citation: Citation) => void
}

/**
 * CitationCard displays a single reference with collapsible details.
 *
 * **Collapsed state** (default): Shows a one-line summary with index number,
 * book name, and page number.
 *
 * **Expanded state**: Reveals full source info (chapter, section, preview text)
 * and the "查看原文图片" action link.
 */
export function CitationCard({ citation, index, onViewImage }: CitationCardProps) {
  const [expanded, setExpanded] = useState(false)
  const { source_book, chapter, section, page, chunk_type, preview } = citation

  return (
    <div className="rounded-lg border border-gray-200 bg-white overflow-hidden transition-shadow hover:shadow-sm">
      {/* Collapsed header — always visible */}
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full flex items-center gap-2 px-3 py-2.5 text-left cursor-pointer hover:bg-gray-50 transition-colors"
      >
        {/* Index badge */}
        <span className="inline-flex items-center justify-center w-5 h-5 rounded-full bg-blue-100 text-blue-700 text-xs font-semibold shrink-0">
          {index}
        </span>

        {/* One-line summary */}
        <span className="text-sm text-gray-800 truncate flex-1">
          {source_book}
          {chapter ? ` - ${chapter}` : ''}
          {section ? `, ${section}` : ''}
          {page ? `, p.${page}` : ''}
        </span>

        {chunk_type && (
          <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-gray-100 text-gray-600 shrink-0">
            {chunk_type}
          </span>
        )}

        {/* Expand/collapse chevron */}
        <svg
          className={`w-4 h-4 text-gray-400 shrink-0 transition-transform ${expanded ? 'rotate-180' : ''}`}
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
        >
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
        </svg>
      </button>

      {/* Expanded details */}
      {expanded && (
        <div className="px-3 pb-3 pt-1 border-t border-gray-100">
          {/* Source info with icons */}
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-500 mt-2">
            <span className="flex items-center gap-1">
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253"
                />
              </svg>
              {source_book}
            </span>
            {chapter && (
              <span className="flex items-center gap-1">
                <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M4 6h16M4 12h16M4 18h7"
                  />
                </svg>
                {chapter}
              </span>
            )}
            {section && (
              <span className="flex items-center gap-1">
                <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M9 5l7 7-7 7"
                  />
                </svg>
                {section}
              </span>
            )}
            <span className="flex items-center gap-1">
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M7 21h10a2 2 0 002-2V9.414a1 1 0 00-.293-.707l-5.414-5.414A1 1 0 0012.586 3H7a2 2 0 00-2 2v14a2 2 0 002 2z"
                />
              </svg>
              p.{page}
            </span>
          </div>

          {/* Preview text */}
          {preview && (
            <p className="mt-2 text-xs text-gray-500 leading-relaxed">{preview}</p>
          )}

          {/* View original image link — only shown when a handler is provided */}
          {onViewImage && (
            <button
              type="button"
              onClick={() => onViewImage(citation)}
              className="mt-2 inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 hover:text-blue-800 transition-colors cursor-pointer"
            >
              <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"
                />
              </svg>
              查看原文图片
            </button>
          )}
        </div>
      )}
    </div>
  )
}

/**
 * Props for the CitationList component.
 *
 * @param citations - Array of citation objects to display.
 * @param onViewImage - Optional callback to view the original page/image.
 */
interface CitationListProps {
  citations: Citation[]
  onViewImage?: (citation: Citation) => void
}

/**
 * CitationList renders multiple citations with numbered badges.
 * Each citation starts collapsed as a one-line summary and expands on click.
 */
export function CitationList({ citations, onViewImage }: CitationListProps) {
  if (!citations || citations.length === 0) return null

  return (
    <div className="mt-2 pt-2 border-t border-gray-200">
      <p className="text-xs font-medium text-gray-500 mb-1.5">References:</p>
      <div className="flex flex-col gap-1.5">
        {citations.map((citation, index) => (
          <CitationCard
            key={index}
            citation={citation}
            index={index + 1}
            onViewImage={onViewImage}
          />
        ))}
      </div>
    </div>
  )
}
