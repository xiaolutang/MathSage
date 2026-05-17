import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { BookOpen, FileText, Image as ImageIcon, ChevronDown, Hash } from 'lucide-react'
import type { Citation } from '../../types'

/**
 * Props for a single CitationCard.
 */
interface CitationCardProps {
  citation: Citation
  index: number
  onViewImage?: (citation: Citation) => void
}

/**
 * CitationCard displays a single reference with collapsible details.
 */
export function CitationCard({ citation, index, onViewImage }: CitationCardProps) {
  const [expanded, setExpanded] = useState(false)
  const { source_book, chapter, section, page, chunk_type, preview } = citation

  return (
    <div className="academic-card overflow-hidden transition-all duration-200 hover:shadow-md border-slate-200">
      {/* Collapsed header — always visible */}
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full flex items-center gap-2.5 px-3 py-2 text-left cursor-pointer hover:bg-slate-50/80 transition-colors"
      >
        {/* Index badge */}
        <span className="inline-flex items-center justify-center w-5 h-5 rounded-lg bg-slate-100 text-slate-500 text-[10px] font-bold shrink-0 border border-slate-200">
          {index}
        </span>

        {/* One-line summary */}
        <span className="text-xs font-medium text-slate-700 truncate flex-1">
          {source_book}
          {chapter ? ` · ${chapter}` : ''}
          {page ? ` · p.${page}` : ''}
        </span>

        {chunk_type && (
          <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium bg-blue-50 text-blue-600 border border-blue-100 shrink-0">
            {chunk_type}
          </span>
        )}

        {/* Expand/collapse chevron */}
        <ChevronDown
          className={`w-3.5 h-3.5 text-slate-400 shrink-0 transition-transform duration-200 ${expanded ? 'rotate-180' : ''}`}
        />
      </button>

      {/* Expanded details */}
      {expanded && (
        <div className="px-3 pb-3 pt-2 border-t border-slate-100 bg-slate-50/30">
          {/* Source info with icons */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mb-2">
            <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
              <BookOpen className="w-3.5 h-3.5 text-slate-400" />
              <span className="truncate">{source_book}</span>
            </div>
            <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
              <FileText className="w-3.5 h-3.5 text-slate-400" />
              <span>Page {page}</span>
            </div>
            {chapter && (
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                <Hash className="w-3.5 h-3.5 text-slate-400" />
                <span className="truncate">{chapter}</span>
              </div>
            )}
            {section && (
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                <Hash className="w-3.5 h-3.5 text-slate-400" />
                <span className="truncate">{section}</span>
              </div>
            )}
          </div>

          {/* Preview text */}
          {preview && (
            <div className="relative">
              <p className="text-[11px] text-slate-600 leading-relaxed pl-3 border-l-2 border-slate-200 py-0.5 italic">
                "{preview}"
              </p>
            </div>
          )}

          {/* View original image link */}
          {onViewImage && (
            <button
              type="button"
              onClick={() => onViewImage(citation)}
              className="mt-3 inline-flex items-center gap-1.5 px-2 py-1 rounded-md bg-white border border-slate-200 text-[10px] font-semibold text-slate-600 hover:text-blue-600 hover:border-blue-200 hover:bg-blue-50 transition-all cursor-pointer shadow-sm"
            >
              <ImageIcon className="w-3 h-3" />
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
 */
interface CitationListProps {
  citations: Citation[]
  onViewImage?: (citation: Citation) => void
}

/**
 * CitationList renders multiple citations with an outer collapsible container.
 * Default collapsed, click to expand. Each card retains its own expand/collapse.
 */
export function CitationList({ citations, onViewImage }: CitationListProps) {
  const [open, setOpen] = useState(false)
  if (!citations || citations.length === 0) return null

  return (
    <div className="mt-3 pt-3 border-t border-slate-100">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg cursor-pointer group hover:bg-slate-50 transition-all"
      >
        <span className="text-sm">📚</span>
        <span className="text-[11px] font-bold text-slate-500 uppercase tracking-wider group-hover:text-slate-700 transition-colors">
          参考资料 ({citations.length})
        </span>
        <ChevronDown
          className={`w-3.5 h-3.5 text-slate-400 ml-auto transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
        />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25, ease: 'easeOut' }}
            className="overflow-hidden"
          >
            <div className="flex flex-col gap-2 mt-2 pb-1">
              {citations.map((citation, index) => (
                <CitationCard
                  key={index}
                  citation={citation}
                  index={index + 1}
                  onViewImage={onViewImage}
                />
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

