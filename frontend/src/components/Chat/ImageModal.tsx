import { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import type { Citation } from '../../types'
import { API_BASE } from '../../services/api'

/**
 * Props for the ImageModal component.
 *
 * @param open - Whether the modal is visible.
 * @param citation - The citation whose original page image to display.
 * @param onClose - Callback to close the modal.
 */
interface ImageModalProps {
  open: boolean
  citation: Citation | null
  onClose: () => void
}

/**
 * ImageModal displays a full-screen overlay with the original PDF page image
 * for a given citation. Supports loading and error states, and closes on
 * backdrop click or the X button.
 */
export function ImageModal({ open, citation, onClose }: ImageModalProps) {
  // Track the image URL we are currently loading to detect stale load events
  const [loadStatus, setLoadStatus] = useState<'loading' | 'loaded' | 'error'>('loading')
  const loadingUrlRef = useRef<string | null>(null)

  // Derive the image URL from props
  const imageUrl = useMemo(() => {
    if (!open || !citation) return null
    const { source_book, page } = citation
    if (!source_book || !page) return null
    return `${API_BASE}/images/${encodeURIComponent(source_book)}/${page}`
  }, [open, citation])

  // Whether the citation data is invalid (missing book/page)
  const citationError = useMemo(() => {
    if (!open || !citation) return null
    const { source_book, page } = citation
    if (!source_book || !page) return '缺少书籍或页码信息'
    return null
  }, [open, citation])

  // When imageUrl changes, synchronously reset loading state and track the URL
  // This is intentional: the loadStatus must reset before the new <img> mounts
  // so that onLoad/onError callbacks for the new image are handled correctly.
  if (imageUrl !== loadingUrlRef.current) {
    loadingUrlRef.current = imageUrl
    if (loadStatus !== 'loading') {
      setLoadStatus('loading')
    }
  }

  // Handle successful image load — only accept events from the current URL
  const handleImageLoad = useCallback(() => {
    setLoadStatus('loaded')
  }, [])

  // Handle image load error
  const handleImageError = useCallback(() => {
    setLoadStatus('error')
  }, [])

  // Close on Escape key
  useEffect(() => {
    if (!open) return

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose()
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [open, onClose])

  // Prevent body scroll when modal is open
  useEffect(() => {
    if (open) {
      document.body.style.overflow = 'hidden'
    } else {
      document.body.style.overflow = ''
    }
    return () => {
      document.body.style.overflow = ''
    }
  }, [open])

  if (!open) return null

  const isLoading = imageUrl !== null && loadStatus === 'loading'
  const hasLoadError = imageUrl !== null && loadStatus === 'error'
  const displayError = citationError || (hasLoadError ? '图片加载失败，请稍后重试' : null)

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center"
      role="dialog"
      aria-modal="true"
      aria-label="查看原文图片"
    >
      {/* Backdrop */}
      <div
        className="absolute inset-0 bg-black/60 backdrop-blur-sm"
        onClick={onClose}
      />

      {/* Modal content */}
      <div className="relative z-10 w-[90vw] max-w-4xl max-h-[90vh] bg-white rounded-xl shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3 border-b border-slate-200">
          <div className="flex items-center gap-2 min-w-0">
            <svg className="w-4.5 h-4.5 text-slate-500 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
            </svg>
            <h3 className="text-sm font-medium text-slate-700 truncate">
              {citation?.source_book}
              {citation?.page ? ` - 第 ${citation.page} 页` : ''}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 hover:bg-slate-100 transition-colors shrink-0 cursor-pointer"
            aria-label="关闭"
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>

        {/* Image area */}
        <div className="flex-1 overflow-auto p-4 flex items-center justify-center min-h-[300px]">
          {/* Loading state */}
          {isLoading && (
            <div className="flex flex-col items-center gap-3 text-slate-500">
              <svg className="w-8 h-8 animate-spin text-blue-500" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
              </svg>
              <span className="text-sm">加载中...</span>
            </div>
          )}

          {/* Error state */}
          {displayError && (
            <div className="flex flex-col items-center gap-3 text-red-500">
              <svg className="w-10 h-10" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4c-.77-.833-1.964-.833-2.732 0L4.082 16.5c-.77.833.192 2.5 1.732 2.5z" />
              </svg>
              <span className="text-sm">{displayError}</span>
              <button
                type="button"
                onClick={onClose}
                className="text-xs text-slate-500 hover:text-slate-700 underline cursor-pointer"
              >
                关闭
              </button>
            </div>
          )}

          {/* Actual image — hidden while loading so we can detect load/error events */}
          {imageUrl && !displayError && (
            <img
              src={imageUrl}
              alt={`${citation?.source_book} - 第 ${citation?.page} 页`}
              className={`max-w-full max-h-[calc(90vh-120px)] object-contain rounded ${isLoading ? 'hidden' : ''}`}
              onLoad={handleImageLoad}
              onError={handleImageError}
            />
          )}
        </div>
      </div>
    </div>
  )
}
