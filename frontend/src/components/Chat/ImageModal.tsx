import { useState, useEffect, useCallback, useMemo, useRef } from 'react'
import { X, Image as ImageIcon, Loader2, AlertTriangle, Maximize2 } from 'lucide-react'
import type { Citation } from '../../types'
import { API_BASE } from '../../services/api'

/**
 * Props for the ImageModal component.
 */
interface ImageModalProps {
  open: boolean
  citation: Citation | null
  onClose: () => void
}

/**
 * ImageModal displays a full-screen overlay with the original PDF page image.
 */
export function ImageModal({ open, citation, onClose }: ImageModalProps) {
  const [loadStatus, setLoadStatus] = useState<'loading' | 'loaded' | 'error'>('loading')
  const loadingUrlRef = useRef<string | null>(null)

  const imageUrl = useMemo(() => {
    if (!open || !citation) return null
    const { source_book, page } = citation
    if (!source_book || !page) return null
    return `${API_BASE}/images/${encodeURIComponent(source_book)}/${page}`
  }, [open, citation])

  const citationError = useMemo(() => {
    if (!open || !citation) return null
    const { source_book, page } = citation
    if (!source_book || !page) return '缺少书籍或页码信息'
    return null
  }, [open, citation])

  if (imageUrl !== loadingUrlRef.current) {
    loadingUrlRef.current = imageUrl
    if (loadStatus !== 'loading') {
      setLoadStatus('loading')
    }
  }

  const handleImageLoad = useCallback(() => {
    setLoadStatus('loaded')
  }, [])

  const handleImageError = useCallback(() => {
    setLoadStatus('error')
  }, [])

  useEffect(() => {
    if (!open) return
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [open, onClose])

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
      className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label="查看原文图片"
    >
      {/* Backdrop */}
      <div
        className="absolute inset-0 bg-slate-900/40 backdrop-blur-md transition-opacity duration-300"
        onClick={onClose}
      />

      {/* Modal content */}
      <div className="relative z-10 w-full max-w-5xl max-h-full bg-white rounded-2xl shadow-2xl flex flex-col overflow-hidden border border-slate-200 animate-in fade-in zoom-in duration-200">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-100 bg-slate-50/50">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="p-1.5 rounded-lg bg-blue-50 text-blue-600">
              <ImageIcon className="w-4 h-4" />
            </div>
            <div className="flex flex-col min-w-0">
              <h3 className="text-sm font-semibold text-slate-800 truncate leading-tight">
                {citation?.source_book}
              </h3>
              <p className="text-[11px] text-slate-500 font-medium">
                {citation?.page ? `第 ${citation.page} 页` : '原文图片'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              className="p-2 rounded-xl text-slate-400 hover:text-slate-600 hover:bg-slate-100 transition-all hidden sm:flex"
              title="全屏预览"
            >
              <Maximize2 className="w-4.5 h-4.5" />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="p-2 rounded-xl text-slate-400 hover:text-red-500 hover:bg-red-50 transition-all cursor-pointer"
              aria-label="关闭"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Image area */}
        <div className="flex-1 overflow-auto bg-slate-100/30 p-4 sm:p-8 flex items-center justify-center min-h-[400px]">
          {/* Loading state */}
          {isLoading && (
            <div className="flex flex-col items-center gap-4 text-slate-400">
              <Loader2 className="w-10 h-10 animate-spin text-blue-500/80" />
              <span className="text-xs font-bold uppercase tracking-widest">Loading Document...</span>
            </div>
          )}

          {/* Error state */}
          {displayError && (
            <div className="flex flex-col items-center gap-4 text-center max-w-xs">
              <div className="w-12 h-12 rounded-full bg-red-50 flex items-center justify-center text-red-500">
                <AlertTriangle className="w-6 h-6" />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-bold text-slate-800">{displayError}</p>
                <p className="text-xs text-slate-500">无法从服务器获取该页面的原始图像。</p>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="mt-2 px-4 py-1.5 rounded-lg bg-slate-800 text-white text-xs font-bold hover:bg-slate-700 transition-colors cursor-pointer"
              >
                返回
              </button>
            </div>
          )}

          {/* Actual image */}
          {imageUrl && !displayError && (
            <div className={`relative transition-all duration-500 ${isLoading ? 'opacity-0 scale-95' : 'opacity-100 scale-100'}`}>
              <img
                src={imageUrl}
                alt={`${citation?.source_book} - 第 ${citation?.page} 页`}
                className="max-w-full max-h-[calc(90vh-140px)] object-contain rounded-lg shadow-lg border border-slate-200"
                onLoad={handleImageLoad}
                onError={handleImageError}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

