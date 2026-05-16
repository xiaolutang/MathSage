import { useState, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Play, AlertCircle, ChevronDown, Clock } from 'lucide-react'

/**
 * Props for the VideoPlayer component.
 */
export interface VideoPlayerProps {
  videoUrl: string
  title?: string
  duration?: number
  className?: string
}

/**
 * Format seconds to mm:ss display.
 */
function formatDuration(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

/**
 * VideoPlayer displays an HTML5 video in an academic-style card
 * with loading, error, and collapsible states.
 */
export function VideoPlayer({ videoUrl, title, duration, className = '' }: VideoPlayerProps) {
  const [isLoading, setIsLoading] = useState(true)
  const [hasError, setHasError] = useState(false)
  const [isCollapsed, setIsCollapsed] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)

  const handleCanPlay = useCallback(() => {
    setIsLoading(false)
  }, [])

  const handleError = useCallback(() => {
    setIsLoading(false)
    setHasError(true)
  }, [])

  const toggleCollapse = useCallback(() => {
    setIsCollapsed((prev) => !prev)
  }, [])

  return (
    <div
      className={`bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm transition-all duration-200 hover:shadow-md ${className}`}
    >
      {/* Header bar */}
      <div className="flex items-center gap-2.5 px-3 py-2.5 border-b border-slate-100">
        <Play className="w-3.5 h-3.5 text-slate-400 shrink-0" />

        {title && (
          <span className="text-xs font-medium text-slate-700 truncate flex-1">
            {title}
          </span>
        )}

        {duration != null && (
          <span className="inline-flex items-center gap-1 text-[10px] text-slate-400 shrink-0">
            <Clock className="w-3 h-3" />
            {formatDuration(duration)}
          </span>
        )}

        {/* Collapse toggle */}
        <button
          type="button"
          onClick={toggleCollapse}
          className="p-1 rounded-md hover:bg-slate-50 transition-colors cursor-pointer"
          title={isCollapsed ? '展开' : '折叠'}
          aria-label={isCollapsed ? '展开视频' : '折叠视频'}
        >
          <ChevronDown
            className={`w-3.5 h-3.5 text-slate-400 transition-transform duration-200 ${isCollapsed ? '' : 'rotate-180'}`}
          />
        </button>
      </div>

      {/* Video body with collapse animation */}
      <AnimatePresence initial={false}>
        {!isCollapsed && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25, ease: 'easeInOut' }}
            className="overflow-hidden"
          >
            <div className="relative bg-slate-900 aspect-video">
              {/* Loading state */}
              {isLoading && !hasError && (
                <div className="absolute inset-0 flex items-center justify-center z-10">
                  <div className="flex flex-col items-center gap-3">
                    <div className="w-8 h-8 border-2 border-slate-600 border-t-slate-300 rounded-full animate-spin" />
                    <span className="text-xs text-slate-400">加载中...</span>
                  </div>
                </div>
              )}

              {/* Error state */}
              {hasError && (
                <div className="absolute inset-0 flex items-center justify-center z-10">
                  <div className="flex flex-col items-center gap-2 text-center px-6">
                    <AlertCircle className="w-8 h-8 text-slate-500" />
                    <p className="text-sm text-slate-400">视频加载失败</p>
                    <p className="text-[10px] text-slate-600">请检查网络连接或稍后重试</p>
                  </div>
                </div>
              )}

              {/* HTML5 video element */}
              <video
                ref={videoRef}
                src={videoUrl}
                controls
                preload="metadata"
                onCanPlay={handleCanPlay}
                onError={handleError}
                className="w-full h-full object-contain"
              >
                您的浏览器不支持视频播放。
              </video>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
