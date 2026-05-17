import { useState, useEffect, useCallback } from 'react'
import { motion } from 'framer-motion'
import type { Citation, Message } from '../../types'
import { submitFeedback, getFeedback } from '../../services/api'
import { CitationList } from './CitationCard'
import MathRenderer from '../Math/MathRenderer'
import { VideoPlayer } from '../Video'

const BASE_URL = import.meta.env.BASE_URL.replace(/\/$/, '')

/**
 * Props for the MessageItem component.
 *
 * @param message - The message to render.
 * @param onViewImage - Optional callback to view the original page/image for a citation.
 * @param conversationId - The conversation ID for feedback API calls.
 */
interface MessageItemProps {
  message: Message
  onViewImage?: (citation: Citation) => void
  conversationId: string | null
}

/**
 * MessageItem renders a single chat message with appropriate styling.
 *
 * User messages appear right-aligned.
 * Assistant messages appear left-aligned.
 * Both use the academic-card utility for a consistent, professional look.
 *
 * Assistant messages include thumbs-up/down feedback buttons that persist
 * via the backend feedback API (CONTRACT-005).
 */
export function MessageItem({ message, onViewImage, conversationId }: MessageItemProps) {
  const isUser = message.role === 'user'
  const canFeedback = !isUser && message.dbId != null && conversationId != null && message.content !== ''

  // Feedback state: null = no feedback, 'positive' | 'negative' = selected
  const [feedback, setFeedback] = useState<'positive' | 'negative' | null>(null)
  const [feedbackLoaded, setFeedbackLoaded] = useState(false)
  const [toastError, setToastError] = useState<string | null>(null)

  // Load existing feedback on mount (silent degradation on failure)
  useEffect(() => {
    if (!canFeedback) return
    let cancelled = false
    getFeedback(conversationId!, message.dbId!)
      .then((res) => {
        if (!cancelled && res.rating) {
          setFeedback(res.rating)
        }
      })
      .catch(() => {
        // Silent degradation: keep buttons unselected, no toast
      })
      .finally(() => {
        if (!cancelled) setFeedbackLoaded(true)
      })
    return () => { cancelled = true }
  }, [canFeedback, conversationId, message.dbId])

  const handleFeedback = useCallback(
    async (rating: 'positive' | 'negative') => {
      if (!canFeedback) return
      // Toggle: clicking same rating cancels (but API doesn't support delete,
      // so we just visually reset; re-click to re-submit)
      const newRating = feedback === rating ? null : rating
      const prevFeedback = feedback
      // Optimistic update
      setFeedback(newRating)
      setToastError(null)
      try {
        await submitFeedback(conversationId!, message.dbId!, rating)
      } catch {
        // Revert on failure
        setFeedback(prevFeedback)
        setToastError('反馈提交失败，请重试')
        // Auto-dismiss toast after 3 seconds
        setTimeout(() => setToastError(null), 3000)
      }
    },
    [canFeedback, conversationId, message.dbId, feedback],
  )

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: 'easeOut' }}
      className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-6`}
    >
      <div
        className={`max-w-[85%] academic-card px-5 py-4 ${
          isUser
            ? 'bg-blue-50/40 border-blue-100'
            : 'bg-white'
        }`}
      >
        {/* Message Role Label (Optional, for better academic structure) */}
        <div className={`text-[10px] uppercase tracking-wider font-semibold mb-2 ${isUser ? 'text-blue-600 text-right' : 'text-slate-500'}`}>
          {isUser ? '你的问题' : 'AI 助手'}
        </div>

        {/* Message content */}
        {isUser ? (
          <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-slate-800">
            {message.content}
          </p>
        ) : (
          <div className="prose prose-sm max-w-none prose-slate prose-headings:text-slate-900 prose-p:leading-relaxed prose-p:text-slate-800 prose-headings:mt-4 prose-headings:mb-2 prose-p:my-2 prose-ul:my-2 prose-ol:my-2 prose-li:my-1 prose-pre:my-1">
            <MathRenderer raw={message.content} />
          </div>
        )}

        {/* Citations */}
        {!isUser && message.citations && message.citations.length > 0 && (
          <CitationList citations={message.citations} onViewImage={onViewImage} />
        )}

        {/* Video player */}
        {!isUser && message.video_url && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, ease: 'easeOut', delay: 0.1 }}
            className="mt-4"
          >
            <VideoPlayer
              videoUrl={BASE_URL + message.video_url}
              title={message.video_title}
              duration={message.video_duration}
            />
          </motion.div>
        )}

        {/* Feedback buttons (assistant messages only, after loaded from backend) */}
        {canFeedback && feedbackLoaded && (
          <div className="flex items-center gap-1 mt-4 pt-3 border-t border-slate-50">
            <button
              type="button"
              onClick={() => handleFeedback('positive')}
              className={`p-1.5 rounded-lg transition-colors text-sm ${
                feedback === 'positive'
                  ? 'text-blue-600 bg-blue-50'
                  : 'text-slate-400 hover:text-slate-600 hover:bg-slate-50'
              }`}
              title="有帮助"
              aria-label="有帮助"
            >
              <svg className="w-4 h-4" fill={feedback === 'positive' ? 'currentColor' : 'none'} stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14 10h4.764a2 2 0 011.789 2.894l-3.5 7A2 2 0 0115.263 21h-4.017c-.163 0-.326-.02-.485-.06L7 20m7-10V5a2 2 0 00-2-2h-.095c-.5 0-.905.405-.905.905a3.61 3.61 0 01-.608 2.006L7 11v9m7-10h-2M7 20H5a2 2 0 01-2-2v-6a2 2 0 012-2h2.5" />
              </svg>
            </button>
            <button
              type="button"
              onClick={() => handleFeedback('negative')}
              className={`p-1.5 rounded-lg transition-colors text-sm ${
                feedback === 'negative'
                  ? 'text-orange-500 bg-orange-50'
                  : 'text-slate-400 hover:text-slate-600 hover:bg-slate-50'
              }`}
              title="没帮助"
              aria-label="没帮助"
            >
              <svg className="w-4 h-4" fill={feedback === 'negative' ? 'currentColor' : 'none'} stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 14H5.236a2 2 0 01-1.789-2.894l3.5-7A2 2 0 018.736 3h4.018a2 2 0 01.485.06l3.76.94m-7 10v5a2 2 0 002 2h.096c.5 0 .905-.405.905-.904 0-.715.211-1.413.608-2.008L17 13V4m-7 10h2m5-10h2a2 2 0 012 2v6a2 2 0 01-2 2h-2.5" />
              </svg>
            </button>
            {toastError && (
              <span className="ml-2 text-xs text-red-500 font-medium">{toastError}</span>
            )}
          </div>
        )}
      </div>
    </motion.div>
  )
}
