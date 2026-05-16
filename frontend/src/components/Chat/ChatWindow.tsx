import { useRef, useEffect, useCallback, useState } from 'react'
import { useParams, useNavigate, useOutletContext } from 'react-router-dom'
import { useChat, useUrlConversationLoader } from '../../hooks'
import { MessageList } from './MessageList'
import { ImageModal } from './ImageModal'
import type { Citation } from '../../types'

// ---------------------------------------------------------------------------
// Empty State
// ---------------------------------------------------------------------------

function EmptyState() {
  return (
    <div className="flex flex-col items-center justify-center h-full text-center">
      <div className="w-16 h-16 bg-blue-100 rounded-full flex items-center justify-center mb-4">
        <svg className="w-8 h-8 text-blue-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z" />
        </svg>
      </div>
      <h3 className="text-lg font-semibold text-slate-700 mb-2">
        开始对话
      </h3>
      <p className="text-sm text-slate-500 max-w-md">
        向AI助手提问，它将从知识库中检索相关内容并给出带引用的回答。
      </p>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Chat Input
// ---------------------------------------------------------------------------

function ChatInput({
  isLoading,
  disabled,
  error,
  helperText,
  onSend,
  onStop,
  onClear,
  hasMessages,
}: {
  isLoading: boolean
  disabled?: boolean
  error: string | null
  helperText?: string | null
  onSend: (content: string) => void
  onStop: () => void
  onClear: () => void
  hasMessages: boolean
}) {
  const [input, setInput] = useState('')
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const isInputDisabled = isLoading || disabled

  // Auto-resize textarea
  useEffect(() => {
    const textarea = textareaRef.current
    if (textarea) {
      textarea.style.height = 'auto'
      textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`
    }
  }, [input])

  const handleSend = useCallback(() => {
    if (!input.trim() || isInputDisabled) return
    onSend(input)
    setInput('')
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }, [input, isInputDisabled, onSend])

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault()
        handleSend()
      }
    },
    [handleSend],
  )

  return (
    <div className="border-t border-slate-200 bg-white/80 backdrop-blur-md px-4 py-4 sticky bottom-0 z-10">
      <div className="max-w-3xl mx-auto">
        {/* Error banner */}
        {error && (
          <div className="mb-3 px-4 py-2 bg-red-50 border border-red-200 rounded-xl text-sm text-red-700 flex items-center gap-2">
            <svg className="w-4 h-4 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            <span>{error}</span>
          </div>
        )}

        <div className="flex items-end gap-3">
          {/* Clear button */}
          {hasMessages && (
            <button
              type="button"
              onClick={onClear}
              className="flex-shrink-0 p-2.5 text-slate-400 hover:text-slate-600 hover:bg-slate-100 rounded-xl transition-all"
              title="清空对话"
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
              </svg>
            </button>
          )}

          {/* Textarea */}
          <div className="flex-1 relative">
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="有问题尽管问..."
              rows={1}
              className="w-full resize-none rounded-xl border border-slate-200 bg-slate-50/50 px-4 py-3 text-sm text-slate-800 placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500/20 focus:border-blue-500/50 transition-all shadow-sm"
              disabled={isInputDisabled}
            />
          </div>

          {/* Send / Stop button */}
          {isLoading ? (
            <button
              type="button"
              onClick={onStop}
              className="flex-shrink-0 p-3 bg-red-500 text-white rounded-xl hover:bg-red-600 transition-all shadow-sm active:scale-95"
              title="停止生成"
            >
              <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24">
                <rect x="6" y="6" width="12" height="12" rx="2" />
              </svg>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleSend}
              disabled={!input.trim() || isInputDisabled}
              className="flex-shrink-0 p-3 bg-blue-600 text-white rounded-xl hover:bg-blue-700 disabled:bg-slate-200 disabled:text-slate-400 disabled:cursor-not-allowed transition-all shadow-sm active:scale-95 disabled:active:scale-100"
              title="发送消息"
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 19V5m0 0l-7 7m7-7l7 7" />
              </svg>
            </button>
          )}
        </div>
        <p className="text-[10px] text-slate-400 mt-2 text-center uppercase tracking-widest font-medium">
          {helperText ?? 'SHIFT+ENTER 换行 · ENTER 发送'}
        </p>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// ChatWindow Main Component
// ---------------------------------------------------------------------------

export default function ChatWindow() {
  const {
    messages,
    isLoading,
    error,
    conversationId,
    currentStep,
    sendMessage,
    stopGeneration,
    clearMessages,
    loadConversation,
    newConversation,
    needsReconcile,
    clearReconcile,
  } = useChat()

  const { conversationId: urlConversationId } = useParams()
  const navigate = useNavigate()
  const isEmpty = messages.length === 0

  // URL-driven conversation loading + restore/reconcile polling
  const { isRestoringReply } = useUrlConversationLoader({
    urlConversationId,
    conversationId,
    messages,
    needsReconcile,
    loadConversation,
    newConversation,
    navigate,
    onReconcileFailed: clearReconcile,
  })

  // ImageModal state
  const [imageModalOpen, setImageModalOpen] = useState(false)
  const [imageModalCitation, setImageModalCitation] = useState<Citation | null>(null)

  // Handle clear: clear local state + navigate to / to keep URL authority consistent
  const handleClear = useCallback(() => {
    clearMessages()
    if (urlConversationId) {
      navigate('/', { replace: true })
    }
  }, [clearMessages, urlConversationId, navigate])

  const handleViewImage = useCallback((citation: Citation) => {
    setImageModalCitation(citation)
    setImageModalOpen(true)
  }, [])

  const handleCloseImageModal = useCallback(() => {
    setImageModalOpen(false)
    setImageModalCitation(null)
  }, [])

  // Update URL when conversationId transitions from null to a value (first message sent)
  const prevConvIdRef = useRef<string | null>(null)
  useEffect(() => {
    const isNewConvId = conversationId && !prevConvIdRef.current
    prevConvIdRef.current = conversationId

    if (isNewConvId && !urlConversationId) {
      navigate(`/${conversationId}`, { replace: true })
    }
  }, [conversationId, urlConversationId, navigate])

  // Notify sidebar to refresh list after response completes
  const { onConversationCreated } = useOutletContext<{ onConversationCreated?: () => void }>()
  const prevLoadingRef = useRef(isLoading)
  useEffect(() => {
    if (prevLoadingRef.current && !isLoading && conversationId && messages.length > 0) {
      onConversationCreated?.()
    }
    prevLoadingRef.current = isLoading
  }, [isLoading, conversationId, messages.length, onConversationCreated])

  return (
    <div className="flex flex-col h-full w-full">
      {isEmpty ? (
        <div className="flex-1 overflow-y-auto">
          <EmptyState />
        </div>
      ) : (
        <div className="flex-1 overflow-y-auto px-4 py-6">
          <MessageList
            messages={messages}
            isLoading={isLoading || isRestoringReply}
            currentStep={currentStep}
            onViewImage={handleViewImage}
            conversationId={conversationId}
          />
        </div>
      )}
      <ChatInput
        isLoading={isLoading}
        disabled={isRestoringReply || needsReconcile}
        error={error}
        helperText={isRestoringReply ? '正在恢复上一条 AI 回复，完成后可继续提问' : null}
        onSend={sendMessage}
        onStop={stopGeneration}
        onClear={handleClear}
        hasMessages={messages.length > 0}
      />
      <ImageModal
        open={imageModalOpen}
        citation={imageModalCitation}
        onClose={handleCloseImageModal}
      />
    </div>
  )
}
