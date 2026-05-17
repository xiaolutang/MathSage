import { useState, useCallback, useRef } from 'react'
import type { Message, Citation, SSEEvent } from '../types'
import { sendChatMessage } from '../services/api'
import { generateId } from '../utils/id'
import { sanitizeCitations } from './useConversations'

export function useChat() {
  const [messages, setMessages] = useState<Message[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [rewrittenQuery, setRewrittenQuery] = useState<string | null>(null)
  const [currentStep, setCurrentStep] = useState<{ name: string; label: string } | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  // Flag: user stopped generation, need to poll for persisted reply
  const [needsReconcile, setNeedsReconcile] = useState(false)

  // Ref to always read the latest conversationId without closure staleness
  const conversationIdRef = useRef<string | null>(null)
  const syncConversationId = (id: string | null) => {
    conversationIdRef.current = id
    setConversationId(id)
  }

  const sendMessage = useCallback((content: string) => {
    if (!content.trim() || isLoading || needsReconcile) return

    // Clear previous error
    setError(null)

    // Generate a stable conversation_id client-side on first send
    const activeConversationId = conversationIdRef.current ?? generateId()
    if (!conversationIdRef.current) {
      syncConversationId(activeConversationId)
    }

    // Create user message
    const userMessage: Message = {
      id: generateId(),
      role: 'user',
      content: content.trim(),
      createdAt: new Date(),
    }

    // Create placeholder assistant message
    const assistantId = generateId()
    const assistantMessage: Message = {
      id: assistantId,
      role: 'assistant',
      content: '',
      citations: [],
      createdAt: new Date(),
    }

    setMessages((prev) => [...prev, userMessage, assistantMessage])
    setIsLoading(true)

    // Track accumulated content and citations for this request
    let accumulatedContent = ''
    let accumulatedCitations: Citation[] = []
    let hasCompleted = false
    let pendingRender = false

    const flushContent = () => {
      pendingRender = false
      if (hasCompleted) return // Don't overwrite done.answer with stale buffered content
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === assistantId
            ? { ...msg, content: accumulatedContent }
            : msg,
        ),
      )
    }

    const handleEvent = (event: SSEEvent) => {
      if (hasCompleted) return

      if (event.type === 'step') {
        setCurrentStep({ name: event.step_name, label: event.step_label })
      } else if (event.type === 'token') {
        accumulatedContent += event.content
        setError(null)
        // Batch renders via requestAnimationFrame (~60fps max)
        if (!pendingRender) {
          pendingRender = true
          requestAnimationFrame(flushContent)
        }
      } else if (event.type === 'citation') {
        accumulatedCitations = sanitizeCitations(event.citations)
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? { ...msg, citations: accumulatedCitations }
              : msg,
          ),
        )
      } else if (event.type === 'video') {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? {
                  ...msg,
                  video_url: event.video_url,
                  video_title: event.title,
                  video_duration: event.duration,
                }
              : msg,
          ),
        )
      } else if (event.type === 'done') {
        hasCompleted = true
        setCurrentStep(null)
        // Extract rewritten_query from done event
        if ('rewritten_query' in event && event.rewritten_query) {
          setRewrittenQuery(event.rewritten_query)
        }
        // Use server answer if available (prevents incomplete display from dropped tokens)
        const finalContent: string = 'answer' in event && event.answer ? event.answer as string : accumulatedContent
        // Ensure final content and citations are set
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? {
                  ...msg,
                  content: finalContent,
                  citations: accumulatedCitations.length > 0 ? accumulatedCitations : msg.citations,
                }
              : msg,
          ),
        )
        setIsLoading(false)
        abortControllerRef.current = null
        setNeedsReconcile(false)
      } else if (event.type === 'error') {
        setError(event.message)
        setCurrentStep(null)
        if (!accumulatedContent) {
          // No tokens received — show error in the message bubble
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId
                ? {
                    ...msg,
                    content: event.message,
                  }
                : msg,
            ),
          )
        }
        setIsLoading(false)
        abortControllerRef.current = null
        setNeedsReconcile(false)
      }
    }

    const controller = sendChatMessage(
      content.trim(),
      activeConversationId,
      handleEvent,
    )
    abortControllerRef.current = controller
  }, [isLoading, needsReconcile, conversationId])

  const abortAndClear = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
  }, [])

  const resetChatState = useCallback(() => {
    setMessages([])
    syncConversationId(null)
    setIsLoading(false)
    setError(null)
    setRewrittenQuery(null)
    setCurrentStep(null)
    setNeedsReconcile(false)
  }, [])

  const stopGeneration = useCallback(() => {
    abortAndClear()
    setIsLoading(false)
    // Backend continues generating after disconnect — flag for reconcile polling
    setNeedsReconcile(true)
  }, [abortAndClear])

  const clearMessages = useCallback(() => {
    abortAndClear()
    resetChatState()
  }, [abortAndClear, resetChatState])

  /** Load messages from an existing conversation (used when switching conversations). */
  const loadConversation = useCallback((
    id: string,
    loadedMessages: Message[],
  ) => {
    abortAndClear()
    syncConversationId(id)
    setMessages(loadedMessages)
    setIsLoading(false)
    setError(null)
    setRewrittenQuery(null)
    setNeedsReconcile(false)
  }, [abortAndClear])

  /** Clear and prepare for a new conversation. */
  const newConversation = useCallback(() => {
    abortAndClear()
    resetChatState()
  }, [abortAndClear, resetChatState])

  /** Clear reconcile flag when polling times out — user can continue chatting. */
  const clearReconcile = useCallback(() => {
    setNeedsReconcile(false)
  }, [])

  return {
    messages,
    isLoading,
    conversationId,
    error,
    rewrittenQuery,
    currentStep,
    needsReconcile,
    sendMessage,
    stopGeneration,
    clearMessages,
    loadConversation,
    newConversation,
    clearReconcile,
  }
}
