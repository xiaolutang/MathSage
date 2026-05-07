import { useState, useCallback, useRef } from 'react'
import type { Message, Citation, SSEEvent } from '../types'
import { sendChatMessage } from '../services/api'

function generateId(): string {
  return crypto.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`
}

export function useChat() {
  const [messages, setMessages] = useState<Message[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [rewrittenQuery, setRewrittenQuery] = useState<string | null>(null)
  const abortControllerRef = useRef<AbortController | null>(null)

  const sendMessage = useCallback((content: string) => {
    if (!content.trim() || isLoading) return

    // Clear previous error
    setError(null)

    // Generate a stable conversation_id client-side on first send
    const activeConversationId = conversationId ?? generateId()
    if (!conversationId) {
      setConversationId(activeConversationId)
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

    const handleEvent = (event: SSEEvent) => {
      if (hasCompleted) return

      if (event.type === 'token') {
        accumulatedContent += event.content
        setError(null)
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? { ...msg, content: accumulatedContent }
              : msg,
          ),
        )
      } else if (event.type === 'citation') {
        accumulatedCitations = event.citations
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? { ...msg, citations: accumulatedCitations }
              : msg,
          ),
        )
      } else if (event.type === 'done') {
        hasCompleted = true
        // Extract rewritten_query from done event
        if ('rewritten_query' in event && event.rewritten_query) {
          setRewrittenQuery(event.rewritten_query)
        }
        // Ensure final content and citations are set
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? {
                  ...msg,
                  content: accumulatedContent,
                  citations: accumulatedCitations.length > 0 ? accumulatedCitations : msg.citations,
                }
              : msg,
          ),
        )
        setIsLoading(false)
        abortControllerRef.current = null
      } else if (event.type === 'error') {
        setError(event.message)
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
      }
    }

    const controller = sendChatMessage(
      content.trim(),
      activeConversationId,
      handleEvent,
    )
    abortControllerRef.current = controller
  }, [isLoading, conversationId])

  const stopGeneration = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
      setIsLoading(false)
    }
  }, [])

  const clearMessages = useCallback(() => {
    // Abort any in-flight SSE request before clearing state
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setMessages([])
    setConversationId(null)
    setIsLoading(false)
    setError(null)
    setRewrittenQuery(null)
  }, [])

  /** Load messages from an existing conversation (used when switching conversations). */
  const loadConversation = useCallback((
    id: string,
    loadedMessages: Message[],
  ) => {
    // Abort any in-flight request
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setConversationId(id)
    setMessages(loadedMessages)
    setIsLoading(false)
    setError(null)
    setRewrittenQuery(null)
  }, [])

  /** Clear and prepare for a new conversation. */
  const newConversation = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
      abortControllerRef.current = null
    }
    setMessages([])
    setConversationId(null)
    setIsLoading(false)
    setError(null)
    setRewrittenQuery(null)
  }, [])

  return {
    messages,
    isLoading,
    conversationId,
    error,
    rewrittenQuery,
    sendMessage,
    stopGeneration,
    clearMessages,
    loadConversation,
    newConversation,
  }
}
