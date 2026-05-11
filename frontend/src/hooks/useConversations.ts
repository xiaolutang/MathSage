import { useState, useCallback, useEffect } from 'react'
import type { Conversation, Message, Citation } from '../types'
import {
  fetchConversations,
  fetchConversationMessages,
  deleteConversation as apiDeleteConversation,
} from '../services/api'
import { generateId } from '../utils/id'

/** Sanitize raw citations: keep only non-null object items with required fields. */
export function sanitizeCitations(raw: unknown): Citation[] {
  if (!Array.isArray(raw)) return []
  return raw.filter(
    (c): c is Citation => c != null && typeof c === 'object' && 'source_book' in c,
  )
}

/** Convert API response message to local Message type. */
export function toMessage(msg: {
  id?: number
  role: string
  content: string
  created_at: string
  citations?: Array<Record<string, unknown>>
}): Message {
  return {
    id: generateId(),
    dbId: msg.id ?? null,
    role: msg.role as 'user' | 'assistant',
    content: msg.content,
    citations: sanitizeCitations(msg.citations),
    createdAt: new Date(msg.created_at),
  }
}

/** Convert API response conversation to local Conversation type. */
function toConversation(conv: {
  id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
}): Conversation {
  return {
    id: conv.id,
    title: conv.title,
    createdAt: new Date(conv.created_at),
    updatedAt: new Date(conv.updated_at),
    messageCount: conv.message_count,
  }
}

export function useConversations(urlConversationId?: string | null) {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState<string | null>(urlConversationId ?? null)
  const [loading, setLoading] = useState(false)

  /** Fetch and sort conversations from backend. Shared by refresh and mount effect. */
  const fetchAndSetConversations = useCallback(async (): Promise<Conversation[]> => {
    const response = await fetchConversations()
    const list = response.conversations.map(toConversation)
    list.sort((a, b) => b.updatedAt.getTime() - a.updatedAt.getTime())
    setConversations(list)
    return list
  }, [])

  /** Load the conversation list from the backend. */
  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      await fetchAndSetConversations()
    } catch (err) {
      console.error('Failed to load conversations:', err)
    } finally {
      setLoading(false)
    }
  }, [fetchAndSetConversations])

  /** Load messages for a specific conversation. */
  const loadMessages = useCallback(async (conversationId: string): Promise<Message[]> => {
    try {
      const response = await fetchConversationMessages(conversationId)
      return response.messages.map(toMessage)
    } catch (err) {
      console.error('Failed to load messages:', err)
      return []
    }
  }, [])

  /** Switch to an existing conversation. */
  const switchConversation = useCallback(async (id: string) => {
    setActiveId(id)
  }, [])

  /** Create a new conversation (client-side only until first message is sent). */
  const createNew = useCallback(() => {
    setActiveId(null)
  }, [])

  /** Sync activeId when URL params change. */
  useEffect(() => {
    setActiveId(urlConversationId ?? null)
  }, [urlConversationId])

  /** Delete a conversation. Returns true on success, false on failure. */
  const remove = useCallback(async (id: string): Promise<boolean> => {
    try {
      await apiDeleteConversation(id)
      setConversations((prev) => prev.filter((c) => c.id !== id))
      // If the deleted conversation was active, reset to empty
      if (activeId === id) {
        setActiveId(null)
      }
      return true
    } catch (err) {
      console.error('Failed to delete conversation:', err)
      return false
    }
  }, [activeId])

  // Load conversations on mount
  useEffect(() => {
    let cancelled = false
    const load = async () => {
      setLoading(true)
      try {
        const list = await fetchAndSetConversations()
        if (cancelled) return
        // Validate URL conversation ID against loaded list
        if (urlConversationId) {
          const exists = list.some(c => c.id === urlConversationId)
          if (!exists) {
            setActiveId(null)
          }
        }
      } catch (err) {
        if (!cancelled) console.error('Failed to load conversations:', err)
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => { cancelled = true }
  }, [])  // eslint-disable-line react-hooks/exhaustive-deps -- mount-only, fetchAndSetConversations is stable

  return {
    conversations,
    activeId,
    loading,
    refresh,
    loadMessages,
    switchConversation,
    createNew,
    remove,
  }
}
