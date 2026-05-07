import { useState, useCallback, useEffect } from 'react'
import type { Conversation, Message, Citation } from '../types'
import {
  fetchConversations,
  fetchConversationMessages,
  deleteConversation as apiDeleteConversation,
} from '../services/api'

/** Convert API response message to local Message type. */
function toMessage(msg: {
  role: string
  content: string
  created_at: string
  citations?: Array<Record<string, unknown>>
}): Message {
  return {
    id: crypto.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`,
    role: msg.role as 'user' | 'assistant',
    content: msg.content,
    citations: (msg.citations as unknown as Citation[]) ?? [],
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

export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  /** Load the conversation list from the backend. */
  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const response = await fetchConversations()
      const list = response.conversations.map(toConversation)
      // Sort by updatedAt descending (backend already does this, but ensure client-side too)
      list.sort((a, b) => b.updatedAt.getTime() - a.updatedAt.getTime())
      setConversations(list)
    } catch (err) {
      console.error('Failed to load conversations:', err)
    } finally {
      setLoading(false)
    }
  }, [])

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

  // Load conversations on mount — fetch directly to avoid lint rule
  // (refresh callback calls setState which cannot be invoked synchronously in effect body)
  useEffect(() => {
    let cancelled = false
    const load = async () => {
      setLoading(true)
      try {
        const response = await fetchConversations()
        if (cancelled) return
        const list = response.conversations.map(toConversation)
        list.sort((a, b) => b.updatedAt.getTime() - a.updatedAt.getTime())
        setConversations(list)
      } catch (err) {
        if (!cancelled) console.error('Failed to load conversations:', err)
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => { cancelled = true }
  }, [])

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
