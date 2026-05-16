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
  video?: { video_url?: string; title?: string; duration?: number }
}): Message {
  return {
    id: generateId(),
    dbId: msg.id ?? null,
    role: msg.role as 'user' | 'assistant',
    content: msg.content,
    citations: sanitizeCitations(msg.citations),
    createdAt: new Date(msg.created_at),
    ...(msg.video?.video_url ? {
      video_url: msg.video.video_url,
      video_title: msg.video.title,
      video_duration: msg.video.duration,
    } : {}),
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
  const [loading, setLoading] = useState(false)
  // 同步派生：URL 变了高亮立刻更新，不需要 useEffect 中转
  const activeId = urlConversationId ?? null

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
  const switchConversation = useCallback(async (_id: string) => {
    // activeId 由 URL 派生，切换由父组件 navigate 驱动
  }, [])

  /** Create a new conversation (client-side only until first message is sent). */
  const createNew = useCallback(() => {
    // activeId 由 URL 派生，新建由父组件 navigate('/') 驱动
  }, [])

  /** Delete a conversation. Returns true on success, false on failure. */
  const remove = useCallback(async (id: string): Promise<boolean> => {
    try {
      await apiDeleteConversation(id)
      setConversations((prev) => prev.filter((c) => c.id !== id))
      return true
    } catch (err) {
      console.error('Failed to delete conversation:', err)
      return false
    }
  }, [])

  // Load conversations on mount
  useEffect(() => {
    let cancelled = false
    const load = async () => {
      setLoading(true)
      try {
        await fetchAndSetConversations()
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
