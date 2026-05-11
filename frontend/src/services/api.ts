// API service layer
import type { SSEEvent } from '../types'

export const API_BASE = import.meta.env.BASE_URL.replace(/\/$/, '') + '/api'

export async function fetchJSON<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
    ...options,
  })
  if (!response.ok) {
    throw new Error(`API error: ${response.status} ${response.statusText}`)
  }
  return response.json()
}

// ---------------------------------------------------------------------------
// Chat SSE streaming
// ---------------------------------------------------------------------------

/**
 * Parse SSE text stream lines into typed events.
 *
 * Handles the standard SSE wire format:
 * ```
 * event: token
 * data: {"type":"token","content":"hello"}
 * ```
 *
 * We track the current `event:` type for protocol correctness but rely
 * primarily on the `type` field inside the JSON data payload.
 */
function parseSSELines(
  buffer: string,
): { events: SSEEvent[]; remaining: string } {
  const lines = buffer.split('\n')
  const remaining = lines.pop() || ''
  const events: SSEEvent[] = []

  for (const line of lines) {
    if (line.startsWith('data: ')) {
      const dataStr = line.slice(6)
      try {
        const data = JSON.parse(dataStr) as SSEEvent
        events.push(data)
      } catch {
        // Skip malformed JSON lines
      }
    }
    // Lines starting with "event: " are acknowledged but we rely on data.type
  }

  return { events, remaining }
}

/**
 * Send a chat message and handle SSE streaming response.
 *
 * The backend POST /api/chat is non-idempotent (writes user message on each
 * call), so automatic retries are NOT performed. Instead, errors are reported
 * through `onEvent` and the user can manually retry.
 *
 * @param message - User message text
 * @param conversationId - Conversation ID (null for new conversation)
 * @param onEvent - Callback for each SSE event
 * @returns AbortController for cancelling the stream
 */
export function sendChatMessage(
  message: string,
  conversationId: string | null,
  onEvent: (event: SSEEvent) => void,
): AbortController {
  const controller = new AbortController()

  const body = JSON.stringify({
    message,
    conversation_id: conversationId,
  })

  fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body,
    signal: controller.signal,
  })
    .then(async (response) => {
      if (!response.ok) {
        onEvent({
          type: 'error',
          message: `请求失败: ${response.status} ${response.statusText}`,
          code: 'HTTP_ERROR',
        })
        return
      }

      const reader = response.body?.getReader()
      if (!reader) {
        onEvent({
          type: 'error',
          message: '无法读取响应流',
          code: 'STREAM_ERROR',
        })
        return
      }

      const decoder = new TextDecoder()
      let buffer = ''
      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const { events, remaining } = parseSSELines(buffer)
        buffer = remaining

        for (const event of events) {
          onEvent(event)
        }
      }

      // Flush remaining buffer after stream ends (last SSE event may not end with \n)
      if (buffer.trim()) {
        const { events: finalEvents } = parseSSELines(buffer + '\n')
        for (const event of finalEvents) {
          onEvent(event)
        }
      }
    })
    .catch((err) => {
      if (err.name === 'AbortError') return

      onEvent({
        type: 'error',
        message: err.message || '网络请求失败',
        code: 'NETWORK_ERROR',
      })
    })

  return controller
}

// ---------------------------------------------------------------------------
// Conversations API
// ---------------------------------------------------------------------------

export interface ConversationResponse {
  conversations: Array<{
    id: string
    title: string
    created_at: string
    updated_at: string
    message_count: number
  }>
}

export interface MessagesResponse {
  messages: Array<{
    id: number
    role: string
    content: string
    created_at: string
    citations?: Array<Record<string, unknown>>
  }>
}

/** Fetch all conversations ordered by updated_at descending. */
export function fetchConversations(): Promise<ConversationResponse> {
  return fetchJSON<ConversationResponse>('/conversations')
}

/** Fetch messages for a specific conversation. */
export function fetchConversationMessages(
  conversationId: string,
): Promise<MessagesResponse> {
  return fetchJSON<MessagesResponse>(`/conversations/${conversationId}/messages`)
}

/** Delete a conversation by ID. */
export function deleteConversation(
  conversationId: string,
): Promise<{ status: string }> {
  return fetchJSON<{ status: string }>(`/conversations/${conversationId}`, {
    method: 'DELETE',
  })
}

// ---------------------------------------------------------------------------
// Feedback API (CONTRACT-005)
// ---------------------------------------------------------------------------

export interface FeedbackResponse {
  id: number | null
  conversation_id: string
  message_id: number
  rating: 'positive' | 'negative' | null
  created_at: string | null
}

/** Submit feedback (positive/negative) for a message. Upserts on conflict. */
export function submitFeedback(
  conversationId: string,
  messageId: number,
  rating: 'positive' | 'negative',
): Promise<FeedbackResponse> {
  return fetchJSON<FeedbackResponse>(
    `/conversations/${conversationId}/messages/${messageId}/feedback`,
    {
      method: 'POST',
      body: JSON.stringify({ rating }),
    },
  )
}

/** Get existing feedback for a message. Returns null rating when no feedback exists. */
export function getFeedback(
  conversationId: string,
  messageId: number,
): Promise<FeedbackResponse> {
  return fetchJSON<FeedbackResponse>(
    `/conversations/${conversationId}/messages/${messageId}/feedback`,
  )
}
