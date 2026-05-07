// API service layer
import type { SSEEvent } from '../types'

const API_BASE = '/api'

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

/**
 * Send a chat message and handle SSE streaming response.
 *
 * @param message - User message text
 * @param conversationId - Optional conversation ID (null for new conversation)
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
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''

        for (const line of lines) {
          if (line.startsWith('event: ')) {
            // Event type line - used by SSE protocol, we rely on data.type instead
          } else if (line.startsWith('data: ')) {
            const dataStr = line.slice(6)
            try {
              const data = JSON.parse(dataStr) as SSEEvent
              onEvent(data)
            } catch {
              // Skip malformed JSON lines
            }
          }
        }
      }
    })
    .catch((err) => {
      if (err.name !== 'AbortError') {
        onEvent({
          type: 'error',
          message: err.message || '网络请求失败',
          code: 'NETWORK_ERROR',
        })
      }
    })

  return controller
}
