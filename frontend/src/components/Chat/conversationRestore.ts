import type { Message } from '../../types'

export const RESTORE_POLL_INTERVAL_MS = 1000
export const RESTORE_POLL_TIMEOUT_MS = 90000

export function needsAssistantRestore(messages: Message[]): boolean {
  if (messages.length === 0) return false

  const lastMessage = messages[messages.length - 1]
  if (lastMessage.role === 'user') {
    return true
  }

  return lastMessage.content.trim().length === 0
}
