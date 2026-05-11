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

/** Snapshot of local message count at stop time, used for reconcile polling. */
export interface StopSnapshot {
  /** Total message count in local state at stop time */
  messageCount: number
}

/**
 * Check if the backend has finished persisting the assistant reply after a stop.
 *
 * Backend contract:
 *   1. create_pending_assistant_message → inserts assistant row with empty content
 *   2. finalize_assistant_message_strict → updates row in-place to full content + citations
 *
 * So the authoritative signal is: server has the current turn (message count) AND
 * the last assistant message has non-empty content. No content comparison needed.
 *
 * @param serverMessages - Messages fetched from server during reconcile polling
 * @param snapshot - Local state snapshot captured at stop time
 */
export function isReplyPersistedAfterStop(
  serverMessages: Message[],
  snapshot: StopSnapshot,
): boolean {
  // Server hasn't persisted the current turn yet (fewer messages than local)
  if (serverMessages.length < snapshot.messageCount) return false

  const lastServer = serverMessages[serverMessages.length - 1]
  // Backend finalized: pending assistant row changed from empty to non-empty
  return lastServer.role === 'assistant' && lastServer.content.trim().length > 0
}
