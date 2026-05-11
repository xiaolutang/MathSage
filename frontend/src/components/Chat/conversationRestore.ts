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

/** Snapshot of local state at stop time, used for reconcile polling. */
export interface StopSnapshot {
  /** Total message count in local state at stop time */
  messageCount: number
  /** Content of the last local assistant message at stop time */
  lastAssistantContent: string
  /** Citation count of the last local assistant message at stop time */
  lastAssistantCitationCount: number
}

/**
 * Check if the backend has finished persisting the assistant reply after a stop.
 *
 * Three signals indicate completion:
 * 1. Server has at least as many messages as local (backend persisted the current turn)
 * 2. The last server assistant message has non-empty content
 * 3. Either content changed OR citations appeared (handles "same text, new metadata")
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
  if (lastServer.role !== 'assistant' || lastServer.content.trim().length === 0) return false

  // Content changed → done
  if (lastServer.content !== snapshot.lastAssistantContent) return true

  // Same content but citations appeared → done (stop after last token, before citation event)
  const serverCitationCount = lastServer.citations?.length ?? 0
  if (serverCitationCount > snapshot.lastAssistantCitationCount) return true

  return false
}
