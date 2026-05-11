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

/**
 * Check if the backend has finished persisting the assistant reply after a stop.
 *
 * The backend creates a pending assistant row (empty content) and then fills it
 * in-place (finalize). So the server message count stays the same — only the
 * last assistant message's content changes from empty to non-empty.
 *
 * @param serverMessages - Messages fetched from server during reconcile polling
 * @param localLastAssistantContent - Content of the last local assistant message at stop time
 */
export function isReplyPersistedAfterStop(
  serverMessages: Message[],
  localLastAssistantContent: string,
): boolean {
  if (serverMessages.length === 0) return false
  const lastServer = serverMessages[serverMessages.length - 1]
  if (lastServer.role !== 'assistant' || lastServer.content.trim().length === 0) return false

  // Local placeholder was empty → any non-empty server content means done
  if (localLastAssistantContent.trim().length === 0) return true
  // Local had partial content (tokens before stop) → content must differ
  return lastServer.content !== localLastAssistantContent
}
