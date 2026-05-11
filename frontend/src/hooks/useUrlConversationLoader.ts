import { useState, useRef, useEffect } from 'react'
import type { Message } from '../types'
import { fetchConversationMessages } from '../services/api'
import { toMessage } from './useConversations'
import {
  needsAssistantRestore,
  isReplyPersistedAfterStop,
  RESTORE_POLL_INTERVAL_MS,
  RESTORE_POLL_TIMEOUT_MS,
} from '../components/Chat/conversationRestore'

interface UseUrlConversationLoaderParams {
  urlConversationId: string | undefined
  conversationId: string | null
  messages: Message[]
  needsReconcile: boolean
  loadConversation: (id: string, messages: Message[]) => void
  newConversation: () => void
  navigate: (path: string, options?: { replace?: boolean }) => void
}

/**
 * Hook: URL-driven conversation loading + stop-reconcile polling.

 * Two triggers:
 * 1. URL change → load conversation, poll if assistant reply is pending
 * 2. needsReconcile (user stopped generation) → poll current conversation
 *    until backend finishes persisting the assistant reply
 */
export function useUrlConversationLoader({
  urlConversationId,
  conversationId,
  messages,
  needsReconcile,
  loadConversation,
  newConversation,
  navigate,
}: UseUrlConversationLoaderParams) {
  const [isRestoringReply, setIsRestoringReply] = useState(false)

  // Refs for stable state reads — avoid re-triggering the URL effect
  const prevUrlIdRef = useRef<string | undefined>(undefined)
  const conversationIdRef = useRef(conversationId)
  conversationIdRef.current = conversationId
  const messagesLenRef = useRef(messages.length)
  messagesLenRef.current = messages.length

  // --- Effect 1: URL-driven conversation loading ---
  useEffect(() => {
    if (prevUrlIdRef.current === urlConversationId) return
    prevUrlIdRef.current = urlConversationId

    if (urlConversationId) {
      // Skip if useChat already has this conversation loaded (e.g. after first message sent)
      if (conversationIdRef.current === urlConversationId && messagesLenRef.current > 0) return

      let cancelled = false

      const loadWithRetry = async () => {
        try {
          const response = await fetchConversationMessages(urlConversationId!)
          let loadedMessages = response.messages.map(toMessage)
          if (cancelled) return

          loadConversation(urlConversationId!, loadedMessages)

          if (!needsAssistantRestore(loadedMessages)) {
            setIsRestoringReply(false)
            return
          }

          setIsRestoringReply(true)
          const deadline = Date.now() + RESTORE_POLL_TIMEOUT_MS

          while (!cancelled && Date.now() < deadline) {
            await new Promise((resolve) => window.setTimeout(resolve, RESTORE_POLL_INTERVAL_MS))
            if (cancelled) return

            const retryResp = await fetchConversationMessages(urlConversationId!)
            const newMessages = retryResp.messages.map(toMessage)
            if (cancelled) return

            // Only update when messages actually changed, avoiding unnecessary re-renders
            const lastOld = loadedMessages[loadedMessages.length - 1]
            const lastNew = newMessages[newMessages.length - 1]
            const changed = newMessages.length !== loadedMessages.length
              || (lastNew && lastOld && (lastNew.content !== lastOld.content || lastNew.role !== lastOld.role))

            if (changed) {
              loadedMessages = newMessages
              loadConversation(urlConversationId!, loadedMessages)
            }

            if (!needsAssistantRestore(loadedMessages)) {
              setIsRestoringReply(false)
              return
            }
          }

          if (!cancelled) setIsRestoringReply(false)
        } catch (err) {
          if (!cancelled) setIsRestoringReply(false)
          console.error('Failed to restore conversation:', err)
          navigate('/', { replace: true })
        }
      }

      loadWithRetry()
      return () => { cancelled = true }
    } else {
      setIsRestoringReply(false)
      newConversation()
    }
  }, [urlConversationId, loadConversation, newConversation, navigate])

  // --- Effect 2: Reconcile after stop generation ---
  // When user stops generation, backend continues and persists the reply.
  // Poll current conversation until the persisted reply appears.
  // Must NOT use needsAssistantRestore() for the success check because
  // if the backend hasn't written any rows yet, the server returns [] and
  // needsAssistantRestore([]) returns false, which would prematurely stop polling.
  // Instead, we track the message count at stop time and consider reconcile
  // done only when the server has more messages AND the last assistant message
  // has non-empty content.
  useEffect(() => {
    if (!needsReconcile || !conversationId) return

    let cancelled = false
    setIsRestoringReply(true)
    // Snapshot: last local assistant message content at stop time
    // Backend fills in the pending assistant row in-place (same count, content changes)
    const localLastAssistant = [...messages].reverse().find(m => m.role === 'assistant')
    const localLastContent = localLastAssistant?.content ?? ''

    const pollForReply = async () => {
      const deadline = Date.now() + RESTORE_POLL_TIMEOUT_MS

      while (!cancelled && Date.now() < deadline) {
        await new Promise((resolve) => window.setTimeout(resolve, RESTORE_POLL_INTERVAL_MS))
        if (cancelled) return

        try {
          const resp = await fetchConversationMessages(conversationId)
          const serverMessages = resp.messages.map(toMessage)
          if (cancelled) return

          if (isReplyPersistedAfterStop(serverMessages, localLastContent)) {
            loadConversation(conversationId, serverMessages)
            setIsRestoringReply(false)
            return
          }
        } catch {
          // Keep polling on transient errors
        }
      }

      if (!cancelled) setIsRestoringReply(false)
    }

    pollForReply()
    return () => { cancelled = true }
  }, [needsReconcile, conversationId]) // eslint-disable-line react-hooks/exhaustive-deps

  return { isRestoringReply }
}
