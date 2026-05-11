import { useState, useRef, useEffect } from 'react'
import type { Message } from '../types'
import { fetchConversationMessages } from '../services/api'
import { toMessage } from './useConversations'
import {
  needsAssistantRestore,
  RESTORE_POLL_INTERVAL_MS,
  RESTORE_POLL_TIMEOUT_MS,
} from '../components/Chat/conversationRestore'

interface UseUrlConversationLoaderParams {
  urlConversationId: string | undefined
  conversationId: string | null
  messages: Message[]
  loadConversation: (id: string, messages: Message[]) => void
  newConversation: () => void
  navigate: (path: string, options?: { replace?: boolean }) => void
}

/**
 * Hook: URL-driven conversation loading with restore polling.

 * When `urlConversationId` changes (user navigates to a different conversation),
 * loads that conversation's messages. If the last assistant message is still
 * being generated (pending placeholder), polls until it completes.
 */
export function useUrlConversationLoader({
  urlConversationId,
  conversationId,
  messages,
  loadConversation,
  newConversation,
  navigate,
}: UseUrlConversationLoaderParams) {
  const [isRestoringReply, setIsRestoringReply] = useState(false)

  // Refs for stable state reads — avoid re-triggering the effect
  const prevUrlIdRef = useRef<string | undefined>(undefined)
  const conversationIdRef = useRef(conversationId)
  conversationIdRef.current = conversationId
  const messagesLenRef = useRef(messages.length)
  messagesLenRef.current = messages.length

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

  return { isRestoringReply }
}
