import { useRef, useEffect } from 'react'
import type { Citation, Message } from '../../types'
import { MessageItem } from './MessageItem'
import { StepIndicator } from './TypingIndicator'

/**
 * MessageList renders the scrollable list of chat messages with auto-scroll
 * and a step indicator when the AI is generating a response.
 */
export function MessageList({
  messages,
  isLoading,
  currentStep,
  onViewImage,
  conversationId,
}: {
  messages: Message[]
  isLoading: boolean
  currentStep?: { name: string; label: string } | null
  onViewImage?: (citation: Citation) => void
  conversationId: string | null
}) {
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const prevMessageCountRef = useRef(messages.length)

  // Auto-scroll: smooth when new messages arrive, instant during streaming
  useEffect(() => {
    const isNewMessage = messages.length !== prevMessageCountRef.current
    prevMessageCountRef.current = messages.length
    messagesEndRef.current?.scrollIntoView({
      behavior: isNewMessage ? 'smooth' : 'instant',
    })
  }, [messages])

  const showTyping =
    isLoading &&
    messages.length > 0 &&
    (messages[messages.length - 1].role === 'user' ||
      (messages[messages.length - 1].role === 'assistant' &&
        (messages[messages.length - 1].content === '' || currentStep?.name === 'video_render')))

  return (
    <div className="max-w-3xl mx-auto pb-10">
      {messages.map((message) => (
        <MessageItem
          key={message.id}
          message={message}
          onViewImage={onViewImage}
          conversationId={conversationId}
        />
      ))}
      {showTyping && <StepIndicator step={currentStep?.name} label={currentStep?.label} />}
      <div ref={messagesEndRef} className="h-4" />
    </div>
  )
}

