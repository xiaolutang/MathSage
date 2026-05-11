import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import type { SSEEvent } from '../types'

// Mock sendChatMessage to capture the event callback and controller
let capturedOnEvent: ((event: SSEEvent) => void) | null = null
let capturedController: AbortController | null = null

vi.mock('../services/api', () => ({
  sendChatMessage: vi.fn((_message: string, _convId: string | null, onEvent: (event: SSEEvent) => void) => {
    capturedOnEvent = onEvent
    capturedController = new AbortController()
    return capturedController
  }),
}))

import { useChat } from './useChat'

describe('useChat', () => {
  beforeEach(() => {
    capturedOnEvent = null
    capturedController = null
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('sets needsReconcile=true after stopGeneration', () => {
    const { result } = renderHook(() => useChat())

    act(() => {
      result.current.sendMessage('test question')
    })

    expect(result.current.isLoading).toBe(true)
    expect(result.current.needsReconcile).toBe(false)

    act(() => {
      result.current.stopGeneration()
    })

    expect(result.current.isLoading).toBe(false)
    expect(result.current.needsReconcile).toBe(true)
  })

  it('clears needsReconcile when loading a conversation', () => {
    const { result } = renderHook(() => useChat())

    // Set needsReconcile via stop
    act(() => { result.current.sendMessage('test') })
    act(() => { result.current.stopGeneration() })
    expect(result.current.needsReconcile).toBe(true)

    // Clear via loadConversation
    act(() => {
      result.current.loadConversation('conv-1', [])
    })
    expect(result.current.needsReconcile).toBe(false)
  })

  it('does not overwrite done.answer with stale RAF-buffered content', () => {
    const { result } = renderHook(() => useChat())

    act(() => {
      result.current.sendMessage('test')
    })

    // Simulate partial token
    act(() => {
      capturedOnEvent!({ type: 'token', content: '部分内容' })
    })

    // Simulate done with full answer (different from buffered content)
    act(() => {
      capturedOnEvent!({
        type: 'done',
        rewritten_query: 'test',
        answer: '完整答案，包含所有内容',
      })
    })

    // Flush any pending RAF timers
    act(() => {
      vi.runAllTimers()
    })

    // The last assistant message should have the done.answer, not the stale token
    const lastMsg = result.current.messages[result.current.messages.length - 1]
    expect(lastMsg.role).toBe('assistant')
    expect(lastMsg.content).toBe('完整答案，包含所有内容')
  })

  it('clears needsReconcile when done event is received', () => {
    const { result } = renderHook(() => useChat())

    act(() => { result.current.sendMessage('test') })

    // Simulate done
    act(() => {
      capturedOnEvent!({
        type: 'done',
        rewritten_query: 'test',
        answer: 'answer',
      })
    })

    expect(result.current.needsReconcile).toBe(false)
    expect(result.current.isLoading).toBe(false)
  })

  it('clears needsReconcile when error event is received', () => {
    const { result } = renderHook(() => useChat())

    act(() => { result.current.sendMessage('test') })

    act(() => {
      capturedOnEvent!({
        type: 'error',
        message: 'Something went wrong',
        code: 'AGENT_ERROR',
      })
    })

    expect(result.current.needsReconcile).toBe(false)
    expect(result.current.isLoading).toBe(false)
    expect(result.current.error).toBe('Something went wrong')
  })

  it('clears needsReconcile when clearMessages is called', () => {
    const { result } = renderHook(() => useChat())

    act(() => { result.current.sendMessage('test') })
    act(() => { result.current.stopGeneration() })
    expect(result.current.needsReconcile).toBe(true)

    act(() => { result.current.clearMessages() })
    expect(result.current.needsReconcile).toBe(false)
  })

  it('blocks sendMessage while needsReconcile is true (stop → immediate resend blocked)', () => {
    const { result } = renderHook(() => useChat())

    // First send
    act(() => { result.current.sendMessage('first question') })
    expect(result.current.messages.length).toBe(2) // user + assistant placeholder

    // Stop → sets needsReconcile
    act(() => { result.current.stopGeneration() })
    expect(result.current.needsReconcile).toBe(true)

    // Attempt to send again while reconciling → should be blocked
    act(() => { result.current.sendMessage('second question') })
    // Messages should NOT have grown (send was rejected)
    expect(result.current.messages.length).toBe(2)
  })

  it('clearReconcile clears needsReconcile allowing sendMessage again', () => {
    const { result } = renderHook(() => useChat())

    act(() => { result.current.sendMessage('test') })
    act(() => { result.current.stopGeneration() })
    expect(result.current.needsReconcile).toBe(true)

    // clearReconcile simulates reconcile timeout → user can continue
    act(() => { result.current.clearReconcile() })
    expect(result.current.needsReconcile).toBe(false)

    // sendMessage should now work
    act(() => { result.current.sendMessage('next question') })
    expect(result.current.messages.length).toBe(4) // 2 from first + 2 from second
  })

  it('sanitizes malformed citation events from SSE', () => {
    const { result } = renderHook(() => useChat())

    act(() => { result.current.sendMessage('test') })

    // Simulate citation event with null/primitive/missing-field elements
    act(() => {
      capturedOnEvent!({
        type: 'citation',
        citations: [
          null,
          'invalid string',
          42,
          { wrong_field: 'no source_book' },
          { source_book: '高中数学必修一', chapter: '第一章', page: 10, chunk_type: 'text' },
        ] as any,
      })
    })

    const lastMsg = result.current.messages[result.current.messages.length - 1]
    expect(lastMsg.role).toBe('assistant')
    // Only the valid citation should survive
    expect(lastMsg.citations).toHaveLength(1)
    expect(lastMsg.citations![0]!.source_book).toBe('高中数学必修一')
  })
})
