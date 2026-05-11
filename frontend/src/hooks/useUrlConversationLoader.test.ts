import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'

// Mock fetchConversationMessages
vi.mock('../services/api', () => ({
  fetchConversationMessages: vi.fn(),
}))

// Mock conversationRestore helpers
vi.mock('../components/Chat/conversationRestore', () => ({
  needsAssistantRestore: vi.fn(),
  isReplyPersistedAfterStop: vi.fn(),
  RESTORE_POLL_INTERVAL_MS: 50,
  RESTORE_POLL_TIMEOUT_MS: 200,
}))

import { useUrlConversationLoader } from './useUrlConversationLoader'
import { fetchConversationMessages } from '../services/api'
import { needsAssistantRestore, isReplyPersistedAfterStop } from '../components/Chat/conversationRestore'

const mockFetch = fetchConversationMessages as unknown as ReturnType<typeof vi.fn>
const mockNeedsRestore = needsAssistantRestore as unknown as ReturnType<typeof vi.fn>
const mockIsReplyPersisted = isReplyPersistedAfterStop as unknown as ReturnType<typeof vi.fn>

describe('useUrlConversationLoader', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    mockFetch.mockReset()
    mockNeedsRestore.mockReset()
    mockIsReplyPersisted.mockReset()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('calls newConversation when urlConversationId is undefined', () => {
    const newConversation = vi.fn()
    const loadConversation = vi.fn()
    const navigate = vi.fn()

    // Start with a URL id, then switch to undefined to trigger newConversation
    const { rerender } = renderHook(
      ({ urlId }: { urlId: string | undefined }) =>
        useUrlConversationLoader({
          urlConversationId: urlId,
          conversationId: null,
          messages: [],
          needsReconcile: false,
          loadConversation,
          newConversation,
          navigate,
        }),
      { initialProps: { urlId: 'conv-1' as string | undefined } },
    )

    rerender({ urlId: undefined })
    expect(newConversation).toHaveBeenCalled()
  })

  it('loads conversation when urlConversationId changes', async () => {
    const newConversation = vi.fn()
    const loadConversation = vi.fn()
    const navigate = vi.fn()
    mockFetch.mockResolvedValue({
      messages: [
        { role: 'user', content: 'hello', created_at: '2024-01-01' },
        { role: 'assistant', content: 'hi', created_at: '2024-01-01' },
      ],
    })
    mockNeedsRestore.mockReturnValue(false)

    const { rerender } = renderHook(
      ({ urlId }: { urlId: string }) =>
        useUrlConversationLoader({
          urlConversationId: urlId,
          conversationId: null,
          messages: [],
          needsReconcile: false,
          loadConversation,
          newConversation,
          navigate,
        }),
      { initialProps: { urlId: 'conv-1' } },
    )

    // Flush microtasks for async loadWithRetry
    await act(async () => {
      await vi.runOnlyPendingTimersAsync()
    })

    expect(mockFetch).toHaveBeenCalledWith('conv-1')
    expect(loadConversation).toHaveBeenCalledWith('conv-1', expect.any(Array))
    expect(newConversation).not.toHaveBeenCalled()
  })

  it('calls onReconcileFailed when reconcile polling times out', async () => {
    const onReconcileFailed = vi.fn()
    const loadConversation = vi.fn()
    const newConversation = vi.fn()
    const navigate = vi.fn()
    mockFetch.mockResolvedValue({ messages: [] })
    mockIsReplyPersisted.mockReturnValue(false)

    renderHook(() =>
      useUrlConversationLoader({
        urlConversationId: undefined,
        conversationId: 'conv-1',
        messages: [{ id: '1', role: 'user', content: 'q', createdAt: '' }],
        needsReconcile: true,
        loadConversation,
        newConversation,
        navigate,
        onReconcileFailed,
      }),
    )

    // Advance past timeout
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300)
    })

    expect(onReconcileFailed).toHaveBeenCalled()
  })

  it('navigates to / on fetch error', async () => {
    const loadConversation = vi.fn()
    const newConversation = vi.fn()
    const navigate = vi.fn()
    mockFetch.mockRejectedValue(new Error('Network error'))

    renderHook(
      ({ urlId }: { urlId: string }) =>
        useUrlConversationLoader({
          urlConversationId: urlId,
          conversationId: null,
          messages: [],
          needsReconcile: false,
          loadConversation,
          newConversation,
          navigate,
        }),
      { initialProps: { urlId: 'conv-err' } },
    )

    await act(async () => {
      await vi.runOnlyPendingTimersAsync()
    })

    expect(navigate).toHaveBeenCalledWith('/', { replace: true })
  })

  it('skips loading when conversation already loaded in useChat', async () => {
    const loadConversation = vi.fn()
    const newConversation = vi.fn()
    const navigate = vi.fn()

    renderHook(() =>
      useUrlConversationLoader({
        urlConversationId: 'conv-same',
        conversationId: 'conv-same',
        messages: [{ id: '1', role: 'user', content: 'q', createdAt: '' }],
        needsReconcile: false,
        loadConversation,
        newConversation,
        navigate,
      }),
    )

    await act(async () => {
      await vi.runOnlyPendingTimersAsync()
    })

    expect(mockFetch).not.toHaveBeenCalled()
  })
})
