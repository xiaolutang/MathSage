import { describe, expect, it } from 'vitest'

import type { Message } from '../../types'
import { needsAssistantRestore, isReplyPersistedAfterStop } from './conversationRestore'
import type { StopSnapshot } from './conversationRestore'

function buildMessage(overrides: Partial<Message>): Message {
  return {
    id: overrides.id ?? 'msg-1',
    role: overrides.role ?? 'user',
    content: overrides.content ?? 'test',
    createdAt: overrides.createdAt ?? new Date('2024-01-01T00:00:00Z'),
    citations: overrides.citations,
  }
}

function snapshot(overrides: Partial<StopSnapshot> = {}): StopSnapshot {
  return {
    messageCount: overrides.messageCount ?? 2,
  }
}

describe('needsAssistantRestore', () => {
  it('returns false for an empty conversation', () => {
    expect(needsAssistantRestore([])).toBe(false)
  })

  it('returns true when the latest message is still from the user', () => {
    expect(
      needsAssistantRestore([
        buildMessage({ role: 'user', content: '什么是函数' }),
      ]),
    ).toBe(true)
  })

  it('returns true when the latest assistant placeholder is empty', () => {
    expect(
      needsAssistantRestore([
        buildMessage({ id: 'user-1', role: 'user', content: '什么是函数' }),
        buildMessage({ id: 'assistant-1', role: 'assistant', content: '   ' }),
      ]),
    ).toBe(true)
  })

  it('returns false when the latest assistant message already has content', () => {
    expect(
      needsAssistantRestore([
        buildMessage({ id: 'user-1', role: 'user', content: '什么是函数' }),
        buildMessage({ id: 'assistant-1', role: 'assistant', content: '函数是一种映射关系。' }),
      ]),
    ).toBe(false)
  })
})

describe('isReplyPersistedAfterStop', () => {
  it('returns false when server returns empty messages', () => {
    expect(isReplyPersistedAfterStop([], snapshot())).toBe(false)
  })

  it('returns false when server has fewer messages than local (backend not yet persisted)', () => {
    // Local had 4 messages, server only has 2 (previous turn)
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'old question' }),
      buildMessage({ id: 'a1', role: 'assistant', content: 'old answer' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 4 }))).toBe(false)
  })

  it('returns false when last server message is still an empty assistant (pending)', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot())).toBe(false)
  })

  it('returns true when backend fills in the pending assistant (empty → non-empty)', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 2 }))).toBe(true)
  })

  it('returns false when last server message is a user message', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 1 }))).toBe(false)
  })

  // --- Regression: Finding 1 — false positive on existing conversations ---
  it('returns false when server returns old turn (fewer messages than local snapshot)', () => {
    // User stopped before backend persisted the new turn.
    // Local had 4 msgs, server only has 2 from previous turn
    const server = [
      buildMessage({ id: 'u-old', role: 'user', content: '旧问题' }),
      buildMessage({ id: 'a-old', role: 'assistant', content: '旧回答' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 4 }))).toBe(false)
  })

  // --- Regression: Finding 2 — same content, newly persisted ---
  // Backend contract: pending row is empty until finalization.
  // After finalization, assistant content is non-empty regardless of local state.
  it('returns true when content matches local but backend finalized (non-empty assistant)', () => {
    // Stop after last token, before done. Backend finalizes.
    // Server: [user, assistant(full content + citations)]
    // Local: [user, assistant(same full content)]
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({
        id: 'a1',
        role: 'assistant',
        content: '函数是一种映射关系。',
        citations: [{ id: 1, source: 'math.pdf', page: 42, text: '' } as any],
      }),
    ]
    expect(
      isReplyPersistedAfterStop(server, snapshot({ messageCount: 2 })),
    ).toBe(true)
  })

  it('returns true when local had partial tokens and server has full answer', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 2 }))).toBe(true)
  })
})
