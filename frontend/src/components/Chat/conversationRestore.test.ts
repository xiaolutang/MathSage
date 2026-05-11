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
    lastAssistantContent: overrides.lastAssistantContent ?? '',
    lastAssistantCitationCount: overrides.lastAssistantCitationCount ?? 0,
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
    // Local had 4 messages, server only has 2 (previous turn) → false positive prevented
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'old question' }),
      buildMessage({ id: 'a1', role: 'assistant', content: 'old answer' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 4 }))).toBe(false)
  })

  it('returns false when last server message is still an empty assistant', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot())).toBe(false)
  })

  it('returns true when backend fills in the pending assistant (same count, empty → non-empty)', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 2, lastAssistantContent: '' }))).toBe(true)
  })

  it('returns true when partial tokens were received before stop and server content differs', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 2, lastAssistantContent: '函数是' }))).toBe(true)
  })

  it('returns false when server content matches local and no new citations (no change yet)', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是' }),
    ]
    expect(isReplyPersistedAfterStop(server, snapshot({ messageCount: 2, lastAssistantContent: '函数是' }))).toBe(false)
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
    // Local had: [old_user, old_assistant, new_user, new_assistant(partial)] (4 msgs)
    // Server still has: [old_user, old_assistant] (2 msgs)
    const server = [
      buildMessage({ id: 'u-old', role: 'user', content: '旧问题' }),
      buildMessage({ id: 'a-old', role: 'assistant', content: '旧回答' }),
    ]
    expect(
      isReplyPersistedAfterStop(server, snapshot({ messageCount: 4, lastAssistantContent: '部分内容' })),
    ).toBe(false)
  })

  // --- Regression: Finding 2 — same content, new citations ---
  it('returns true when content unchanged but citations appeared (metadata change)', () => {
    // Stop after last token but before citation event.
    // Server persists same text with citations.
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
      isReplyPersistedAfterStop(
        server,
        snapshot({ messageCount: 2, lastAssistantContent: '函数是一种映射关系。', lastAssistantCitationCount: 0 }),
      ),
    ).toBe(true)
  })

  it('returns false when content and citations both match local (no change yet)', () => {
    const citations = [{ id: 1, source: 'math.pdf', page: 42, text: '' } as any]
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。', citations }),
    ]
    expect(
      isReplyPersistedAfterStop(
        server,
        snapshot({ messageCount: 2, lastAssistantContent: '函数是一种映射关系。', lastAssistantCitationCount: 1 }),
      ),
    ).toBe(false)
  })
})
