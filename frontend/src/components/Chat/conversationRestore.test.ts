import { describe, expect, it } from 'vitest'

import type { Message } from '../../types'
import { needsAssistantRestore, isReplyPersistedAfterStop } from './conversationRestore'

function buildMessage(overrides: Partial<Message>): Message {
  return {
    id: overrides.id ?? 'msg-1',
    role: overrides.role ?? 'user',
    content: overrides.content ?? 'test',
    createdAt: overrides.createdAt ?? new Date('2024-01-01T00:00:00Z'),
    citations: overrides.citations,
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
    expect(isReplyPersistedAfterStop([], '')).toBe(false)
  })

  it('returns false when last server message is still an empty assistant', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '' }),
    ]
    expect(isReplyPersistedAfterStop(server, '')).toBe(false)
  })

  it('returns true when backend fills in the pending assistant (same count, empty → non-empty)', () => {
    // Stop scenario: local has [user, assistant(empty)], server now has [user, assistant(filled)]
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。' }),
    ]
    expect(isReplyPersistedAfterStop(server, '')).toBe(true)
  })

  it('returns true when partial tokens were received before stop and server content differs', () => {
    // Stop scenario: local had "函数是", server now has full "函数是一种映射关系。"
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是一种映射关系。' }),
    ]
    expect(isReplyPersistedAfterStop(server, '函数是')).toBe(true)
  })

  it('returns false when server content matches local (no change yet)', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
      buildMessage({ id: 'a1', role: 'assistant', content: '函数是' }),
    ]
    expect(isReplyPersistedAfterStop(server, '函数是')).toBe(false)
  })

  it('returns false when last server message is a user message', () => {
    const server = [
      buildMessage({ id: 'u1', role: 'user', content: 'test' }),
    ]
    expect(isReplyPersistedAfterStop(server, '')).toBe(false)
  })
})
