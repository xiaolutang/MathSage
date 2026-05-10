import { describe, expect, it } from 'vitest'

import type { Message } from '../../types'
import { needsAssistantRestore } from './conversationRestore'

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
