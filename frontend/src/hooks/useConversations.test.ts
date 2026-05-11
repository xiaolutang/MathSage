import { describe, expect, it } from 'vitest'
import { toMessage } from './useConversations'

describe('toMessage citations sanitization', () => {
  const baseMsg = {
    role: 'assistant',
    content: 'test',
    created_at: new Date().toISOString(),
  }

  it('returns empty array when citations is undefined', () => {
    const msg = toMessage({ ...baseMsg })
    expect(msg.citations).toEqual([])
  })

  it('filters out null elements', () => {
    const msg = toMessage({
      ...baseMsg,
      citations: [null, { source_book: 'book', chapter: 'ch', section: 's', page: 1 }, null] as Array<Record<string, unknown>>,
    })
    expect(msg.citations).toHaveLength(1)
    expect(msg.citations![0]!.source_book).toBe('book')
  })

  it('filters out non-object elements (number, string)', () => {
    const msg = toMessage({
      ...baseMsg,
      citations: [42, 'bad', { source_book: 'ok', chapter: '', section: '', page: 0 }] as Array<Record<string, unknown>>,
    })
    expect(msg.citations).toHaveLength(1)
    expect(msg.citations![0]!.source_book).toBe('ok')
  })

  it('returns empty array for non-array citations value', () => {
    const msg = toMessage({
      ...baseMsg,
      citations: { foo: 'bar' } as unknown as Array<Record<string, unknown>>,
    })
    expect(msg.citations).toEqual([])
  })

  it('filters out objects missing source_book', () => {
    const msg = toMessage({
      ...baseMsg,
      citations: [{ chapter: 'ch' }] as Array<Record<string, unknown>>,
    })
    expect(msg.citations).toEqual([])
  })
})
