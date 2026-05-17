import { describe, it, expect, vi, beforeAll } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MessageList } from './MessageList'
import type { Message } from '../../types'

describe('MessageList', () => {
  const mockMessages: Message[] = [
    { id: '1', role: 'user', content: 'Hello', createdAt: new Date() },
    { id: '2', role: 'assistant', content: 'World', createdAt: new Date() }
  ]

  beforeAll(() => {
    window.HTMLElement.prototype.scrollIntoView = vi.fn()
  })

  it('shows StepIndicator when loading and last message is empty assistant message', () => {
    const messages: Message[] = [
      { id: '1', role: 'user', content: 'Hello', createdAt: new Date() },
      { id: '2', role: 'assistant', content: '', createdAt: new Date() }
    ]
    render(
      <MessageList
        messages={messages}
        isLoading={true}
        currentStep={{ name: 'generate', label: 'Generating...' }}
        conversationId="conv1"
      />
    )
    expect(screen.getByText('正在组织回答...')).toBeDefined()
  })

  it('hides StepIndicator when loading but assistant has content (not video_render)', () => {
    render(
      <MessageList
        messages={mockMessages}
        isLoading={true}
        currentStep={{ name: 'generate', label: 'Generating...' }}
        conversationId="conv1"
      />
    )
    expect(screen.queryByText('正在组织回答...')).toBeNull()
  })

  it('shows StepIndicator when loading and currentStep is video_render even if assistant has content', () => {
    render(
      <MessageList
        messages={mockMessages}
        isLoading={true}
        currentStep={{ name: 'video_render', label: '🎬 正在生成教学视频...' }}
        conversationId="conv1"
      />
    )
    expect(screen.getByText('正在生成教学视频...')).toBeDefined()
  })

  it('hides StepIndicator when not loading', () => {
    render(
      <MessageList
        messages={mockMessages}
        isLoading={false}
        currentStep={{ name: 'video_render', label: '🎬 正在生成教学视频...' }}
        conversationId="conv1"
      />
    )
    expect(screen.queryByText('🎬 正在生成教学视频...')).toBeNull()
  })
})
