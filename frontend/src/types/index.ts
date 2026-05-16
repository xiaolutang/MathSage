// Message types for chat communication
export interface Message {
  id: string
  /** Backend database integer ID (set when loaded from API, null for streaming messages). */
  dbId?: number | null
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  /** Video URL from backend video SSE event. */
  video_url?: string
  /** Video title from backend video SSE event. */
  video_title?: string
  /** Video duration in seconds from backend video SSE event. */
  video_duration?: number
  createdAt: Date
}

export interface Citation {
  source_book: string
  chapter: string
  section: string
  page: number
  chunk_type?: string
  preview?: string
}

export interface Conversation {
  id: string
  title: string
  createdAt: Date
  updatedAt: Date
  messageCount: number
}

export interface Document {
  id: string
  name: string
  status: 'uploading' | 'processing' | 'ready' | 'error'
  uploadedAt: Date
}

// SSE event types from backend
export interface SSETokenEvent {
  type: 'token'
  content: string
}

export interface SSECitationEvent {
  type: 'citation'
  citations: Citation[]
}

export interface SSEDoneEvent {
  type: 'done'
  rewritten_query: string
  retrieved_contexts?: string[]
  /** Full answer from server — used as authoritative content to prevent dropped-token display issues */
  answer?: string
}

export interface SSEVideoEvent {
  type: 'video'
  video_url: string
  title: string
  duration: number
}

export interface SSEErrorEvent {
  type: 'error'
  message: string
  code: string
}

export interface SSEStepEvent {
  type: 'step'
  step_name: string
  step_label: string
}

export type SSEEvent = SSETokenEvent | SSECitationEvent | SSEVideoEvent | SSEDoneEvent | SSEErrorEvent | SSEStepEvent
