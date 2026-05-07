// Message types for chat communication
export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
  createdAt: Date
}

export interface Citation {
  bookName: string
  chapter: string
  section: string
  page: number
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
