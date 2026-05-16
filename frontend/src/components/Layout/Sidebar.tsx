import { useState } from 'react'
import type { Conversation } from '../../types'

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------

interface SidebarProps {
  open: boolean
  conversations: Conversation[]
  activeConversationId: string | null
  loading: boolean
  onNewConversation: () => void
  onSelectConversation: (id: string) => void
  onDeleteConversation: (id: string) => void
}

// ---------------------------------------------------------------------------
// Delete confirmation dialog
// ---------------------------------------------------------------------------

function DeleteConfirm({
  title,
  onConfirm,
  onCancel,
}: {
  title: string
  onConfirm: () => void
  onCancel: () => void
}) {
  return (
    <div className="mx-2 mb-1 p-2 bg-red-50 border border-red-200 rounded-lg">
      <p className="text-xs text-red-700 mb-2">
        确定删除「{title.length > 15 ? title.slice(0, 15) + '...' : title}」？
      </p>
      <div className="flex gap-2">
        <button
          type="button"
          onClick={onConfirm}
          className="flex-1 text-xs px-2 py-1 bg-red-600 text-white rounded hover:bg-red-700 transition-colors"
        >
          删除
        </button>
        <button
          type="button"
          onClick={onCancel}
          className="flex-1 text-xs px-2 py-1 bg-slate-200 text-slate-700 rounded hover:bg-slate-300 transition-colors"
        >
          取消
        </button>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Conversation item
// ---------------------------------------------------------------------------

function ConversationItem({
  conversation,
  isActive,
  onSelect,
  onDelete,
}: {
  conversation: Conversation
  isActive: boolean
  onSelect: () => void
  onDelete: () => void
}) {
  const [showDelete, setShowDelete] = useState(false)

  return (
    <>
      <button
        type="button"
        onClick={() => {
          if (!showDelete) onSelect()
        }}
        className={`group w-full flex items-center gap-2 px-3 py-2.5 rounded-lg text-sm text-left transition-colors ${
          isActive
            ? 'bg-blue-50 text-blue-700 font-medium'
            : 'text-slate-700 hover:bg-slate-100'
        }`}
      >
        {/* Chat icon */}
        <svg
          className={`w-4 h-4 flex-shrink-0 ${isActive ? 'text-blue-500' : 'text-slate-400'}`}
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z"
          />
        </svg>

        {/* Title */}
        <span className="flex-1 truncate">{conversation.title || '新对话'}</span>

        {/* Message count badge */}
        {conversation.messageCount > 0 && (
          <span className="text-xs text-slate-400 flex-shrink-0">
            {conversation.messageCount}
          </span>
        )}

        {/* Delete button */}
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation()
            setShowDelete(true)
          }}
          className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-slate-200 transition-all flex-shrink-0"
          title="删除对话"
        >
          <svg className="w-3.5 h-3.5 text-slate-400 hover:text-red-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16" />
          </svg>
        </button>
      </button>

      {showDelete && (
        <DeleteConfirm
          title={conversation.title}
          onConfirm={() => {
            onDelete()
            setShowDelete(false)
          }}
          onCancel={() => setShowDelete(false)}
        />
      )}
    </>
  )
}

// ---------------------------------------------------------------------------
// Sidebar component
// ---------------------------------------------------------------------------

export default function Sidebar({
  open,
  conversations,
  activeConversationId,
  loading,
  onNewConversation,
  onSelectConversation,
  onDeleteConversation,
}: SidebarProps) {
  return (
    <aside
      className={`bg-white border-r border-slate-200 transition-all duration-300 flex-shrink-0 flex flex-col
        fixed md:relative z-30 top-0 left-0 h-full
        overflow-hidden
        ${open ? 'w-64' : 'w-0 md:w-0'}
        md:overflow-hidden
      `}
    >
      {/* Mobile: use translate for slide animation */}
      <div className={`flex flex-col h-full w-64 min-w-64 transition-transform duration-300 md:transition-none ${open ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}`}>
        {/* Header with new conversation button */}
        <div className="p-3 border-b border-slate-100">
          <button
            type="button"
            onClick={onNewConversation}
            className="w-full flex items-center justify-center gap-2 px-3 py-2 bg-blue-600 text-white text-sm font-medium rounded-lg hover:bg-blue-700 transition-colors"
          >
            <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
            </svg>
            新建对话
          </button>
        </div>

        {/* Conversation list */}
        <div className="flex-1 overflow-y-auto p-2">
          <p className="px-3 py-1.5 text-xs font-medium text-slate-400 uppercase tracking-wider">
            历史会话
          </p>

          {loading && conversations.length === 0 && (
            <div className="px-3 py-4 text-center">
              <div className="inline-block w-4 h-4 border-2 border-slate-300 border-t-blue-500 rounded-full animate-spin" />
              <p className="text-xs text-slate-400 mt-2">加载中...</p>
            </div>
          )}

          {!loading && conversations.length === 0 && (
            <p className="px-3 py-4 text-xs text-slate-400 text-center">
              暂无历史会话
            </p>
          )}

          <div className="space-y-0.5">
            {conversations.map((conv) => (
              <ConversationItem
                key={conv.id}
                conversation={conv}
                isActive={conv.id === activeConversationId}
                onSelect={() => onSelectConversation(conv.id)}
                onDelete={() => onDeleteConversation(conv.id)}
              />
            ))}
          </div>
        </div>

        {/* Footer */}
        <div className="p-3 border-t border-slate-100">
          <p className="text-xs text-slate-400 text-center">
            {conversations.length} 个会话
          </p>
        </div>
      </div>
    </aside>
  )
}
