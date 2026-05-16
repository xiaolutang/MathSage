import { useState } from 'react'
import { Plus, MessageSquare, Trash2 } from 'lucide-react'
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
    <div className="mx-3 mb-2 p-3 bg-red-50 border border-red-100 rounded-xl shadow-sm">
      <p className="text-xs text-red-700 mb-3 leading-relaxed">
        确定删除「{title.length > 15 ? title.slice(0, 15) + '...' : title}」？
      </p>
      <div className="flex gap-2">
        <button
          type="button"
          onClick={onConfirm}
          className="flex-1 text-xs px-2 py-1.5 bg-red-600 text-white rounded-lg hover:bg-red-700 transition-colors font-medium"
        >
          删除
        </button>
        <button
          type="button"
          onClick={onCancel}
          className="flex-1 text-xs px-2 py-1.5 bg-white text-slate-600 border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors"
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
        className={`group w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm text-left transition-all duration-200 ${
          isActive
            ? 'bg-blue-50 text-blue-600 font-semibold shadow-sm ring-1 ring-blue-100/50'
            : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
        }`}
      >
        {/* Chat icon */}
        <MessageSquare
          className={`w-4 h-4 flex-shrink-0 transition-colors ${
            isActive ? 'text-blue-500' : 'text-slate-400 group-hover:text-slate-500'
          }`}
        />

        {/* Title */}
        <span className="flex-1 truncate">{conversation.title || '新对话'}</span>

        {/* Message count badge */}
        {conversation.messageCount > 0 && (
          <span className={`text-xs flex-shrink-0 px-1.5 py-0.5 rounded-md ${
            isActive ? 'bg-blue-100 text-blue-700' : 'bg-slate-100 text-slate-500'
          }`}>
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
          className="opacity-0 group-hover:opacity-100 p-1.5 rounded-lg hover:bg-white hover:shadow-sm hover:text-red-500 transition-all flex-shrink-0 text-slate-400"
          title="删除对话"
        >
          <Trash2 className="w-3.5 h-3.5" />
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
      className={`bg-slate-50/50 border-r border-slate-200/60 transition-all duration-300 flex-shrink-0 flex flex-col
        fixed md:relative z-30 top-0 left-0 h-full
        ${open ? 'w-72' : 'w-0 md:w-0'}
        overflow-hidden
      `}
    >
      {/* Container to maintain width when collapsing */}
      <div className={`flex flex-col h-full w-72 min-w-72 transition-transform duration-300 md:transition-none ${open ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}`}>
        {/* Header with new conversation button */}
        <div className="p-4 border-b border-slate-200/40">
          <button
            type="button"
            onClick={onNewConversation}
            className="w-full flex items-center justify-center gap-2.5 px-4 py-2.5 bg-blue-600 text-white text-sm font-semibold rounded-xl hover:bg-blue-700 transition-all hover:shadow-md hover:shadow-blue-200 active:scale-[0.98]"
          >
            <Plus className="w-4.5 h-4.5" />
            新建对话
          </button>
        </div>

        {/* Conversation list */}
        <div className="flex-1 overflow-y-auto p-3 custom-scrollbar">
          <p className="px-3 py-2 text-[11px] font-bold text-slate-400 uppercase tracking-[0.1em]">
            历史会话
          </p>

          {loading && conversations.length === 0 && (
            <div className="px-3 py-8 text-center">
              <div className="inline-block w-5 h-5 border-2 border-slate-200 border-t-blue-500 rounded-full animate-spin" />
              <p className="text-xs text-slate-400 mt-3 font-medium">加载中...</p>
            </div>
          )}

          {!loading && conversations.length === 0 && (
            <div className="px-3 py-10 text-center">
              <MessageSquare className="w-8 h-8 text-slate-200 mx-auto mb-3" />
              <p className="text-xs text-slate-400 font-medium">
                暂无历史会话
              </p>
            </div>
          )}

          <div className="space-y-1 mt-1">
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
        <div className="p-4 border-t border-slate-200/40 bg-white/50">
          <div className="flex items-center justify-between px-2">
            <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
              会话统计
            </span>
            <span className="text-xs font-bold text-slate-600 bg-slate-100 px-2 py-0.5 rounded-full">
              {conversations.length}
            </span>
          </div>
        </div>
      </div>
    </aside>
  )
}

