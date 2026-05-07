import { Outlet } from 'react-router-dom'
import { useState, useCallback, useEffect } from 'react'
import Header from './Header'
import Sidebar from './Sidebar'
import { useConversations } from '../../hooks'

export default function AppLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(true)

  const {
    conversations,
    activeId,
    loading,
    refresh,
    loadMessages,
    switchConversation,
    createNew,
    remove,
  } = useConversations()

  const handleSelectConversation = useCallback(async (id: string) => {
    const messages = await loadMessages(id)
    switchConversation(id)
    // Store loaded messages in a global event so ChatWindow can pick them up
    window.dispatchEvent(
      new CustomEvent('conversation:switch', {
        detail: { conversationId: id, messages },
      }),
    )
  }, [loadMessages, switchConversation])

  const handleNewConversation = useCallback(() => {
    createNew()
    window.dispatchEvent(new CustomEvent('conversation:new'))
  }, [createNew])

  const handleDeleteConversation = useCallback(async (id: string) => {
    await remove(id)
    // Refresh the list after deletion
    refresh()
  }, [remove, refresh])

  // Listen for conversation:created events from ChatWindow to refresh sidebar
  useEffect(() => {
    const handleCreated = () => {
      refresh()
    }
    window.addEventListener('conversation:created', handleCreated)
    return () => {
      window.removeEventListener('conversation:created', handleCreated)
    }
  }, [refresh])

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      <Header onToggleSidebar={() => setSidebarOpen((prev) => !prev)} />
      <div className="flex flex-1 overflow-hidden">
        <Sidebar
          open={sidebarOpen}
          conversations={conversations}
          activeConversationId={activeId}
          loading={loading}
          onNewConversation={handleNewConversation}
          onSelectConversation={handleSelectConversation}
          onDeleteConversation={handleDeleteConversation}
        />
        <main className="flex-1 overflow-y-auto p-6">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
