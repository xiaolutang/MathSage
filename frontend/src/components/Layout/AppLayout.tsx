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

  // Helper: close sidebar only on mobile (viewport < md breakpoint)
  const closeSidebarOnMobile = useCallback(() => {
    if (window.innerWidth < 768) {
      setSidebarOpen(false)
    }
  }, [])

  const handleSelectConversation = useCallback(async (id: string) => {
    const messages = await loadMessages(id)
    switchConversation(id)
    // Close sidebar on mobile after selection
    closeSidebarOnMobile()
    window.dispatchEvent(
      new CustomEvent('conversation:switch', {
        detail: { conversationId: id, messages },
      }),
    )
  }, [loadMessages, switchConversation, closeSidebarOnMobile])

  const handleNewConversation = useCallback(() => {
    createNew()
    closeSidebarOnMobile()
    window.dispatchEvent(new CustomEvent('conversation:new'))
  }, [createNew, closeSidebarOnMobile])

  const handleDeleteConversation = useCallback(async (id: string) => {
    const wasActive = activeId === id
    const success = await remove(id)
    if (!success) return
    refresh()
    // If the deleted conversation was active, notify ChatWindow to reset
    if (wasActive) {
      window.dispatchEvent(new CustomEvent('conversation:new'))
    }
  }, [remove, refresh, activeId])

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

  // Close sidebar on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && sidebarOpen) {
        setSidebarOpen(false)
      }
    }
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [sidebarOpen])

  return (
    <div className="h-screen bg-gray-50 flex flex-col overflow-hidden">
      <Header onToggleSidebar={() => setSidebarOpen((prev) => !prev)} />
      <div className="flex flex-1 overflow-hidden relative">
        {/* Mobile backdrop overlay */}
        {sidebarOpen && (
          <div
            className="fixed inset-0 bg-black/40 z-20 md:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-hidden="true"
          />
        )}
        <Sidebar
          open={sidebarOpen}
          conversations={conversations}
          activeConversationId={activeId}
          loading={loading}
          onNewConversation={handleNewConversation}
          onSelectConversation={handleSelectConversation}
          onDeleteConversation={handleDeleteConversation}
        />
        <main className="flex-1 flex flex-col overflow-hidden min-w-0">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
