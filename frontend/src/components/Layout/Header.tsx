import { Menu, Sparkles } from 'lucide-react'

interface HeaderProps {
  onToggleSidebar: () => void
}

export default function Header({ onToggleSidebar }: HeaderProps) {
  return (
    <header className="bg-white border-b border-slate-200 px-3 sm:px-4 py-3 flex items-center justify-between shadow-sm flex-shrink-0 z-10">
      <div className="flex items-center gap-2 sm:gap-3 min-w-0">
        <button
          type="button"
          className="p-2 rounded-md hover:bg-slate-100 transition-colors flex-shrink-0"
          onClick={onToggleSidebar}
          aria-label="Toggle sidebar"
        >
          <Menu className="w-5 h-5 text-slate-600" />
        </button>
        <div className="flex items-center gap-2">
          <Sparkles className="w-5 h-5 text-blue-600" />
          <h1 className="text-lg sm:text-xl font-semibold text-slate-800 truncate">RAG Demo</h1>
        </div>
      </div>
      <nav className="hidden sm:flex items-center gap-4 flex-shrink-0">
        <span className="text-sm text-slate-500">
          智能问答助手
        </span>
      </nav>
    </header>
  )
}
