interface HeaderProps {
  onToggleSidebar: () => void
}

export default function Header({ onToggleSidebar }: HeaderProps) {
  return (
    <header className="bg-white border-b border-gray-200 px-4 py-3 flex items-center justify-between shadow-sm">
      <div className="flex items-center gap-3">
        <button
          type="button"
          className="p-2 rounded-md hover:bg-gray-100 transition-colors"
          onClick={onToggleSidebar}
          aria-label="Toggle sidebar"
        >
          <svg className="w-5 h-5 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
          </svg>
        </button>
        <h1 className="text-xl font-semibold text-gray-800">RAG Demo</h1>
      </div>
      <nav className="flex items-center gap-4">
        <a href="#" className="text-sm text-gray-600 hover:text-gray-900 transition-colors">
          Settings
        </a>
        <a href="#" className="text-sm text-gray-600 hover:text-gray-900 transition-colors">
          Help
        </a>
      </nav>
    </header>
  )
}
