interface SidebarProps {
  open: boolean
}

export default function Sidebar({ open }: SidebarProps) {
  return (
    <aside
      className={`bg-white border-r border-gray-200 transition-all duration-300 ${
        open ? 'w-64' : 'w-0'
      } overflow-hidden flex-shrink-0`}
    >
      <div className="p-4 w-64">
        <h2 className="text-sm font-medium text-gray-500 uppercase tracking-wider mb-4">
          Navigation
        </h2>
        <ul className="space-y-1">
          <li>
            <a
              href="#"
              className="block px-3 py-2 rounded-md text-sm font-medium bg-blue-50 text-blue-700"
            >
              Chat
            </a>
          </li>
          <li>
            <a
              href="#"
              className="block px-3 py-2 rounded-md text-sm font-medium text-gray-700 hover:bg-gray-100 transition-colors"
            >
              Documents
            </a>
          </li>
          <li>
            <a
              href="#"
              className="block px-3 py-2 rounded-md text-sm font-medium text-gray-700 hover:bg-gray-100 transition-colors"
            >
              History
            </a>
          </li>
        </ul>

        <h2 className="text-sm font-medium text-gray-500 uppercase tracking-wider mb-4 mt-8">
          Collections
        </h2>
        <ul className="space-y-1">
          <li>
            <a
              href="#"
              className="block px-3 py-2 rounded-md text-sm font-medium text-gray-700 hover:bg-gray-100 transition-colors"
            >
              Default Collection
            </a>
          </li>
        </ul>
      </div>
    </aside>
  )
}
