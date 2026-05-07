export default function ChatPage() {
  return (
    <div className="max-w-4xl mx-auto">
      <div className="text-center py-12">
        <h2 className="text-2xl font-bold text-gray-800 mb-4">
          Welcome to RAG Demo
        </h2>
        <p className="text-gray-600 mb-8">
          Upload documents and ask questions. The system will retrieve relevant
          information and generate answers with source citations.
        </p>
        <div className="flex justify-center gap-4">
          <button
            type="button"
            className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors font-medium"
          >
            New Chat
          </button>
          <button
            type="button"
            className="px-4 py-2 bg-white text-gray-700 border border-gray-300 rounded-md hover:bg-gray-50 transition-colors font-medium"
          >
            Upload Document
          </button>
        </div>
      </div>
    </div>
  )
}
