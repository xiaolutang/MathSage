/**
 * TypingIndicator shows an animated "..." bubble to indicate the AI is generating a response.
 */
export function TypingIndicator() {
  return (
    <div className="flex justify-start mb-4">
      <div className="bg-white border border-slate-200 shadow-sm rounded-2xl px-4 py-3">
        <div className="flex items-center gap-1.5">
          <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
          <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
          <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
        </div>
      </div>
    </div>
  )
}
