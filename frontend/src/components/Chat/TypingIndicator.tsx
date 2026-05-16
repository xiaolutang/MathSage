import { motion, AnimatePresence } from 'framer-motion'

/**
 * StepIndicator shows the current AI processing step with a pulsing dot.
 * Falls back to animated dots when no step is provided.
 */
export function StepIndicator({ step }: { step?: string | null }) {
  return (
    <div className="flex justify-start mb-4">
      <div className="bg-white border border-slate-200 shadow-sm rounded-2xl px-4 py-3">
        <AnimatePresence mode="wait">
          {step ? (
            <motion.div
              key={step}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.2 }}
              className="flex items-center gap-2"
            >
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-blue-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-blue-500" />
              </span>
              <span className="text-xs text-slate-600">{step}</span>
            </motion.div>
          ) : (
            <div className="flex items-center gap-1.5">
              <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
              <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
              <div className="w-2 h-2 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
            </div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
