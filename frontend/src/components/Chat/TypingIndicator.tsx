import { motion, AnimatePresence } from 'framer-motion'

/**
 * Mapping for AI processing steps to icons and labels.
 * Includes all steps defined in the architecture and B01/B09.
 */
const STEP_MAP: Record<string, { icon: string; label: string }> = {
  rewrite: { icon: '🔍', label: '正在理解你的问题...' },
  retrieve: { icon: '📚', label: '正在检索教材...' },
  assess: { icon: '⚖️', label: '正在评估相关性...' },
  intent: { icon: '🎯', label: '正在确认意图...' },
  generate: { icon: '✍️', label: '正在组织回答...' },
  video_render: { icon: '🎬', label: '正在生成教学视频...' },
}

/**
 * StepIndicator shows the current AI processing step with an icon and label.
 * Falls back to animated dots when no step is provided, or uses step_label
 * if the step_name is not in the mapping table.
 */
export function StepIndicator({ step, label }: { step?: string | null; label?: string | null }) {
  const mapped = step ? STEP_MAP[step] : null
  const displayLabel = mapped?.label || label || '正在准备...'
  const displayIcon = mapped?.icon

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
              {displayIcon ? (
                <span className="text-sm">{displayIcon}</span>
              ) : (
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-blue-400 opacity-75" />
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-blue-500" />
                </span>
              )}
              <span className="text-xs text-slate-600 font-medium">{displayLabel}</span>
            </motion.div>
          ) : (
            <div className="flex items-center gap-1.5 h-4">
              <div className="w-1.5 h-1.5 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
              <div className="w-1.5 h-1.5 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
              <div className="w-1.5 h-1.5 bg-slate-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
            </div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}

