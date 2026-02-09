import { useEffect } from 'react'
import { Check, Loader2, AlertCircle, X } from 'lucide-react'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/Button'
import type { AutoSegmentStatus, AutoSegmentProgress } from '@/hooks/useAutoSegment'

// ============================================================================
// Types
// ============================================================================

export interface AutoSegmentDialogProps {
  open: boolean
  onClose: () => void
  status: AutoSegmentStatus
  progress: AutoSegmentProgress
  error: string | null
  onCancel: () => void
}

// ============================================================================
// Step data
// ============================================================================

const STEPS = [
  { step: 1, label: 'Check Features', activeLabel: 'Checking features...' },
  { step: 2, label: 'Extract Poses', activeLabel: 'Extracting poses...' },
  { step: 3, label: 'AI Segment', activeLabel: 'Running segmentation...' },
]

// ============================================================================
// Component
// ============================================================================

export function AutoSegmentDialog({
  open,
  onClose,
  status,
  progress,
  error,
  onCancel,
}: AutoSegmentDialogProps) {
  // Auto-close on completion after a delay
  useEffect(() => {
    if (status === 'done') {
      const timer = setTimeout(onClose, 1500)
      return () => clearTimeout(timer)
    }
  }, [status, onClose])

  if (!open) return null

  const isActive = status !== 'idle' && status !== 'done' && status !== 'error'

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm">
      <div className="bg-card border border-border shadow-xl w-full max-w-md mx-4">
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-border">
          <h3 className="text-sm font-semibold">Auto-Segment Pipeline</h3>
          <button
            onClick={onClose}
            className="p-1 text-muted-foreground hover:text-foreground transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Steps */}
        <div className="px-4 py-4 space-y-3">
          {STEPS.map(({ step, label, activeLabel }) => {
            const isCompleted = progress.step > step || status === 'done'
            const isCurrent = progress.step === step
            const isStepActive = isCurrent && isActive
            const isFailed = isCurrent && status === 'error'

            return (
              <div key={step} className="flex items-center gap-3">
                {/* Step indicator */}
                <div
                  className={cn(
                    'flex items-center justify-center w-7 h-7 rounded-full border-2 text-xs font-medium flex-shrink-0 transition-colors',
                    isCompleted
                      ? 'border-green-500 bg-green-500/20 text-green-500'
                      : isCurrent
                        ? isFailed
                          ? 'border-red-500 bg-red-500/20 text-red-500'
                          : 'border-primary bg-primary/20 text-primary'
                        : 'border-muted-foreground/30 text-muted-foreground/50'
                  )}
                >
                  {isCompleted ? (
                    <Check className="w-3.5 h-3.5" />
                  ) : isStepActive ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : isFailed ? (
                    <AlertCircle className="w-3.5 h-3.5" />
                  ) : (
                    step
                  )}
                </div>

                {/* Label */}
                <div className="flex-1 min-w-0">
                  <p
                    className={cn(
                      'text-sm',
                      isCompleted
                        ? 'text-green-500'
                        : isFailed
                          ? 'text-red-400'
                          : isStepActive
                            ? 'text-foreground'
                            : 'text-muted-foreground/50'
                    )}
                  >
                    {isStepActive || isFailed ? activeLabel : label}
                  </p>
                </div>
              </div>
            )
          })}
        </div>

        {/* Progress message */}
        {progress.message && (
          <div className="px-4 pb-2">
            <p className="text-xs text-muted-foreground truncate">{progress.message}</p>
          </div>
        )}

        {/* Error message */}
        {error && (
          <div className="px-4 pb-3">
            <div className="flex items-start gap-2 p-2 bg-red-500/10 border border-red-500/30 text-xs text-red-400">
              <AlertCircle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
              <p>{error}</p>
            </div>
          </div>
        )}

        {/* Done message */}
        {status === 'done' && (
          <div className="px-4 pb-3">
            <div className="flex items-center gap-2 p-2 bg-green-500/10 border border-green-500/30 text-xs text-green-400">
              <Check className="w-3.5 h-3.5 flex-shrink-0" />
              <p>Segments added to AI-Segments tier</p>
            </div>
          </div>
        )}

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 px-4 py-3 border-t border-border">
          {isActive && (
            <Button variant="ghost" size="sm" className="h-7 text-xs" onClick={onCancel}>
              Cancel
            </Button>
          )}
          <Button
            variant={status === 'done' ? 'default' : 'ghost'}
            size="sm"
            className="h-7 text-xs"
            onClick={onClose}
          >
            {status === 'done' ? 'Done' : 'Close'}
          </Button>
        </div>
      </div>
    </div>
  )
}
