import { X, Loader2 } from 'lucide-react'
import { Progress } from '@/components/ui/Progress'
import { cn } from '@/lib/utils'

export interface OperationProgressProps {
  /** The name of the operation being performed */
  operation: string
  /** Current progress count */
  current: number
  /** Total count for 100% progress */
  total: number
  /** Optional stage description (e.g., "Scanning files...") */
  stage?: string
  /** Whether the operation can be cancelled */
  cancellable?: boolean
  /** Callback when cancel is clicked */
  onCancel?: () => void
  /** Additional class names */
  className?: string
}

/**
 * A floating progress indicator for long-running operations.
 *
 * Shows progress bar, current/total counts, and optional stage description.
 * Use for: directory scanning, feature detection, batch operations.
 *
 * @example
 * <OperationProgress
 *   operation="Scanning directory"
 *   current={42}
 *   total={100}
 *   stage="Processing videos..."
 *   cancellable
 *   onCancel={() => setScanning(false)}
 * />
 */
export function OperationProgress({
  operation,
  current,
  total,
  stage,
  cancellable,
  onCancel,
  className,
}: OperationProgressProps) {
  const percent = total > 0 ? Math.round((current / total) * 100) : 0
  const isIndeterminate = total === 0

  return (
    <div
      className={cn(
        'fixed bottom-4 right-4 w-80 bg-card border shadow-lg z-40',
        className
      )}
    >
      <div className="p-4">
        {/* Header */}
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin text-primary" />
            <span className="font-mono text-xs font-medium">{operation}</span>
          </div>

          {cancellable && onCancel && (
            <button
              onClick={onCancel}
              className="p-1 hover:bg-muted transition-colors"
              title="Cancel operation"
            >
              <X className="w-3 h-3" />
            </button>
          )}
        </div>

        {/* Progress bar */}
        <div className="relative">
          {isIndeterminate ? (
            <div className="h-1 bg-muted overflow-hidden">
              <div className="h-full w-1/3 bg-primary animate-pulse" />
            </div>
          ) : (
            <Progress value={percent} className="h-1" />
          )}
        </div>

        {/* Stats */}
        <div className="flex items-center justify-between mt-2">
          {stage && (
            <p className="text-[10px] text-muted-foreground truncate flex-1 mr-2">
              {stage}
            </p>
          )}

          <div className="text-[10px] font-mono text-muted-foreground flex-shrink-0">
            {isIndeterminate ? (
              `${current} processed`
            ) : (
              <>
                {current} / {total}
                <span className="ml-2 text-primary">{percent}%</span>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

/**
 * Multiple progress operations stacked.
 */
export interface MultiProgressProps {
  operations: Array<{
    id: string
    operation: string
    current: number
    total: number
    stage?: string
  }>
  onCancel?: (id: string) => void
}

export function MultiOperationProgress({ operations, onCancel }: MultiProgressProps) {
  if (operations.length === 0) return null

  return (
    <div className="fixed bottom-4 right-4 z-40 flex flex-col gap-2">
      {operations.map((op) => (
        <OperationProgress
          key={op.id}
          operation={op.operation}
          current={op.current}
          total={op.total}
          stage={op.stage}
          cancellable={!!onCancel}
          onCancel={onCancel ? () => onCancel(op.id) : undefined}
        />
      ))}
    </div>
  )
}
