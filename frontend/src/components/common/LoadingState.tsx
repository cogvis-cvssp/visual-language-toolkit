import { cn } from '@/lib/utils'

interface SpinnerProps {
  size?: 'sm' | 'md' | 'lg'
  className?: string
}

export function Spinner({ size = 'md', className }: SpinnerProps) {
  const sizeClasses = {
    sm: 'w-4 h-4 border-2',
    md: 'w-8 h-8 border-2',
    lg: 'w-12 h-12 border-3',
  }

  return (
    <div
      className={cn(
        'rounded-full border-primary border-t-transparent animate-spin',
        sizeClasses[size],
        className
      )}
      role="status"
      aria-label="Loading"
    >
      <span className="sr-only">Loading...</span>
    </div>
  )
}

interface SkeletonCardProps {
  className?: string
  showHeader?: boolean
  showFooter?: boolean
  lines?: number
}

export function SkeletonCard({
  className,
  showHeader = true,
  showFooter = false,
  lines = 3,
}: SkeletonCardProps) {
  return (
    <div
      className={cn(
        'rounded-lg border bg-card shadow-sm overflow-hidden',
        className
      )}
    >
      {showHeader && (
        <div className="p-6 space-y-2">
          <div className="h-6 w-1/3 bg-muted animate-pulse rounded" />
          <div className="h-4 w-2/3 bg-muted animate-pulse rounded" />
        </div>
      )}

      <div className="p-6 pt-0 space-y-3">
        {Array.from({ length: lines }).map((_, i) => (
          <div
            key={i}
            className={cn(
              'h-4 bg-muted animate-pulse rounded',
              i === lines - 1 ? 'w-4/5' : 'w-full'
            )}
            style={{ animationDelay: `${i * 100}ms` }}
          />
        ))}
      </div>

      {showFooter && (
        <div className="p-6 pt-0 flex gap-2">
          <div className="h-9 w-24 bg-muted animate-pulse rounded-md" />
          <div className="h-9 w-24 bg-muted animate-pulse rounded-md" />
        </div>
      )}
    </div>
  )
}

interface SkeletonListProps {
  items?: number
  className?: string
  itemHeight?: 'sm' | 'md' | 'lg'
}

export function SkeletonList({
  items = 5,
  className,
  itemHeight = 'md',
}: SkeletonListProps) {
  const heightClasses = {
    sm: 'h-10',
    md: 'h-14',
    lg: 'h-20',
  }

  return (
    <div className={cn('space-y-2', className)}>
      {Array.from({ length: items }).map((_, i) => (
        <div
          key={i}
          className={cn(
            'flex items-center gap-3 p-3 rounded-md bg-muted/50',
            heightClasses[itemHeight]
          )}
        >
          <div className="w-10 h-10 rounded-full bg-muted animate-pulse flex-shrink-0" />
          <div className="flex-1 space-y-2">
            <div
              className="h-4 bg-muted animate-pulse rounded w-3/4"
              style={{ animationDelay: `${i * 50}ms` }}
            />
            <div
              className="h-3 bg-muted animate-pulse rounded w-1/2"
              style={{ animationDelay: `${i * 50 + 50}ms` }}
            />
          </div>
        </div>
      ))}
    </div>
  )
}

interface LoadingOverlayProps {
  message?: string
  className?: string
}

export function LoadingOverlay({
  message = 'Loading...',
  className,
}: LoadingOverlayProps) {
  return (
    <div
      className={cn(
        'fixed inset-0 z-50 flex flex-col items-center justify-center bg-background/80 backdrop-blur-sm',
        className
      )}
    >
      <Spinner size="lg" />
      <p className="mt-4 text-lg font-medium text-foreground">{message}</p>
    </div>
  )
}

// Inline loading state for buttons or small areas
interface InlineLoadingProps {
  text?: string
  className?: string
}

export function InlineLoading({ text = 'Loading...', className }: InlineLoadingProps) {
  return (
    <div className={cn('flex items-center gap-2', className)}>
      <Spinner size="sm" />
      <span className="text-sm text-muted-foreground">{text}</span>
    </div>
  )
}

export default {
  Spinner,
  SkeletonCard,
  SkeletonList,
  LoadingOverlay,
  InlineLoading,
}
