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
        'rounded-sm border bg-card shadow-sm overflow-hidden',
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
          <div className="h-9 w-24 bg-muted animate-pulse rounded-sm" />
          <div className="h-9 w-24 bg-muted animate-pulse rounded-sm" />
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
            'flex items-center gap-3 p-3 rounded-sm bg-muted/50',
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

// Skeleton for stat card grids (dashboard, vocabulary stats)
interface SkeletonStatGridProps {
  cards?: number
  columns?: string
  className?: string
}

export function SkeletonStatGrid({
  cards = 5,
  columns = 'grid-cols-2 md:grid-cols-3 lg:grid-cols-5',
  className,
}: SkeletonStatGridProps) {
  return (
    <div className={cn(`grid gap-3 ${columns}`, className)}>
      {Array.from({ length: cards }).map((_, i) => (
        <div
          key={i}
          className="border bg-card p-4 flex items-start gap-3"
        >
          <div
            className="w-8 h-8 bg-muted animate-pulse rounded"
            style={{ animationDelay: `${i * 80}ms` }}
          />
          <div className="flex-1 space-y-2">
            <div
              className="h-6 w-16 bg-muted animate-pulse rounded"
              style={{ animationDelay: `${i * 80 + 40}ms` }}
            />
            <div
              className="h-3 w-20 bg-muted animate-pulse rounded"
              style={{ animationDelay: `${i * 80 + 80}ms` }}
            />
          </div>
        </div>
      ))}
    </div>
  )
}

// Skeleton for chart areas
interface SkeletonChartProps {
  height?: string
  className?: string
  title?: string
}

export function SkeletonChart({
  height = 'h-[300px]',
  className,
  title,
}: SkeletonChartProps) {
  return (
    <div className={cn('border bg-card', className)}>
      {title && (
        <div className="px-4 py-3 border-b">
          <div className="h-4 w-48 bg-muted animate-pulse rounded" />
          <div className="h-3 w-32 bg-muted animate-pulse rounded mt-2" style={{ animationDelay: '100ms' }} />
        </div>
      )}
      <div className={cn('p-4', height)}>
        <div className="w-full h-full bg-muted/30 animate-pulse rounded flex items-end justify-center gap-1 p-4">
          {Array.from({ length: 12 }).map((_, i) => (
            <div
              key={i}
              className="flex-1 bg-muted animate-pulse rounded-t"
              style={{
                height: `${20 + Math.sin(i * 0.7) * 30 + 30}%`,
                animationDelay: `${i * 60}ms`,
              }}
            />
          ))}
        </div>
      </div>
    </div>
  )
}

// Skeleton for data tables
interface SkeletonTableProps {
  rows?: number
  columns?: number
  className?: string
}

export function SkeletonTable({
  rows = 8,
  columns = 4,
  className,
}: SkeletonTableProps) {
  return (
    <div className={cn('border bg-card overflow-hidden', className)}>
      {/* Header */}
      <div className="flex gap-4 px-4 py-3 bg-muted/30 border-b">
        {Array.from({ length: columns }).map((_, i) => (
          <div
            key={i}
            className={cn(
              'h-3 bg-muted animate-pulse rounded',
              i === 0 ? 'w-24' : 'flex-1'
            )}
            style={{ animationDelay: `${i * 50}ms` }}
          />
        ))}
      </div>
      {/* Rows */}
      {Array.from({ length: rows }).map((_, ri) => (
        <div
          key={ri}
          className="flex gap-4 px-4 py-3 border-b border-border/50"
        >
          {Array.from({ length: columns }).map((_, ci) => (
            <div
              key={ci}
              className={cn(
                'h-3 bg-muted animate-pulse rounded',
                ci === 0 ? 'w-24' : 'flex-1',
                ci === columns - 1 ? 'w-16' : ''
              )}
              style={{ animationDelay: `${(ri * columns + ci) * 30}ms` }}
            />
          ))}
        </div>
      ))}
    </div>
  )
}

// Page-level loading with message
interface PageLoadingProps {
  message?: string
  className?: string
}

export function PageLoading({ message = 'Loading...', className }: PageLoadingProps) {
  return (
    <div className={cn('flex flex-col items-center justify-center py-16', className)}>
      <Spinner size="lg" />
      <p className="mt-4 text-sm text-muted-foreground">{message}</p>
    </div>
  )
}
