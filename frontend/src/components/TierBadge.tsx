import type { ReactNode } from 'react'
import { getTierColors } from '@/lib/tierColors'
import { cn } from '@/lib/utils'

interface TierBadgeProps {
  children: ReactNode
  /** Tier category (e.g., "gloss", "nonmanual", "clause") */
  category?: string
  className?: string
}

/**
 * A small colored badge that wraps content with a soft pastel
 * background/text/border based on the tier category.
 */
export function TierBadge({ children, category, className }: TierBadgeProps) {
  const colors = getTierColors(category)
  return (
    <span
      className={cn(
        'inline-flex items-center px-1.5 py-0.5 rounded-sm border font-mono text-xs',
        colors.bg,
        colors.text,
        colors.border,
        className,
      )}
    >
      {children}
    </span>
  )
}

/**
 * A minimal inline color indicator — just applies text color
 * from the tier category, no background or border.
 */
export function TierText({ children, category, className }: TierBadgeProps) {
  const colors = getTierColors(category)
  return (
    <span className={cn(colors.text, className)}>
      {children}
    </span>
  )
}
