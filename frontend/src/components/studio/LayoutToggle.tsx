/**
 * LayoutToggle - Switch between horizontal and vertical panel layout
 *
 * Persists the user's preference to localStorage.
 * Uses Lucide icons to visually indicate the two layout options.
 */

import { useCallback, useEffect, useState } from 'react'
import { Columns2, Rows2 } from 'lucide-react'
import { Button } from '@/components/ui/Button'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/utils'

export type LayoutDirection = 'horizontal' | 'vertical'

const STORAGE_KEY = 'studio-layout-direction'

function readStoredDirection(): LayoutDirection {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (stored === 'horizontal' || stored === 'vertical') return stored
  } catch {
    // localStorage unavailable
  }
  return 'horizontal'
}

export function useLayoutDirection() {
  const [direction, setDirection] = useState<LayoutDirection>(readStoredDirection)

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, direction)
    } catch {
      // localStorage unavailable
    }
  }, [direction])

  const toggle = useCallback(() => {
    setDirection(prev => (prev === 'horizontal' ? 'vertical' : 'horizontal'))
  }, [])

  return { direction, setDirection, toggle }
}

export interface LayoutToggleProps {
  direction: LayoutDirection
  onToggle: () => void
  className?: string
}

export function LayoutToggle({ direction, onToggle, className }: LayoutToggleProps) {
  const isHorizontal = direction === 'horizontal'
  const label = isHorizontal ? 'Switch to stacked layout' : 'Switch to side-by-side layout'

  return (
    <Tooltip content={label}>
      <Button
        variant="ghost"
        size="icon"
        onClick={onToggle}
        className={cn('h-8 w-8', className)}
        aria-label={label}
      >
        {isHorizontal ? (
          <Columns2 className="h-4 w-4" />
        ) : (
          <Rows2 className="h-4 w-4" />
        )}
      </Button>
    </Tooltip>
  )
}
