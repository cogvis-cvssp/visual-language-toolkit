import { useState, useRef, useCallback, useEffect, ReactNode } from 'react'
import { cn } from '@/lib/utils'

interface TooltipProps {
  content: ReactNode
  children: ReactNode
  className?: string
  side?: 'top' | 'bottom' | 'left' | 'right'
  disabled?: boolean
  /** Delay in ms before showing tooltip (prevents flicker) */
  showDelay?: number
}

export function Tooltip({
  content,
  children,
  className,
  side = 'top',
  disabled = false,
  showDelay = 150,
}: TooltipProps) {
  const [isVisible, setIsVisible] = useState(false)
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  // Cleanup timeout on unmount to prevent memory leaks
  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current)
      }
    }
  }, [])

  const handleMouseEnter = useCallback(() => {
    // Clear any pending hide timeout
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current)
      timeoutRef.current = null
    }
    // Add delay before showing to prevent flicker
    timeoutRef.current = setTimeout(() => {
      setIsVisible(true)
    }, showDelay)
  }, [showDelay])

  const handleMouseLeave = useCallback(() => {
    // Clear any pending show timeout
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current)
      timeoutRef.current = null
    }
    // Hide immediately
    setIsVisible(false)
  }, [])

  if (disabled) {
    return <>{children}</>
  }

  const positionClasses = {
    top: 'bottom-full left-1/2 -translate-x-1/2 mb-2',
    bottom: 'top-full left-1/2 -translate-x-1/2 mt-2',
    left: 'right-full top-1/2 -translate-y-1/2 mr-2',
    right: 'left-full top-1/2 -translate-y-1/2 ml-2',
  }

  return (
    <div
      className={cn('relative inline-block', className)}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
    >
      {children}
      {isVisible && (
        <div
          className={cn(
            'absolute z-50 px-2 py-1 text-xs text-white bg-gray-900 dark:bg-gray-700 shadow-lg whitespace-nowrap pointer-events-none',
            'animate-fade-in',
            positionClasses[side]
          )}
        >
          {content}
        </div>
      )}
    </div>
  )
}
