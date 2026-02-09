/**
 * TierSelector
 *
 * A compact dropdown for selecting which ELAN tiers to use as ground truth
 * in the Segmenter. Shows a checkbox list of available tiers with annotation
 * counts, plus "All" / "None" quick-select buttons.
 *
 * The component renders inline in the toolbar as a button that opens a
 * dropdown panel below it. Uses click-outside and Escape key to close,
 * following the same pattern as VideoSelectorPopover.
 *
 * No Radix popover is needed -- the dropdown is simple enough to handle
 * with a ref + useEffect (consistent with existing patterns in Segmenter).
 */

import { useState, useRef, useEffect, useCallback } from 'react'
import { ChevronDown, Layers } from 'lucide-react'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/Button'

// ============================================================================
// Types
// ============================================================================

export interface TierSelectorProps {
  /** Available tiers with their annotation counts */
  availableTiers: Array<{ name: string; count: number }>
  /** Currently selected tier names */
  selectedTiers: string[]
  /** Callback when selection changes */
  onSelectedTiersChange: (tiers: string[]) => void
  /** Additional CSS class */
  className?: string
}

// ============================================================================
// Component
// ============================================================================

export function TierSelector({
  availableTiers,
  selectedTiers,
  onSelectedTiersChange,
  className,
}: TierSelectorProps) {
  const [isOpen, setIsOpen] = useState(false)
  const containerRef = useRef<HTMLDivElement>(null)

  // Close on click outside
  useEffect(() => {
    if (!isOpen) return

    function handleClickOutside(e: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setIsOpen(false)
      }
    }

    // Delay attaching so the opening click doesn't immediately close
    const timer = setTimeout(() => {
      document.addEventListener('mousedown', handleClickOutside)
    }, 0)

    return () => {
      clearTimeout(timer)
      document.removeEventListener('mousedown', handleClickOutside)
    }
  }, [isOpen])

  // Close on Escape
  useEffect(() => {
    if (!isOpen) return

    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') {
        e.stopPropagation()
        setIsOpen(false)
      }
    }

    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [isOpen])

  // Toggle a single tier
  const toggleTier = useCallback(
    (tierName: string) => {
      if (selectedTiers.includes(tierName)) {
        // Don't allow deselecting all tiers
        if (selectedTiers.length <= 1) return
        onSelectedTiersChange(selectedTiers.filter((t) => t !== tierName))
      } else {
        onSelectedTiersChange([...selectedTiers, tierName])
      }
    },
    [selectedTiers, onSelectedTiersChange]
  )

  // Select all / none
  const selectAll = useCallback(() => {
    onSelectedTiersChange(availableTiers.map((t) => t.name))
  }, [availableTiers, onSelectedTiersChange])

  const selectNone = useCallback(() => {
    // Keep at least one tier selected (the first one)
    if (availableTiers.length > 0) {
      onSelectedTiersChange([availableTiers[0].name])
    }
  }, [availableTiers, onSelectedTiersChange])

  // Summary text for the button
  const allSelected = selectedTiers.length === availableTiers.length
  const noneSelected = selectedTiers.length === 0
  const summaryText = allSelected
    ? `All tiers (${availableTiers.length})`
    : noneSelected
    ? 'No tiers'
    : selectedTiers.length === 1
    ? selectedTiers[0]
    : `${selectedTiers.length} of ${availableTiers.length} tiers`

  // Total segment count for selected tiers
  const selectedCount = availableTiers
    .filter((t) => selectedTiers.includes(t.name))
    .reduce((sum, t) => sum + t.count, 0)

  return (
    <div ref={containerRef} className={cn('relative', className)}>
      {/* Trigger button */}
      <Button
        variant="outline"
        size="sm"
        onClick={() => setIsOpen((prev) => !prev)}
        className={cn(
          'font-mono text-xs gap-1.5',
          isOpen && 'bg-muted'
        )}
        aria-expanded={isOpen}
        aria-haspopup="listbox"
      >
        <Layers className="w-3 h-3" />
        <span className="max-w-[120px] truncate">{summaryText}</span>
        <span className="text-muted-foreground text-[10px]">({selectedCount})</span>
        <ChevronDown
          className={cn(
            'w-3 h-3 text-muted-foreground transition-transform duration-200',
            isOpen && 'rotate-180'
          )}
        />
      </Button>

      {/* Dropdown panel */}
      {isOpen && (
        <div
          className={cn(
            'absolute top-full left-0 mt-1 z-50',
            'min-w-[200px] max-w-[280px]',
            'bg-card border shadow-lg',
            'animate-in fade-in-0 slide-in-from-top-1 duration-150'
          )}
          role="listbox"
          aria-label="Select annotation tiers"
        >
          {/* Quick actions header */}
          <div className="flex items-center justify-between px-3 py-2 border-b bg-muted/30">
            <span className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">
              GT Tiers
            </span>
            <div className="flex items-center gap-1">
              <button
                className="text-[10px] text-primary hover:underline px-1"
                onClick={selectAll}
              >
                All
              </button>
              <span className="text-muted-foreground text-[10px]">/</span>
              <button
                className="text-[10px] text-primary hover:underline px-1"
                onClick={selectNone}
              >
                None
              </button>
            </div>
          </div>

          {/* Tier list */}
          <div className="max-h-48 overflow-auto py-1">
            {availableTiers.map((tier) => {
              const isSelected = selectedTiers.includes(tier.name)

              return (
                <button
                  key={tier.name}
                  className={cn(
                    'w-full flex items-center gap-2 px-3 py-1.5 text-left',
                    'hover:bg-muted/50 transition-colors',
                    'focus-visible:outline-none focus-visible:bg-muted/50'
                  )}
                  onClick={() => toggleTier(tier.name)}
                  role="option"
                  aria-selected={isSelected}
                >
                  {/* Checkbox */}
                  <div
                    className={cn(
                      'w-3.5 h-3.5 rounded-sm border flex items-center justify-center flex-shrink-0 transition-colors',
                      isSelected
                        ? 'bg-primary border-primary'
                        : 'bg-transparent border-muted-foreground/50'
                    )}
                  >
                    {isSelected && (
                      <svg
                        viewBox="0 0 12 12"
                        className="w-2.5 h-2.5 text-primary-foreground"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                      >
                        <path d="M2 6l3 3 5-5" />
                      </svg>
                    )}
                  </div>

                  {/* Tier name */}
                  <span className="text-xs font-mono truncate flex-1">
                    {tier.name}
                  </span>

                  {/* Count badge */}
                  <span className="text-[10px] text-muted-foreground font-mono flex-shrink-0 tabular-nums">
                    {tier.count}
                  </span>
                </button>
              )
            })}
          </div>

          {/* Summary footer */}
          <div className="px-3 py-1.5 border-t text-[10px] text-muted-foreground font-mono">
            {selectedCount} segments from {selectedTiers.length} tier{selectedTiers.length !== 1 ? 's' : ''}
          </div>
        </div>
      )}
    </div>
  )
}

export default TierSelector
