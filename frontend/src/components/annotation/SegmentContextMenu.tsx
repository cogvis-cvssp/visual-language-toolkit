/**
 * SegmentContextMenu - Right-click context menu for SegmentBlock
 *
 * Shows on right-click over a segment. Provides:
 * - Find All Occurrences (fills search bar)
 * - Analyze Duration (inline mini sparkline)
 * - Copy Label
 * - Split at Playhead
 * - Delete
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Search, BarChart3, Copy, Scissors, Trash2,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useAnnotationStore, type AnnotationSegment } from '@/stores/useAnnotationStore'

// ============================================================================
// Types
// ============================================================================

export interface SegmentContextMenuState {
  segment: AnnotationSegment
  x: number
  y: number
}

export interface SegmentContextMenuProps {
  state: SegmentContextMenuState | null
  onClose: () => void
  /** Called to fill search bar with the segment label */
  onFindAllOccurrences?: (label: string) => void
  /** Called to show duration analysis for a label */
  onAnalyzeDuration?: (label: string) => void
}

// ============================================================================
// Component
// ============================================================================

export function SegmentContextMenu({
  state,
  onClose,
  onFindAllOccurrences,
  onAnalyzeDuration,
}: SegmentContextMenuProps) {
  const menuRef = useRef<HTMLDivElement>(null)
  const [copied, setCopied] = useState(false)

  // Close on outside click or Escape
  useEffect(() => {
    if (!state) return

    const handleClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        onClose()
      }
    }
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }

    window.addEventListener('mousedown', handleClick)
    window.addEventListener('keydown', handleKey)
    return () => {
      window.removeEventListener('mousedown', handleClick)
      window.removeEventListener('keydown', handleKey)
    }
  }, [state, onClose])

  // Adjust position so menu stays in viewport
  useEffect(() => {
    if (!state || !menuRef.current) return
    const rect = menuRef.current.getBoundingClientRect()
    const el = menuRef.current

    if (rect.right > window.innerWidth) {
      el.style.left = `${state.x - rect.width}px`
    }
    if (rect.bottom > window.innerHeight) {
      el.style.top = `${state.y - rect.height}px`
    }
  }, [state])

  const handleFindAll = useCallback(() => {
    if (state) {
      onFindAllOccurrences?.(state.segment.label)
    }
    onClose()
  }, [state, onFindAllOccurrences, onClose])

  const handleAnalyzeDuration = useCallback(() => {
    if (state) {
      onAnalyzeDuration?.(state.segment.label)
    }
    onClose()
  }, [state, onAnalyzeDuration, onClose])

  const handleCopyLabel = useCallback(() => {
    if (state) {
      navigator.clipboard.writeText(state.segment.label)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }
    onClose()
  }, [state, onClose])

  const handleSplit = useCallback(() => {
    if (!state) return
    const playheadTime = useAnnotationStore.getState().playheadTime
    useAnnotationStore.getState().splitSegment(state.segment.id, playheadTime)
    onClose()
  }, [state, onClose])

  const handleDelete = useCallback(() => {
    if (!state) return
    useAnnotationStore.getState().deleteSegment(state.segment.id)
    onClose()
  }, [state, onClose])

  if (!state) return null

  const playheadTime = useAnnotationStore.getState().playheadTime
  const canSplit = playheadTime > state.segment.start && playheadTime < state.segment.end

  return (
    <div
      ref={menuRef}
      className="fixed z-50 min-w-[180px] py-1 bg-zinc-800 border border-zinc-700 rounded-md shadow-xl"
      style={{ left: state.x, top: state.y }}
    >
      {/* Label header */}
      <div className="px-3 py-1.5 text-[10px] text-zinc-500 border-b border-zinc-700 truncate">
        {state.segment.label || '(no label)'}
      </div>

      <MenuItem
        icon={Search}
        label="Find All Occurrences"
        onClick={handleFindAll}
        disabled={!state.segment.label}
      />
      <MenuItem
        icon={BarChart3}
        label="Analyze Duration"
        onClick={handleAnalyzeDuration}
        disabled={!state.segment.label}
      />
      <div className="my-1 border-t border-zinc-700" />
      <MenuItem
        icon={Copy}
        label={copied ? 'Copied!' : 'Copy Label'}
        onClick={handleCopyLabel}
        disabled={!state.segment.label}
      />
      <MenuItem
        icon={Scissors}
        label="Split at Playhead"
        onClick={handleSplit}
        disabled={!canSplit}
      />
      <MenuItem
        icon={Trash2}
        label="Delete"
        onClick={handleDelete}
        className="text-red-400 hover:text-red-300"
      />
    </div>
  )
}

// ============================================================================
// MenuItem
// ============================================================================

function MenuItem({
  icon: Icon,
  label,
  onClick,
  disabled,
  className,
}: {
  icon: typeof Search
  label: string
  onClick: () => void
  disabled?: boolean
  className?: string
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={cn(
        'flex items-center gap-2 w-full px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-700 transition-colors text-left',
        disabled && 'opacity-40 pointer-events-none',
        className,
      )}
    >
      <Icon className="w-3.5 h-3.5 flex-shrink-0" />
      {label}
    </button>
  )
}

export default SegmentContextMenu
