/**
 * Keyboard shortcuts hook for the Segmentation Tool
 *
 * Provides comprehensive keyboard handling for segment editing operations
 * with proper text field detection to avoid interfering with typing.
 */

import { useEffect, useCallback, useRef } from 'react'
import { DEFAULT_SHORTCUTS, type ShortcutConfig } from '../types'

/**
 * Check if the event target is an input element where we should NOT handle shortcuts
 */
function isInputElement(target: EventTarget | null): boolean {
  if (!target || !(target instanceof HTMLElement)) return false
  const tagName = target.tagName.toUpperCase()
  return (
    tagName === 'INPUT' ||
    tagName === 'TEXTAREA' ||
    tagName === 'SELECT' ||
    target.isContentEditable ||
    target.getAttribute('role') === 'textbox'
  )
}

/**
 * Check if a modifier key combination matches
 */
function matchesModifiers(
  event: KeyboardEvent,
  options: { ctrl?: boolean; shift?: boolean; alt?: boolean; meta?: boolean }
): boolean {
  const { ctrl = false, shift = false, alt = false, meta = false } = options

  // Support both Ctrl and Meta (Cmd on Mac) for common shortcuts
  const ctrlOrMeta = event.ctrlKey || event.metaKey

  if (ctrl && !ctrlOrMeta) return false
  if (shift && !event.shiftKey) return false
  if (alt && !event.altKey) return false
  if (meta && !event.metaKey) return false

  // If no modifiers required, make sure none are pressed (except for modifier-only keys)
  if (!ctrl && !shift && !alt && !meta) {
    if (ctrlOrMeta || event.altKey) return false
    // Allow shift for capital letters in key matching
  }

  return true
}

/**
 * Keyboard shortcut actions for segment editing
 */
export interface SegmentShortcutActions {
  /** Delete selected segments */
  onDelete?: () => void
  /** Merge selected segments */
  onMerge?: () => void
  /** Split segment at playhead */
  onSplit?: () => void
  /** Select all segments */
  onSelectAll?: () => void
  /** Undo last action */
  onUndo?: () => void
  /** Redo last undone action */
  onRedo?: () => void
  /** Play/pause media */
  onPlayPause?: () => void
  /** Seek backward (small step) */
  onSeekBackward?: () => void
  /** Seek forward (small step) */
  onSeekForward?: () => void
  /** Seek backward (large step) */
  onSeekBackwardLarge?: () => void
  /** Seek forward (large step) */
  onSeekForwardLarge?: () => void
  /** Go to start */
  onGoToStart?: () => void
  /** Go to end */
  onGoToEnd?: () => void
  /** Deselect all */
  onDeselect?: () => void
  /** Navigate to previous segment */
  onPrevSegment?: () => void
  /** Navigate to next segment */
  onNextSegment?: () => void
}

/**
 * Options for useKeyboardShortcuts hook
 */
export interface UseKeyboardShortcutsOptions {
  /** Whether shortcuts are enabled (e.g., disabled in read-only mode) */
  enabled?: boolean
  /** Custom shortcut configuration (defaults to DEFAULT_SHORTCUTS) */
  shortcuts?: Partial<ShortcutConfig>
  /** Actions to perform when shortcuts are triggered */
  actions: SegmentShortcutActions
  /** Whether to prevent default behavior for all handled keys */
  preventDefault?: boolean
}

/**
 * Hook for handling keyboard shortcuts in segment editing
 *
 * Features:
 * - Automatically skips shortcuts when typing in input fields
 * - Supports modifier keys (Ctrl/Cmd, Shift, Alt)
 * - Configurable shortcuts via ShortcutConfig
 * - Prevents default browser behavior for handled shortcuts
 *
 * @example
 * ```tsx
 * function SegmentEditor() {
 *   const { deleteSelected, mergeSelected, splitAt, undo, redo } = useSegmentEditor()
 *
 *   useKeyboardShortcuts({
 *     enabled: !readOnly,
 *     actions: {
 *       onDelete: deleteSelected,
 *       onMerge: mergeSelected,
 *       onSplit: () => splitAt(selectedId, currentTime),
 *       onUndo: undo,
 *       onRedo: redo,
 *       onPlayPause: () => setIsPlaying(!isPlaying),
 *       onSeekBackward: () => seek(-0.1),
 *       onSeekForward: () => seek(0.1),
 *     }
 *   })
 * }
 * ```
 */
export function useKeyboardShortcuts(options: UseKeyboardShortcutsOptions): void {
  const {
    enabled = true,
    shortcuts = DEFAULT_SHORTCUTS,
    actions,
    preventDefault = true,
  } = options

  // Use refs to avoid stale closures
  const actionsRef = useRef(actions)
  const shortcutsRef = useRef(shortcuts)
  const enabledRef = useRef(enabled)

  // Update refs when props change
  useEffect(() => {
    actionsRef.current = actions
    shortcutsRef.current = shortcuts
    enabledRef.current = enabled
  }, [actions, shortcuts, enabled])

  const handleKeyDown = useCallback((event: KeyboardEvent) => {
    // Skip if disabled
    if (!enabledRef.current) return

    // Skip if user is typing in an input field
    if (isInputElement(event.target)) return

    const key = event.key
    const shortcuts = shortcutsRef.current
    const actions = actionsRef.current

    let handled = false

    // Delete: Delete/Backspace (no modifiers)
    if (
      actions.onDelete &&
      shortcuts.delete?.some((k) => k.toLowerCase() === key.toLowerCase()) &&
      matchesModifiers(event, {})
    ) {
      actions.onDelete()
      handled = true
    }

    // Merge: M (no modifiers)
    if (
      actions.onMerge &&
      shortcuts.merge?.some((k) => k.toLowerCase() === key.toLowerCase()) &&
      matchesModifiers(event, {})
    ) {
      actions.onMerge()
      handled = true
    }

    // Split: S (no modifiers)
    if (
      actions.onSplit &&
      shortcuts.split?.some((k) => k.toLowerCase() === key.toLowerCase()) &&
      matchesModifiers(event, {})
    ) {
      actions.onSplit()
      handled = true
    }

    // Select All: Ctrl/Cmd + A
    if (
      actions.onSelectAll &&
      shortcuts.selectAll?.some((k) => k.toLowerCase() === key.toLowerCase()) &&
      matchesModifiers(event, { ctrl: true })
    ) {
      actions.onSelectAll()
      handled = true
    }

    // Undo: Ctrl/Cmd + Z (without Shift)
    if (
      actions.onUndo &&
      shortcuts.undo?.some((k) => k.toLowerCase() === key.toLowerCase()) &&
      matchesModifiers(event, { ctrl: true }) &&
      !event.shiftKey
    ) {
      actions.onUndo()
      handled = true
    }

    // Redo: Ctrl/Cmd + Y OR Ctrl/Cmd + Shift + Z
    if (actions.onRedo) {
      const isCtrlY =
        shortcuts.redo?.some((k) => k.toLowerCase() === 'y') &&
        key.toLowerCase() === 'y' &&
        matchesModifiers(event, { ctrl: true }) &&
        !event.shiftKey

      const isCtrlShiftZ =
        shortcuts.redo?.some((k) => k.toLowerCase() === 'z') &&
        key.toLowerCase() === 'z' &&
        matchesModifiers(event, { ctrl: true, shift: true })

      if (isCtrlY || isCtrlShiftZ) {
        actions.onRedo()
        handled = true
      }
    }

    // Play/Pause: Space (no modifiers)
    if (actions.onPlayPause && key === ' ' && matchesModifiers(event, {})) {
      actions.onPlayPause()
      handled = true
    }

    // Arrow keys for seeking (no modifiers)
    if (actions.onSeekBackward && key === 'ArrowLeft' && matchesModifiers(event, {})) {
      actions.onSeekBackward()
      handled = true
    }

    if (actions.onSeekForward && key === 'ArrowRight' && matchesModifiers(event, {})) {
      actions.onSeekForward()
      handled = true
    }

    // Arrow keys with Shift for larger seek
    if (actions.onSeekBackwardLarge && key === 'ArrowLeft' && event.shiftKey && !event.ctrlKey && !event.altKey) {
      actions.onSeekBackwardLarge()
      handled = true
    }

    if (actions.onSeekForwardLarge && key === 'ArrowRight' && event.shiftKey && !event.ctrlKey && !event.altKey) {
      actions.onSeekForwardLarge()
      handled = true
    }

    // Up/Down for segment navigation (no modifiers)
    if (actions.onPrevSegment && key === 'ArrowUp' && matchesModifiers(event, {})) {
      actions.onPrevSegment()
      handled = true
    }

    if (actions.onNextSegment && key === 'ArrowDown' && matchesModifiers(event, {})) {
      actions.onNextSegment()
      handled = true
    }

    // Home/End for go to start/end
    if (actions.onGoToStart && key === 'Home' && matchesModifiers(event, {})) {
      actions.onGoToStart()
      handled = true
    }

    if (actions.onGoToEnd && key === 'End' && matchesModifiers(event, {})) {
      actions.onGoToEnd()
      handled = true
    }

    // Escape for deselect
    if (actions.onDeselect && key === 'Escape') {
      actions.onDeselect()
      handled = true
    }

    // Prevent default if we handled the key
    if (handled && preventDefault) {
      event.preventDefault()
      event.stopPropagation()
    }
  }, [preventDefault])

  // Attach event listener
  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown, true) // Use capture phase
    return () => {
      window.removeEventListener('keydown', handleKeyDown, true)
    }
  }, [handleKeyDown])
}

/**
 * Extended shortcut configuration including media controls
 */
export interface ExtendedShortcutConfig extends ShortcutConfig {
  playPause: string[]
  seekBackward: string[]
  seekForward: string[]
  goToStart: string[]
  goToEnd: string[]
  prevSegment: string[]
  nextSegment: string[]
  deselect: string[]
}

/**
 * Default extended shortcuts including media controls
 */
export const EXTENDED_SHORTCUTS: ExtendedShortcutConfig = {
  ...DEFAULT_SHORTCUTS,
  playPause: [' '],
  seekBackward: ['ArrowLeft'],
  seekForward: ['ArrowRight'],
  goToStart: ['Home'],
  goToEnd: ['End'],
  prevSegment: ['ArrowUp'],
  nextSegment: ['ArrowDown'],
  deselect: ['Escape'],
}

/**
 * Get a human-readable description of a shortcut
 */
export function getShortcutDescription(shortcut: string[]): string {
  if (shortcut.length === 0) return ''
  const key = shortcut[0]
  switch (key) {
    case ' ':
      return 'Space'
    case 'Delete':
    case 'Backspace':
      return 'Del'
    case 'ArrowLeft':
      return '\u2190'
    case 'ArrowRight':
      return '\u2192'
    case 'ArrowUp':
      return '\u2191'
    case 'ArrowDown':
      return '\u2193'
    default:
      return key.toUpperCase()
  }
}

/**
 * All available shortcuts for documentation/help display
 */
export const SHORTCUT_HELP = [
  { action: 'Delete selected', keys: 'Del / Backspace' },
  { action: 'Merge selected', keys: 'M' },
  { action: 'Split at playhead', keys: 'S' },
  { action: 'Select all', keys: 'Ctrl+A' },
  { action: 'Undo', keys: 'Ctrl+Z' },
  { action: 'Redo', keys: 'Ctrl+Y / Ctrl+Shift+Z' },
  { action: 'Play/Pause', keys: 'Space' },
  { action: 'Seek backward', keys: '\u2190' },
  { action: 'Seek forward', keys: '\u2192' },
  { action: 'Seek backward (5s)', keys: 'Shift+\u2190' },
  { action: 'Seek forward (5s)', keys: 'Shift+\u2192' },
  { action: 'Previous segment', keys: '\u2191' },
  { action: 'Next segment', keys: '\u2193' },
  { action: 'Go to start', keys: 'Home' },
  { action: 'Go to end', keys: 'End' },
  { action: 'Deselect', keys: 'Esc' },
]
