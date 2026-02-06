/**
 * Segmenter constants
 *
 * This file defines all magic numbers and configuration constants used
 * throughout the segmenter components. Having them centralized makes
 * the codebase more maintainable and self-documenting.
 */

// ============================================================================
// Segment Operations Constants
// ============================================================================

/**
 * Adjacency tolerance in seconds.
 * Two segments are considered adjacent if their gap is within this tolerance.
 * Used for merge operations to allow segments that are very close together
 * (e.g., due to minor annotation inconsistencies) to be merged.
 * @example segments 0-1.0s and 1.02s-2.0s are considered adjacent (gap = 0.02s < 0.05s)
 */
export const ADJACENCY_TOLERANCE_SEC = 0.05

/**
 * Minimum segment duration in seconds.
 * Prevents creation of segments that are too short to be meaningful.
 * Also used as a constraint when resizing segment boundaries.
 * @example A segment cannot be resized to be shorter than 10ms
 */
export const MIN_SEGMENT_DURATION_SEC = 0.01

/**
 * Default duration for new segments in seconds.
 * When adding a new segment at the playhead, this defines the initial duration.
 */
export const DEFAULT_NEW_SEGMENT_DURATION_SEC = 0.5

// ============================================================================
// History and Undo/Redo Constants
// ============================================================================

/**
 * Maximum number of history entries to keep for undo/redo operations.
 * Limits memory usage while providing sufficient undo depth.
 */
export const MAX_HISTORY_SIZE = 50

// ============================================================================
// Visual Constants
// ============================================================================

/**
 * Minimum width in pixels for a segment to display its label.
 * Prevents text overflow and unreadable labels in narrow segments.
 */
export const MIN_SEGMENT_LABEL_WIDTH_PX = 40

/**
 * Minimum width percentage for a segment on the timeline.
 * Ensures segments are always visible even if very short.
 */
export const MIN_SEGMENT_WIDTH_PERCENT = 0.3

// ============================================================================
// Tier Color Configuration
// ============================================================================

/**
 * Standard tier color definitions matching backend tier names.
 * Each tier has background and text colors, plus a human-readable label.
 * These colors can be overridden via props in components that support
 * tier color customization.
 */
export const DEFAULT_TIER_COLORS: Record<string, { bg: string; text: string; label: string }> = {
  'gloss': { bg: 'bg-blue-500', text: 'text-blue-500', label: 'Gloss' },
  'gloss-rh': { bg: 'bg-blue-400', text: 'text-blue-400', label: 'Right Hand' },
  'gloss-lh': { bg: 'bg-cyan-400', text: 'text-cyan-400', label: 'Left Hand' },
  'mouthing': { bg: 'bg-purple-500', text: 'text-purple-500', label: 'Mouthing' },
  'subtitle': { bg: 'bg-green-500', text: 'text-green-500', label: 'Subtitle' },
  'translation': { bg: 'bg-emerald-500', text: 'text-emerald-500', label: 'Translation' },
  'sign-boundary': { bg: 'bg-orange-500', text: 'text-orange-500', label: 'Boundaries' },
  'caption': { bg: 'bg-yellow-500', text: 'text-yellow-500', label: 'Caption' },
  'default': { bg: 'bg-muted-foreground', text: 'text-muted-foreground', label: 'Other' },
}

/**
 * Get tier styling (colors and label) for a given tier name.
 * Falls back to 'default' if the tier is not recognized.
 */
export function getTierStyle(tier: string, customColors?: Record<string, { bg: string; text: string; label: string }>) {
  const colors = customColors ?? DEFAULT_TIER_COLORS
  return colors[tier] || colors['default'] || DEFAULT_TIER_COLORS['default']
}

// ============================================================================
// Keyboard Shortcut Defaults
// ============================================================================

/**
 * Default keyboard shortcuts for segment editing operations.
 * These can be customized via the ShortcutConfig type in types.ts.
 */
export const DEFAULT_KEYBOARD_SHORTCUTS = {
  delete: ['Delete', 'Backspace'],
  merge: ['m', 'M'],
  split: ['s', 'S'],
  selectAll: ['a', 'A'], // with Ctrl/Cmd
  undo: ['z', 'Z'], // with Ctrl/Cmd
  redo: ['y', 'Y', 'Z'], // Y or Shift+Ctrl+Z
  escape: ['Escape'],
} as const
