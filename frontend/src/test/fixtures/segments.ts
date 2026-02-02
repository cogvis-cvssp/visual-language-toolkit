/**
 * Test Fixtures for Segment Data
 *
 * Provides consistent test data for segment-related tests.
 */

import type { Segment } from '@/types'
import type { EditableSegmentData, HistoryEntry, SegmentEditAction } from '@/components/segmenter/types'

// ============================================================================
// Base Segment Types (from API)
// ============================================================================

export const basicSegments: Segment[] = [
  { start: 0.0, end: 1.5, label: 'HELLO', tier: 'Gloss', confidence: 0.95 },
  { start: 1.5, end: 3.0, label: 'WORLD', tier: 'Gloss', confidence: 0.88 },
  { start: 3.0, end: 4.5, label: 'HOW', tier: 'Gloss', confidence: 0.92 },
  { start: 4.5, end: 6.0, label: 'ARE', tier: 'Gloss', confidence: 0.90 },
  { start: 6.0, end: 7.5, label: 'YOU', tier: 'Gloss', confidence: 0.87 },
]

export const multiTierSegments: Segment[] = [
  // Gloss tier
  { start: 0.0, end: 1.5, label: 'HELLO', tier: 'Gloss', confidence: 0.95 },
  { start: 1.5, end: 3.0, label: 'WORLD', tier: 'Gloss', confidence: 0.88 },
  // Translation tier
  { start: 0.0, end: 3.0, label: 'Hello World', tier: 'Translation', confidence: 1.0 },
  // Non-manual tier
  { start: 0.5, end: 2.5, label: 'eyebrow-raise', tier: 'NonManual', confidence: 0.75 },
]

export const overlappingSegments: Segment[] = [
  { start: 0.0, end: 2.0, label: 'A', tier: 'Gloss' },
  { start: 1.5, end: 3.0, label: 'B', tier: 'Gloss' }, // Overlaps with A
]

export const gapSegments: Segment[] = [
  { start: 0.0, end: 1.0, label: 'A', tier: 'Gloss' },
  { start: 2.0, end: 3.0, label: 'B', tier: 'Gloss' }, // Gap between A and B
]

export const emptySegments: Segment[] = []

export const singleSegment: Segment[] = [
  { start: 0.5, end: 2.5, label: 'ONLY', tier: 'Gloss', confidence: 0.85 },
]

// ============================================================================
// Editable Segment Types (for UI components)
// ============================================================================

export const editableSegments: EditableSegmentData[] = basicSegments.map((seg, idx) => ({
  ...seg,
  id: `seg-${idx + 1}`,
  isDirty: false,
}))

export const editableMultiTier: EditableSegmentData[] = multiTierSegments.map((seg, idx) => ({
  ...seg,
  id: `mt-seg-${idx + 1}`,
  isDirty: false,
}))

export const adjacentPairSegments: EditableSegmentData[] = [
  { id: 'adj-1', start: 0.0, end: 1.0, label: 'FIRST', tier: 'Gloss', isDirty: false },
  { id: 'adj-2', start: 1.0, end: 2.0, label: 'SECOND', tier: 'Gloss', isDirty: false },
]

export const nonAdjacentPairSegments: EditableSegmentData[] = [
  { id: 'nonadj-1', start: 0.0, end: 1.0, label: 'FIRST', tier: 'Gloss', isDirty: false },
  { id: 'nonadj-2', start: 2.0, end: 3.0, label: 'SECOND', tier: 'Gloss', isDirty: false },
]

export const dirtySegments: EditableSegmentData[] = basicSegments.map((seg, idx) => ({
  ...seg,
  id: `dirty-${idx + 1}`,
  isDirty: idx % 2 === 0, // Every other segment is dirty
}))

// ============================================================================
// Special Cases
// ============================================================================

export const pointSegment: EditableSegmentData = {
  id: 'point-1',
  start: 1.0,
  end: 1.0, // Zero duration
  label: 'POINT',
  tier: 'Gloss',
  isDirty: false,
}

export const veryLongSegment: EditableSegmentData = {
  id: 'long-1',
  start: 0.0,
  end: 3600.0, // 1 hour
  label: 'LONG_SEGMENT',
  tier: 'Gloss',
  isDirty: false,
}

export const segmentWithSpecialChars: EditableSegmentData = {
  id: 'special-1',
  start: 0.0,
  end: 1.0,
  label: 'Test <tag> & "quotes" \'apostrophe\'',
  tier: 'Gloss',
  isDirty: false,
}

export const segmentWithEmoji: EditableSegmentData = {
  id: 'emoji-1',
  start: 0.0,
  end: 1.0,
  label: 'WAVE_HAND',
  tier: 'Gloss',
  isDirty: false,
}

export const segmentWithUnicode: EditableSegmentData = {
  id: 'unicode-1',
  start: 0.0,
  end: 1.0,
  label: 'Chinese',
  tier: 'Gloss',
  isDirty: false,
}

// ============================================================================
// History/Undo-Redo Fixtures
// ============================================================================

export const boundaryChangeAction: SegmentEditAction = {
  type: 'UPDATE_BOUNDARY',
  segmentId: 'seg-1',
  field: 'end',
  oldValue: 1.5,
  newValue: 2.0,
}

export const deleteAction: SegmentEditAction = {
  type: 'DELETE_SEGMENTS',
  segments: [editableSegments[0]],
}

export const mergeAction: SegmentEditAction = {
  type: 'MERGE_SEGMENTS',
  segments: adjacentPairSegments,
  merged: {
    id: 'merged-1',
    start: 0.0,
    end: 2.0,
    label: 'FIRST',
    tier: 'Gloss',
    isDirty: true,
  },
}

export const splitAction: SegmentEditAction = {
  type: 'SPLIT_SEGMENT',
  original: { id: 'orig-1', start: 0.0, end: 2.0, label: 'ORIGINAL', tier: 'Gloss', isDirty: false },
  parts: [
    { id: 'split-1', start: 0.0, end: 1.0, label: 'ORIGINAL', tier: 'Gloss', isDirty: true },
    { id: 'split-2', start: 1.0, end: 2.0, label: 'ORIGINAL', tier: 'Gloss', isDirty: true },
  ],
}

export const historyEntries: HistoryEntry[] = [
  { action: boundaryChangeAction, timestamp: Date.now() - 3000 },
  { action: deleteAction, timestamp: Date.now() - 2000 },
  { action: mergeAction, timestamp: Date.now() - 1000 },
]

// ============================================================================
// Factory Functions
// ============================================================================

/**
 * Create a segment with custom properties
 */
export function createSegment(overrides: Partial<Segment> = {}): Segment {
  return {
    start: 0,
    end: 1,
    label: 'TEST',
    tier: 'Gloss',
    confidence: 0.9,
    ...overrides,
  }
}

/**
 * Create an editable segment with custom properties
 */
export function createEditableSegment(
  overrides: Partial<EditableSegmentData> = {}
): EditableSegmentData {
  return {
    id: `seg-${Math.random().toString(36).slice(2, 9)}`,
    start: 0,
    end: 1,
    label: 'TEST',
    tier: 'Gloss',
    confidence: 0.9,
    isDirty: false,
    ...overrides,
  }
}

/**
 * Create a list of sequential segments
 */
export function createSequentialSegments(
  count: number,
  segmentDuration: number = 1.0,
  options: {
    tier?: string
    labelPrefix?: string
    gap?: number
  } = {}
): EditableSegmentData[] {
  const { tier = 'Gloss', labelPrefix = 'SEG', gap = 0 } = options

  return Array.from({ length: count }, (_, i) => {
    const start = i * (segmentDuration + gap)
    const end = start + segmentDuration

    return createEditableSegment({
      id: `seq-${i + 1}`,
      start,
      end,
      label: `${labelPrefix}_${i + 1}`,
      tier,
    })
  })
}

/**
 * Create overlapping segments for conflict testing
 */
export function createOverlappingSegments(
  overlapAmount: number = 0.5
): EditableSegmentData[] {
  return [
    createEditableSegment({ id: 'overlap-1', start: 0, end: 2, label: 'A' }),
    createEditableSegment({
      id: 'overlap-2',
      start: 2 - overlapAmount,
      end: 4 - overlapAmount,
      label: 'B',
    }),
  ]
}

/**
 * Create segments for multi-tier testing
 */
export function createMultiTierSegments(
  tiers: string[],
  segmentsPerTier: number = 3
): EditableSegmentData[] {
  return tiers.flatMap((tier, tierIdx) =>
    createSequentialSegments(segmentsPerTier, 1.0, {
      tier,
      labelPrefix: tier.toUpperCase().slice(0, 3),
    }).map((seg, segIdx) => ({
      ...seg,
      id: `mt-${tierIdx}-${segIdx}`,
    }))
  )
}

// ============================================================================
// API Response Mocks
// ============================================================================

export const segmentsApiResponse = {
  metadata: { source: 'test', created: '2024-01-01' },
  tiers: ['Gloss', 'Translation'],
  segments: basicSegments,
  count: basicSegments.length,
}

export const emptyApiResponse = {
  metadata: {},
  tiers: [],
  segments: [],
  count: 0,
}

export const multiTierApiResponse = {
  metadata: { source: 'test', created: '2024-01-01' },
  tiers: ['Gloss', 'Translation', 'NonManual'],
  segments: multiTierSegments,
  count: multiTierSegments.length,
}

export const exportSuccessResponse = {
  status: 'success',
  path: '/tmp/test-export.eaf',
}

export const exportErrorResponse = {
  status: 'error',
  detail: 'Failed to export segments',
}
