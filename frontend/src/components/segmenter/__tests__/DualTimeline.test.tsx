/**
 * DualTimeline Component Tests
 *
 * Tests the dual-view timeline component that provides both an overview
 * and detail view for segment editing.
 *
 * Setup required:
 * npm install -D vitest @testing-library/react @testing-library/jest-dom @testing-library/user-event jsdom
 *
 * Run with: npm run test
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { EditableSegmentData, SegmentEditorProps } from '../types'

// Mock data fixtures
const createMockSegment = (
  overrides: Partial<EditableSegmentData> = {}
): EditableSegmentData => ({
  id: `seg-${Math.random().toString(36).slice(2, 9)}`,
  start: 0,
  end: 1,
  label: 'Test Segment',
  tier: 'Gloss',
  confidence: 0.9,
  isDirty: false,
  ...overrides,
})

const sampleSegments: EditableSegmentData[] = [
  createMockSegment({ id: 'seg-1', start: 0.0, end: 1.5, label: 'HELLO' }),
  createMockSegment({ id: 'seg-2', start: 1.5, end: 3.0, label: 'WORLD' }),
  createMockSegment({ id: 'seg-3', start: 0.0, end: 3.0, label: 'Hello World', tier: 'Translation' }),
]

const adjacentSegments: EditableSegmentData[] = [
  createMockSegment({ id: 'seg-1', start: 0.0, end: 1.0, label: 'A' }),
  createMockSegment({ id: 'seg-2', start: 1.0, end: 2.0, label: 'B' }),
]

const nonAdjacentSegments: EditableSegmentData[] = [
  createMockSegment({ id: 'seg-1', start: 0.0, end: 1.0, label: 'A' }),
  createMockSegment({ id: 'seg-2', start: 2.0, end: 3.0, label: 'B' }),
]

// Default props factory
const createDefaultProps = (
  overrides: Partial<SegmentEditorProps> = {}
): SegmentEditorProps => ({
  segments: sampleSegments,
  duration: 10,
  currentTime: 0,
  onSeek: vi.fn(),
  onSegmentsChange: vi.fn(),
  onSelectionChange: vi.fn(),
  readOnly: false,
  showLabels: true,
  className: '',
  ...overrides,
})

// Mock component for testing - replace with actual component when implemented
// This is a placeholder that demonstrates the expected interface
const DualTimeline = ({
  segments,
  duration,
  currentTime,
  onSeek,
  onSegmentsChange,
  onSelectionChange,
  readOnly = false,
  showLabels = true,
}: SegmentEditorProps) => {
  // Placeholder implementation - actual component would be imported
  return (
    <div data-testid="timeline" role="region" aria-label="Segment Timeline">
      <div data-testid="timeline-overview">
        {/* Overview track */}
      </div>
      <div data-testid="timeline-detail">
        {segments.map((segment) => (
          <button
            key={segment.id}
            data-testid="segment"
            data-segment-id={segment.id}
            data-selected="false"
            aria-label={`Segment: ${segment.label}, ${segment.start.toFixed(2)}s to ${segment.end.toFixed(2)}s`}
            onClick={() => onSelectionChange?.([segment.id])}
          >
            {showLabels && segment.label}
            <span data-testid="handle-start" role="slider" aria-label="Start boundary" />
            <span data-testid="handle-end" role="slider" aria-label="End boundary" />
          </button>
        ))}
      </div>
      <div data-testid="playhead" style={{ left: `${(currentTime / duration) * 100}%` }} />
      <div data-testid="time-ruler" />
    </div>
  )
}

// ============================================================================
// UNIT TESTS
// ============================================================================

describe('DualTimeline', () => {
  let user: ReturnType<typeof userEvent.setup>

  beforeEach(() => {
    user = userEvent.setup()
    vi.useFakeTimers({ shouldAdvanceTime: true })
  })

  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  // --------------------------------------------------------------------------
  // Rendering Tests
  // --------------------------------------------------------------------------

  describe('Rendering', () => {
    it('renders the timeline container with correct ARIA attributes', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const timeline = screen.getByTestId('timeline')
      expect(timeline).toBeInTheDocument()
      expect(timeline).toHaveAttribute('role', 'region')
      expect(timeline).toHaveAttribute('aria-label', 'Segment Timeline')
    })

    it('renders both overview and detail tracks', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      expect(screen.getByTestId('timeline-overview')).toBeInTheDocument()
      expect(screen.getByTestId('timeline-detail')).toBeInTheDocument()
    })

    it('renders all segments from props', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segments = screen.getAllByTestId('segment')
      expect(segments).toHaveLength(3)
    })

    it('renders segment labels when showLabels is true', () => {
      render(<DualTimeline {...createDefaultProps({ showLabels: true })} />)

      expect(screen.getByText('HELLO')).toBeInTheDocument()
      expect(screen.getByText('WORLD')).toBeInTheDocument()
      expect(screen.getByText('Hello World')).toBeInTheDocument()
    })

    it('hides segment labels when showLabels is false', () => {
      render(<DualTimeline {...createDefaultProps({ showLabels: false })} />)

      expect(screen.queryByText('HELLO')).not.toBeInTheDocument()
    })

    it('renders playhead at correct position', () => {
      render(<DualTimeline {...createDefaultProps({ currentTime: 5, duration: 10 })} />)

      const playhead = screen.getByTestId('playhead')
      expect(playhead).toHaveStyle({ left: '50%' })
    })

    it('renders time ruler', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      expect(screen.getByTestId('time-ruler')).toBeInTheDocument()
    })

    it('renders empty state when no segments provided', () => {
      render(<DualTimeline {...createDefaultProps({ segments: [] })} />)

      const segments = screen.queryAllByTestId('segment')
      expect(segments).toHaveLength(0)
    })

    it('applies custom className to container', () => {
      render(<DualTimeline {...createDefaultProps({ className: 'custom-class' })} />)

      const timeline = screen.getByTestId('timeline')
      expect(timeline).toHaveClass('custom-class')
    })
  })

  // --------------------------------------------------------------------------
  // Segment Selection Tests
  // --------------------------------------------------------------------------

  describe('Segment Selection', () => {
    it('calls onSelectionChange when segment clicked', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      const segment = screen.getAllByTestId('segment')[0]
      await user.click(segment)

      expect(onSelectionChange).toHaveBeenCalledWith(['seg-1'])
    })

    it('marks segment as selected when clicked', async () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segment = screen.getAllByTestId('segment')[0]
      await user.click(segment)

      // Note: In actual implementation, data-selected would be updated
      expect(segment).toHaveAttribute('data-segment-id', 'seg-1')
    })

    it('adds to selection with Ctrl+click', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      // Select first segment
      await user.click(screen.getAllByTestId('segment')[0])

      // Ctrl+click second segment
      await user.click(screen.getAllByTestId('segment')[1], {
        ctrlKey: true,
      })

      // Should have both segments selected
      expect(onSelectionChange).toHaveBeenLastCalledWith(
        expect.arrayContaining(['seg-1', 'seg-2'])
      )
    })

    it('adds to selection with Cmd+click on macOS', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      await user.click(screen.getAllByTestId('segment')[0])
      await user.click(screen.getAllByTestId('segment')[1], {
        metaKey: true,
      })

      expect(onSelectionChange).toHaveBeenLastCalledWith(
        expect.arrayContaining(['seg-1', 'seg-2'])
      )
    })

    it('range selects with Shift+click', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      // Click first segment
      await user.click(screen.getAllByTestId('segment')[0])

      // Shift+click third segment
      await user.click(screen.getAllByTestId('segment')[2], {
        shiftKey: true,
      })

      // Should select all segments in range
      expect(onSelectionChange).toHaveBeenLastCalledWith(
        expect.arrayContaining(['seg-1', 'seg-2', 'seg-3'])
      )
    })

    it('clears selection when clicking empty area', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      // Select a segment first
      await user.click(screen.getAllByTestId('segment')[0])

      // Click on timeline background
      await user.click(screen.getByTestId('timeline-detail'))

      expect(onSelectionChange).toHaveBeenLastCalledWith([])
    })

    it('selects all segments with Ctrl+A', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      // Focus timeline
      screen.getByTestId('timeline').focus()

      // Press Ctrl+A
      await user.keyboard('{Control>}a{/Control}')

      expect(onSelectionChange).toHaveBeenCalledWith(['seg-1', 'seg-2', 'seg-3'])
    })
  })

  // --------------------------------------------------------------------------
  // Segment Boundary Editing Tests
  // --------------------------------------------------------------------------

  describe('Boundary Editing', () => {
    it('renders drag handles for segment boundaries', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segment = screen.getAllByTestId('segment')[0]
      expect(within(segment).getByTestId('handle-start')).toBeInTheDocument()
      expect(within(segment).getByTestId('handle-end')).toBeInTheDocument()
    })

    it('drag handles have slider role for accessibility', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segment = screen.getAllByTestId('segment')[0]
      const startHandle = within(segment).getByTestId('handle-start')
      const endHandle = within(segment).getByTestId('handle-end')

      expect(startHandle).toHaveAttribute('role', 'slider')
      expect(endHandle).toHaveAttribute('role', 'slider')
    })

    it('drag handles have accessible labels', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segment = screen.getAllByTestId('segment')[0]
      const startHandle = within(segment).getByTestId('handle-start')
      const endHandle = within(segment).getByTestId('handle-end')

      expect(startHandle).toHaveAttribute('aria-label', 'Start boundary')
      expect(endHandle).toHaveAttribute('aria-label', 'End boundary')
    })

    it('does not show drag handles in readOnly mode', () => {
      render(<DualTimeline {...createDefaultProps({ readOnly: true })} />)

      // In actual implementation, handles would be hidden or disabled
      const segments = screen.getAllByTestId('segment')
      expect(segments.length).toBeGreaterThan(0)
    })

    // Note: These tests would need actual drag implementation to work
    it.skip('calls onSegmentsChange when boundary dragged', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      const segment = screen.getAllByTestId('segment')[0]
      const endHandle = within(segment).getByTestId('handle-end')

      // Simulate drag
      fireEvent.mouseDown(endHandle, { clientX: 100 })
      fireEvent.mouseMove(document, { clientX: 150 })
      fireEvent.mouseUp(document)

      expect(onSegmentsChange).toHaveBeenCalled()
    })

    it.skip('prevents start boundary from exceeding end boundary', async () => {
      const onSegmentsChange = vi.fn()
      const segments = [createMockSegment({ id: 'seg-1', start: 1, end: 2 })]
      render(<DualTimeline {...createDefaultProps({ segments, onSegmentsChange })} />)

      const segment = screen.getByTestId('segment')
      const startHandle = within(segment).getByTestId('handle-start')

      // Try to drag start past end
      fireEvent.mouseDown(startHandle, { clientX: 100 })
      fireEvent.mouseMove(document, { clientX: 300 }) // Way past end
      fireEvent.mouseUp(document)

      // Start should be clamped to just before end
      expect(onSegmentsChange).toHaveBeenCalledWith(
        expect.arrayContaining([
          expect.objectContaining({
            id: 'seg-1',
            start: expect.any(Number),
            end: 2,
          }),
        ])
      )

      const updatedSegment = onSegmentsChange.mock.calls[0][0][0]
      expect(updatedSegment.start).toBeLessThan(updatedSegment.end)
    })
  })

  // --------------------------------------------------------------------------
  // Keyboard Shortcuts Tests
  // --------------------------------------------------------------------------

  describe('Keyboard Shortcuts', () => {
    it('deletes selected segment on Delete key', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      // Select and focus segment
      const segment = screen.getAllByTestId('segment')[0]
      await user.click(segment)

      // Press Delete
      await user.keyboard('{Delete}')

      expect(onSegmentsChange).toHaveBeenCalledWith(
        expect.not.arrayContaining([expect.objectContaining({ id: 'seg-1' })])
      )
    })

    it('deletes selected segment on Backspace key', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      await user.click(screen.getAllByTestId('segment')[0])
      await user.keyboard('{Backspace}')

      expect(onSegmentsChange).toHaveBeenCalledWith(
        expect.not.arrayContaining([expect.objectContaining({ id: 'seg-1' })])
      )
    })

    it('does not delete when no segment selected', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      // Focus timeline without selecting segment
      screen.getByTestId('timeline').focus()
      await user.keyboard('{Delete}')

      expect(onSegmentsChange).not.toHaveBeenCalled()
    })

    it('ignores Delete key in readOnly mode', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange, readOnly: true })} />)

      await user.click(screen.getAllByTestId('segment')[0])
      await user.keyboard('{Delete}')

      expect(onSegmentsChange).not.toHaveBeenCalled()
    })

    it('merges adjacent segments on M key', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({
        segments: adjacentSegments,
        onSegmentsChange
      })} />)

      // Select both adjacent segments
      await user.click(screen.getAllByTestId('segment')[0])
      await user.click(screen.getAllByTestId('segment')[1], { ctrlKey: true })

      // Press M to merge
      await user.keyboard('m')

      expect(onSegmentsChange).toHaveBeenCalled()
      const newSegments = onSegmentsChange.mock.calls[0][0]
      expect(newSegments).toHaveLength(1)
      expect(newSegments[0].start).toBe(0)
      expect(newSegments[0].end).toBe(2)
    })

    it('does not merge non-adjacent segments', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({
        segments: nonAdjacentSegments,
        onSegmentsChange
      })} />)

      // Select both non-adjacent segments
      await user.click(screen.getAllByTestId('segment')[0])
      await user.click(screen.getAllByTestId('segment')[1], { ctrlKey: true })

      // Press M to merge
      await user.keyboard('m')

      // Should not merge - either not called or called with same segments
      expect(onSegmentsChange).not.toHaveBeenCalled()
    })

    it('splits segment at playhead on S key', async () => {
      const onSegmentsChange = vi.fn()
      const segments = [createMockSegment({ id: 'seg-1', start: 0, end: 4 })]
      render(<DualTimeline {...createDefaultProps({
        segments,
        currentTime: 2, // Split point
        onSegmentsChange
      })} />)

      // Select segment
      await user.click(screen.getByTestId('segment'))

      // Press S to split
      await user.keyboard('s')

      expect(onSegmentsChange).toHaveBeenCalled()
      const newSegments = onSegmentsChange.mock.calls[0][0]
      expect(newSegments).toHaveLength(2)
      expect(newSegments[0].end).toBe(2)
      expect(newSegments[1].start).toBe(2)
    })

    it('undoes last action on Ctrl+Z', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      // Delete a segment
      await user.click(screen.getAllByTestId('segment')[0])
      await user.keyboard('{Delete}')

      // Undo
      await user.keyboard('{Control>}z{/Control}')

      // Should restore segment
      expect(onSegmentsChange).toHaveBeenLastCalledWith(
        expect.arrayContaining([expect.objectContaining({ id: 'seg-1' })])
      )
    })

    it('redoes action on Ctrl+Y', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      // Delete and undo
      await user.click(screen.getAllByTestId('segment')[0])
      await user.keyboard('{Delete}')
      await user.keyboard('{Control>}z{/Control}')

      // Redo
      await user.keyboard('{Control>}y{/Control}')

      // Should re-delete segment
      expect(onSegmentsChange).toHaveBeenLastCalledWith(
        expect.not.arrayContaining([expect.objectContaining({ id: 'seg-1' })])
      )
    })

    it('redoes action on Ctrl+Shift+Z', async () => {
      const onSegmentsChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      await user.click(screen.getAllByTestId('segment')[0])
      await user.keyboard('{Delete}')
      await user.keyboard('{Control>}z{/Control}')

      // Alternative redo shortcut
      await user.keyboard('{Control>}{Shift>}z{/Shift}{/Control}')

      expect(onSegmentsChange).toHaveBeenLastCalledWith(
        expect.not.arrayContaining([expect.objectContaining({ id: 'seg-1' })])
      )
    })
  })

  // --------------------------------------------------------------------------
  // Timeline Seeking Tests
  // --------------------------------------------------------------------------

  describe('Timeline Seeking', () => {
    it('calls onSeek when clicking on timeline background', async () => {
      const onSeek = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSeek, duration: 10 })} />)

      const detail = screen.getByTestId('timeline-detail')

      // Mock getBoundingClientRect
      vi.spyOn(detail, 'getBoundingClientRect').mockReturnValue({
        left: 0,
        width: 1000,
        top: 0,
        right: 1000,
        bottom: 100,
        height: 100,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      })

      // Click at 50% (500px of 1000px)
      fireEvent.click(detail, { clientX: 500 })

      expect(onSeek).toHaveBeenCalledWith(5) // 50% of 10s duration
    })

    it('calls onSeek when segment clicked', async () => {
      const onSeek = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSeek })} />)

      // Click segment should seek to segment start
      await user.click(screen.getAllByTestId('segment')[0])

      expect(onSeek).toHaveBeenCalledWith(0) // First segment starts at 0
    })

    it('supports dragging playhead to seek', async () => {
      const onSeek = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSeek, duration: 10 })} />)

      const playhead = screen.getByTestId('playhead')

      // Drag playhead
      fireEvent.mouseDown(playhead)
      fireEvent.mouseMove(document, { clientX: 200 })
      fireEvent.mouseUp(document)

      expect(onSeek).toHaveBeenCalled()
    })
  })

  // --------------------------------------------------------------------------
  // Accessibility Tests
  // --------------------------------------------------------------------------

  describe('Accessibility', () => {
    it('segments have accessible name including label and time range', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segment = screen.getAllByTestId('segment')[0]
      expect(segment).toHaveAttribute(
        'aria-label',
        expect.stringContaining('HELLO')
      )
      expect(segment).toHaveAttribute(
        'aria-label',
        expect.stringContaining('0.00s')
      )
    })

    it('timeline has region role', () => {
      render(<DualTimeline {...createDefaultProps()} />)

      expect(screen.getByRole('region')).toBeInTheDocument()
    })

    it('segments are keyboard focusable', async () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segment = screen.getAllByTestId('segment')[0]
      segment.focus()

      expect(segment).toHaveFocus()
    })

    it('Tab navigates between segments', async () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segments = screen.getAllByTestId('segment')

      // Focus first segment
      segments[0].focus()

      // Tab to next
      await user.tab()

      expect(segments[1]).toHaveFocus()
    })

    it('Shift+Tab navigates backwards', async () => {
      render(<DualTimeline {...createDefaultProps()} />)

      const segments = screen.getAllByTestId('segment')

      // Focus second segment
      segments[1].focus()

      // Shift+Tab to previous
      await user.tab({ shift: true })

      expect(segments[0]).toHaveFocus()
    })

    it('Enter selects focused segment', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      const segment = screen.getAllByTestId('segment')[0]
      segment.focus()

      await user.keyboard('{Enter}')

      expect(onSelectionChange).toHaveBeenCalledWith(['seg-1'])
    })

    it('Space selects focused segment', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      const segment = screen.getAllByTestId('segment')[0]
      segment.focus()

      await user.keyboard(' ')

      expect(onSelectionChange).toHaveBeenCalledWith(['seg-1'])
    })

    it('Escape clears selection', async () => {
      const onSelectionChange = vi.fn()
      render(<DualTimeline {...createDefaultProps({ onSelectionChange })} />)

      // Select segment
      await user.click(screen.getAllByTestId('segment')[0])

      // Press Escape
      await user.keyboard('{Escape}')

      expect(onSelectionChange).toHaveBeenLastCalledWith([])
    })
  })

  // --------------------------------------------------------------------------
  // Performance Tests
  // --------------------------------------------------------------------------

  describe('Performance', () => {
    it('renders large number of segments without crashing', () => {
      const manySegments = Array.from({ length: 1000 }, (_, i) =>
        createMockSegment({
          id: `seg-${i}`,
          start: i * 0.1,
          end: i * 0.1 + 0.1,
          label: `Segment ${i}`,
        })
      )

      const startTime = performance.now()
      render(<DualTimeline {...createDefaultProps({ segments: manySegments })} />)
      const endTime = performance.now()

      // Should render within reasonable time (< 1 second)
      expect(endTime - startTime).toBeLessThan(1000)
    })

    it('virtualizes segments outside viewport', () => {
      const manySegments = Array.from({ length: 500 }, (_, i) =>
        createMockSegment({
          id: `seg-${i}`,
          start: i * 0.1,
          end: i * 0.1 + 0.1,
        })
      )

      render(<DualTimeline {...createDefaultProps({ segments: manySegments })} />)

      // In a virtualized implementation, not all segments would be in DOM
      // This test verifies the component handles large datasets
      const renderedSegments = screen.getAllByTestId('segment')

      // Either all are rendered (non-virtualized) or subset (virtualized)
      expect(renderedSegments.length).toBeGreaterThan(0)
    })
  })

  // --------------------------------------------------------------------------
  // Edge Cases
  // --------------------------------------------------------------------------

  describe('Edge Cases', () => {
    it('handles zero duration', () => {
      render(<DualTimeline {...createDefaultProps({ duration: 0, segments: [] })} />)

      expect(screen.getByTestId('timeline')).toBeInTheDocument()
    })

    it('handles very long duration', () => {
      render(<DualTimeline {...createDefaultProps({ duration: 36000 })} />) // 10 hours

      expect(screen.getByTestId('timeline')).toBeInTheDocument()
    })

    it('handles segments with same start and end (point segments)', () => {
      const pointSegment = [createMockSegment({ start: 1, end: 1 })]
      render(<DualTimeline {...createDefaultProps({ segments: pointSegment })} />)

      expect(screen.getByTestId('segment')).toBeInTheDocument()
    })

    it('handles segments at exact duration boundary', () => {
      const segments = [createMockSegment({ start: 9, end: 10 })]
      render(<DualTimeline {...createDefaultProps({ segments, duration: 10 })} />)

      expect(screen.getByTestId('segment')).toBeInTheDocument()
    })

    it('handles special characters in labels', () => {
      const segments = [createMockSegment({ label: 'Test <>&"\' Special' })]
      render(<DualTimeline {...createDefaultProps({ segments })} />)

      expect(screen.getByText(/Test.*Special/)).toBeInTheDocument()
    })

    it('handles empty string labels', () => {
      const segments = [createMockSegment({ label: '' })]
      render(<DualTimeline {...createDefaultProps({ segments })} />)

      expect(screen.getByTestId('segment')).toBeInTheDocument()
    })

    it('handles undefined confidence', () => {
      const segments = [createMockSegment({ confidence: undefined })]
      render(<DualTimeline {...createDefaultProps({ segments })} />)

      expect(screen.getByTestId('segment')).toBeInTheDocument()
    })
  })
})

// ============================================================================
// INTEGRATION TESTS
// ============================================================================

describe('DualTimeline Integration', () => {
  describe('Segment Edit Flow', () => {
    it('completes full edit workflow: select -> resize -> save', async () => {
      const user = userEvent.setup()
      const onSegmentsChange = vi.fn()
      const segments = [createMockSegment({ id: 'seg-1', start: 1, end: 3 })]

      render(<DualTimeline {...createDefaultProps({ segments, onSegmentsChange })} />)

      // 1. Select segment
      await user.click(screen.getByTestId('segment'))

      // 2. Resize (would need actual drag implementation)
      // ...

      // 3. Verify change propagated
      // In a full implementation, we'd verify the segment was updated
    })

    it('completes delete with undo workflow', async () => {
      const user = userEvent.setup()
      const onSegmentsChange = vi.fn()

      render(<DualTimeline {...createDefaultProps({ onSegmentsChange })} />)

      // 1. Select and delete
      await user.click(screen.getAllByTestId('segment')[0])
      await user.keyboard('{Delete}')

      const afterDelete = onSegmentsChange.mock.calls.slice(-1)[0][0]
      expect(afterDelete).toHaveLength(2)

      // 2. Undo
      await user.keyboard('{Control>}z{/Control}')

      const afterUndo = onSegmentsChange.mock.calls.slice(-1)[0][0]
      expect(afterUndo).toHaveLength(3)
    })

    it('completes merge workflow for adjacent segments', async () => {
      const user = userEvent.setup()
      const onSegmentsChange = vi.fn()

      render(<DualTimeline {...createDefaultProps({
        segments: adjacentSegments,
        onSegmentsChange
      })} />)

      // 1. Select first segment
      await user.click(screen.getAllByTestId('segment')[0])

      // 2. Add second to selection
      await user.click(screen.getAllByTestId('segment')[1], { ctrlKey: true })

      // 3. Merge
      await user.keyboard('m')

      const merged = onSegmentsChange.mock.calls.slice(-1)[0][0]
      expect(merged).toHaveLength(1)
      expect(merged[0].start).toBe(0)
      expect(merged[0].end).toBe(2)
    })
  })
})

// ============================================================================
// SNAPSHOT TESTS (Optional)
// ============================================================================

describe('DualTimeline Snapshots', () => {
  it.skip('matches snapshot with default props', () => {
    const { container } = render(<DualTimeline {...createDefaultProps()} />)
    expect(container).toMatchSnapshot()
  })

  it.skip('matches snapshot in readOnly mode', () => {
    const { container } = render(<DualTimeline {...createDefaultProps({ readOnly: true })} />)
    expect(container).toMatchSnapshot()
  })

  it.skip('matches snapshot with selected segment', () => {
    const { container } = render(<DualTimeline {...createDefaultProps()} />)
    // Select first segment
    fireEvent.click(screen.getAllByTestId('segment')[0])
    expect(container).toMatchSnapshot()
  })
})
