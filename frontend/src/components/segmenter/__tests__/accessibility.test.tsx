/**
 * Accessibility Tests for Segmenter Components
 *
 * Tests WCAG 2.1 compliance for:
 * - 2.1.1 Keyboard: All functionality available from keyboard
 * - 2.4.7 Focus Visible: Focus indicator is visible
 * - 4.1.2 Name, Role, Value: Proper ARIA attributes
 * - 1.4.3 Contrast: Sufficient color contrast for text
 *
 * Run with: npm run test
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { EditableSegment } from '../EditableSegment'
import { SegmentEditor } from '../SegmentEditor'
import type { EditableSegmentData } from '../types'

// ============================================================================
// Test Fixtures
// ============================================================================

const createMockSegment = (
  overrides: Partial<EditableSegmentData> = {}
): EditableSegmentData => ({
  id: `seg-${Math.random().toString(36).slice(2, 9)}`,
  start: 0,
  end: 1,
  label: 'Test Segment',
  tier: 'gloss',
  confidence: 0.9,
  isDirty: false,
  ...overrides,
})

const defaultSegmentProps = {
  segment: createMockSegment({ id: 'seg-1', start: 0, end: 2, label: 'HELLO' }),
  duration: 10,
  isSelected: false,
  isMultiSelected: false,
  tierColor: 'bg-blue-500',
  onSelect: vi.fn(),
  onBoundaryChange: vi.fn(),
  onBoundaryChangeStart: vi.fn(),
  onBoundaryChangeEnd: vi.fn(),
  showLabel: true,
}

const sampleSegments: EditableSegmentData[] = [
  createMockSegment({ id: 'seg-1', start: 0.0, end: 1.5, label: 'HELLO', tier: 'gloss' }),
  createMockSegment({ id: 'seg-2', start: 1.5, end: 3.0, label: 'WORLD', tier: 'gloss' }),
  createMockSegment({ id: 'seg-3', start: 0.0, end: 3.0, label: 'Hello World', tier: 'translation' }),
]

// ============================================================================
// WCAG 2.1.1 - Keyboard Accessibility Tests
// ============================================================================

describe('WCAG 2.1.1 - Keyboard Accessibility', () => {
  let user: ReturnType<typeof userEvent.setup>

  beforeEach(() => {
    user = userEvent.setup()
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  describe('EditableSegment', () => {
    it('has tabIndex=0 making it focusable', () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      expect(segment).toHaveAttribute('tabIndex', '0')
    })

    it('can be focused with Tab key', async () => {
      render(
        <div>
          <button>Before</button>
          <EditableSegment {...defaultSegmentProps} />
          <button>After</button>
        </div>
      )

      const beforeButton = screen.getByText('Before')
      beforeButton.focus()

      await user.tab()

      const segment = screen.getByRole('option')
      expect(segment).toHaveFocus()
    })

    it('selects segment on Enter key press', async () => {
      const onSelect = vi.fn()
      render(<EditableSegment {...defaultSegmentProps} onSelect={onSelect} />)

      const segment = screen.getByRole('option')
      segment.focus()

      await user.keyboard('{Enter}')

      expect(onSelect).toHaveBeenCalledWith('seg-1', false, false)
    })

    it('selects segment on Space key press', async () => {
      const onSelect = vi.fn()
      render(<EditableSegment {...defaultSegmentProps} onSelect={onSelect} />)

      const segment = screen.getByRole('option')
      segment.focus()

      await user.keyboard(' ')

      expect(onSelect).toHaveBeenCalledWith('seg-1', false, false)
    })

    it('supports Ctrl+Enter for multi-select', async () => {
      const onSelect = vi.fn()
      render(<EditableSegment {...defaultSegmentProps} onSelect={onSelect} />)

      const segment = screen.getByRole('option')
      segment.focus()

      await user.keyboard('{Control>}{Enter}{/Control}')

      expect(onSelect).toHaveBeenCalledWith('seg-1', true, false)
    })

    it('supports Shift+Enter for range select', async () => {
      const onSelect = vi.fn()
      render(<EditableSegment {...defaultSegmentProps} onSelect={onSelect} />)

      const segment = screen.getByRole('option')
      segment.focus()

      await user.keyboard('{Shift>}{Enter}{/Shift}')

      expect(onSelect).toHaveBeenCalledWith('seg-1', false, true)
    })

    it('dispatches navigation event on ArrowRight key', async () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      segment.focus()

      const navigateHandler = vi.fn()
      segment.addEventListener('segment-navigate', navigateHandler as EventListener)

      await user.keyboard('{ArrowRight}')

      expect(navigateHandler).toHaveBeenCalled()
      const event = navigateHandler.mock.calls[0][0] as CustomEvent
      expect(event.detail.direction).toBe('next')
    })

    it('dispatches navigation event on ArrowLeft key', async () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      segment.focus()

      const navigateHandler = vi.fn()
      segment.addEventListener('segment-navigate', navigateHandler as EventListener)

      await user.keyboard('{ArrowLeft}')

      expect(navigateHandler).toHaveBeenCalled()
      const event = navigateHandler.mock.calls[0][0] as CustomEvent
      expect(event.detail.direction).toBe('prev')
    })

    it('dispatches navigation event on Home key', async () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      segment.focus()

      const navigateHandler = vi.fn()
      segment.addEventListener('segment-navigate', navigateHandler as EventListener)

      await user.keyboard('{Home}')

      expect(navigateHandler).toHaveBeenCalled()
      const event = navigateHandler.mock.calls[0][0] as CustomEvent
      expect(event.detail.direction).toBe('first')
    })

    it('dispatches navigation event on End key', async () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      segment.focus()

      const navigateHandler = vi.fn()
      segment.addEventListener('segment-navigate', navigateHandler as EventListener)

      await user.keyboard('{End}')

      expect(navigateHandler).toHaveBeenCalled()
      const event = navigateHandler.mock.calls[0][0] as CustomEvent
      expect(event.detail.direction).toBe('last')
    })
  })

  describe('SegmentEditor - Keyboard Navigation', () => {
    const editorProps = {
      segments: sampleSegments,
      duration: 10,
      currentTime: 0,
      onSeek: vi.fn(),
      onSegmentsChange: vi.fn(),
      onSelectionChange: vi.fn(),
      readOnly: false,
      showLabels: true,
    }

    it('timeline container has listbox role', () => {
      render(<SegmentEditor {...editorProps} />)

      const listbox = screen.getByRole('listbox')
      expect(listbox).toBeInTheDocument()
    })

    it('allows arrow key navigation between segments', async () => {
      render(<SegmentEditor {...editorProps} />)

      const segments = screen.getAllByRole('option')
      expect(segments.length).toBe(3)

      // Focus first segment
      segments[0].focus()
      expect(segments[0]).toHaveFocus()

      // Press ArrowRight to move to next segment
      await user.keyboard('{ArrowRight}')
      expect(segments[1]).toHaveFocus()
    })

    it('wraps around from last to first segment on ArrowRight', async () => {
      render(<SegmentEditor {...editorProps} />)

      const segments = screen.getAllByRole('option')

      // Focus last segment
      segments[segments.length - 1].focus()

      // Press ArrowRight should wrap to first
      await user.keyboard('{ArrowRight}')
      expect(segments[0]).toHaveFocus()
    })

    it('wraps around from first to last segment on ArrowLeft', async () => {
      render(<SegmentEditor {...editorProps} />)

      const segments = screen.getAllByRole('option')

      // Focus first segment
      segments[0].focus()

      // Press ArrowLeft should wrap to last
      await user.keyboard('{ArrowLeft}')
      expect(segments[segments.length - 1]).toHaveFocus()
    })

    it('Home key moves focus to first segment', async () => {
      render(<SegmentEditor {...editorProps} />)

      const segments = screen.getAllByRole('option')

      // Focus middle segment
      segments[1].focus()

      // Press Home
      await user.keyboard('{Home}')
      expect(segments[0]).toHaveFocus()
    })

    it('End key moves focus to last segment', async () => {
      render(<SegmentEditor {...editorProps} />)

      const segments = screen.getAllByRole('option')

      // Focus first segment
      segments[0].focus()

      // Press End
      await user.keyboard('{End}')
      expect(segments[segments.length - 1]).toHaveFocus()
    })
  })
})

// ============================================================================
// WCAG 2.4.7 - Focus Visible Tests
// ============================================================================

describe('WCAG 2.4.7 - Focus Visible', () => {
  it('EditableSegment has visible focus ring class', () => {
    render(<EditableSegment {...defaultSegmentProps} />)

    const segment = screen.getByRole('option')

    // Check for focus ring classes in className
    expect(segment.className).toContain('focus:ring-2')
    expect(segment.className).toContain('focus:ring-blue-500')
    expect(segment.className).toContain('focus:ring-offset-2')
  })

  it('EditableSegment has focus-visible ring class', () => {
    render(<EditableSegment {...defaultSegmentProps} />)

    const segment = screen.getByRole('option')

    // Check for focus-visible classes (keyboard-only focus)
    expect(segment.className).toContain('focus-visible:ring-2')
    expect(segment.className).toContain('focus-visible:ring-blue-500')
  })

  it('focus ring has sufficient offset from background', () => {
    render(<EditableSegment {...defaultSegmentProps} />)

    const segment = screen.getByRole('option')

    // Ring offset ensures focus is visible against colored backgrounds
    expect(segment.className).toContain('ring-offset-2')
    expect(segment.className).toContain('ring-offset-background')
  })

  it('removes default outline for custom focus styling', () => {
    render(<EditableSegment {...defaultSegmentProps} />)

    const segment = screen.getByRole('option')

    // Should have outline-none to replace with ring
    expect(segment.className).toContain('outline-none')
  })
})

// ============================================================================
// WCAG 4.1.2 - Name, Role, Value Tests
// ============================================================================

describe('WCAG 4.1.2 - Name, Role, Value', () => {
  describe('EditableSegment ARIA attributes', () => {
    it('has role="option" for listbox pattern', () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      expect(segment).toBeInTheDocument()
    })

    it('has aria-selected attribute reflecting selection state', () => {
      const { rerender } = render(
        <EditableSegment {...defaultSegmentProps} isSelected={false} />
      )

      let segment = screen.getByRole('option')
      expect(segment).toHaveAttribute('aria-selected', 'false')

      rerender(<EditableSegment {...defaultSegmentProps} isSelected={true} />)

      segment = screen.getByRole('option')
      expect(segment).toHaveAttribute('aria-selected', 'true')
    })

    it('has aria-label with segment information', () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      const ariaLabel = segment.getAttribute('aria-label')

      expect(ariaLabel).toContain('HELLO') // Label
      expect(ariaLabel).toContain('0:00') // Start time
      expect(ariaLabel).toContain('0:02') // End time
    })

    it('aria-label includes confidence when present', () => {
      const segmentWithConfidence = createMockSegment({
        id: 'seg-1',
        label: 'TEST',
        confidence: 0.85,
      })

      render(
        <EditableSegment
          {...defaultSegmentProps}
          segment={segmentWithConfidence}
        />
      )

      const segment = screen.getByRole('option')
      const ariaLabel = segment.getAttribute('aria-label')

      expect(ariaLabel).toContain('confidence 85%')
    })

    it('aria-label indicates unsaved changes when dirty', () => {
      const dirtySegment = createMockSegment({
        id: 'seg-1',
        label: 'TEST',
        isDirty: true,
      })

      render(
        <EditableSegment {...defaultSegmentProps} segment={dirtySegment} />
      )

      const segment = screen.getByRole('option')
      const ariaLabel = segment.getAttribute('aria-label')

      expect(ariaLabel).toContain('unsaved changes')
    })

    it('handles unlabeled segments gracefully', () => {
      const unlabeledSegment = createMockSegment({
        id: 'seg-1',
        label: '',
      })

      render(
        <EditableSegment {...defaultSegmentProps} segment={unlabeledSegment} />
      )

      const segment = screen.getByRole('option')
      const ariaLabel = segment.getAttribute('aria-label')

      expect(ariaLabel).toContain('unlabeled')
    })

    it('has data-segment attribute for identification', () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      expect(segment).toHaveAttribute('data-segment')
    })

    it('has data-segment-id attribute', () => {
      render(<EditableSegment {...defaultSegmentProps} />)

      const segment = screen.getByRole('option')
      expect(segment).toHaveAttribute('data-segment-id', 'seg-1')
    })
  })

  describe('SegmentEditor ARIA structure', () => {
    const editorProps = {
      segments: sampleSegments,
      duration: 10,
      currentTime: 0,
      onSeek: vi.fn(),
      onSegmentsChange: vi.fn(),
      readOnly: false,
      showLabels: true,
    }

    it('timeline container has role="listbox"', () => {
      render(<SegmentEditor {...editorProps} />)

      const listbox = screen.getByRole('listbox')
      expect(listbox).toBeInTheDocument()
    })

    it('listbox has aria-label describing content', () => {
      render(<SegmentEditor {...editorProps} />)

      const listbox = screen.getByRole('listbox')
      expect(listbox).toHaveAttribute('aria-label', 'Timeline segments')
    })

    it('listbox has aria-orientation="horizontal"', () => {
      render(<SegmentEditor {...editorProps} />)

      const listbox = screen.getByRole('listbox')
      expect(listbox).toHaveAttribute('aria-orientation', 'horizontal')
    })

    it('listbox has aria-multiselectable="true"', () => {
      render(<SegmentEditor {...editorProps} />)

      const listbox = screen.getByRole('listbox')
      expect(listbox).toHaveAttribute('aria-multiselectable', 'true')
    })

    it('tier tracks have role="group" with labels', () => {
      render(<SegmentEditor {...editorProps} />)

      const groups = screen.getAllByRole('group')
      expect(groups.length).toBeGreaterThan(0)

      // Each group should have an aria-label
      groups.forEach((group) => {
        expect(group).toHaveAttribute('aria-label')
        expect(group.getAttribute('aria-label')).toContain('tier')
      })
    })

    it('decorative elements have aria-hidden="true"', () => {
      render(<SegmentEditor {...editorProps} />)

      // Background track should be hidden from screen readers
      const hiddenElements = document.querySelectorAll('[aria-hidden="true"]')
      expect(hiddenElements.length).toBeGreaterThan(0)
    })
  })

  describe('Toolbar button accessibility', () => {
    const editorProps = {
      segments: sampleSegments,
      duration: 10,
      currentTime: 0,
      onSeek: vi.fn(),
      onSegmentsChange: vi.fn(),
      readOnly: false,
      showLabels: true,
    }

    it('all toolbar buttons have aria-label', () => {
      render(<SegmentEditor {...editorProps} />)

      const buttons = screen.getAllByRole('button')
      buttons.forEach((button) => {
        expect(
          button.hasAttribute('aria-label') || button.textContent
        ).toBeTruthy()
      })
    })

    it('disabled buttons have disabled attribute', () => {
      render(<SegmentEditor {...editorProps} />)

      // Delete button should be disabled when nothing selected
      const deleteButton = screen.getByRole('button', {
        name: /delete/i,
      })
      expect(deleteButton).toBeDisabled()
    })
  })
})

// ============================================================================
// WCAG 1.4.3 - Contrast (Minimum) Tests
// ============================================================================

describe('WCAG 1.4.3 - Contrast', () => {
  it('segment labels have text-shadow for contrast', () => {
    render(<EditableSegment {...defaultSegmentProps} showLabel={true} />)

    const segment = screen.getByRole('option')

    // Find the label span (aria-hidden since info is in aria-label)
    const labelSpan = segment.querySelector('span[aria-hidden="true"]')

    if (labelSpan) {
      const className = labelSpan.className

      // Should have drop-shadow for contrast
      expect(className).toContain('drop-shadow')
      // Should have text-shadow for additional contrast
      expect(className).toContain('[text-shadow:')
    }
  })

  it('segment labels use white text on colored backgrounds', () => {
    render(<EditableSegment {...defaultSegmentProps} showLabel={true} />)

    const segment = screen.getByRole('option')
    const labelSpan = segment.querySelector('span[aria-hidden="true"]')

    if (labelSpan) {
      const className = labelSpan.className
      expect(className).toContain('text-white')
    }
  })

  it('labels use font-semibold for better readability', () => {
    render(<EditableSegment {...defaultSegmentProps} showLabel={true} />)

    const segment = screen.getByRole('option')
    const labelSpan = segment.querySelector('span[aria-hidden="true"]')

    if (labelSpan) {
      const className = labelSpan.className
      expect(className).toContain('font-semibold')
    }
  })

  it('visual label is hidden from screen readers (info in aria-label)', () => {
    render(<EditableSegment {...defaultSegmentProps} showLabel={true} />)

    const segment = screen.getByRole('option')
    const labelSpan = segment.querySelector('span[aria-hidden="true"]')

    // Label span should be hidden since full info is in aria-label
    expect(labelSpan).toHaveAttribute('aria-hidden', 'true')
  })
})

// ============================================================================
// Integration Tests - Complete Accessibility Flow
// ============================================================================

describe('Accessibility Integration', () => {
  let user: ReturnType<typeof userEvent.setup>

  beforeEach(() => {
    user = userEvent.setup()
  })

  const editorProps = {
    segments: sampleSegments,
    duration: 10,
    currentTime: 0,
    onSeek: vi.fn(),
    onSegmentsChange: vi.fn(),
    onSelectionChange: vi.fn(),
    readOnly: false,
    showLabels: true,
  }

  it('complete keyboard-only workflow: navigate, select, and operate', async () => {
    const onSelectionChange = vi.fn()
    render(<SegmentEditor {...editorProps} onSelectionChange={onSelectionChange} />)

    // Find segments
    const segments = screen.getAllByRole('option')
    expect(segments.length).toBe(3)

    // 1. Tab to first segment
    await user.tab()
    await user.tab() // May need multiple tabs depending on toolbar

    // Find focused segment
    const focusedSegment = document.activeElement
    expect(focusedSegment?.getAttribute('role')).toBe('option')

    // 2. Navigate with arrow keys
    await user.keyboard('{ArrowRight}')

    // 3. Select with Enter
    await user.keyboard('{Enter}')
    expect(onSelectionChange).toHaveBeenCalled()
  })

  it('screen reader can understand segment structure', () => {
    render(<SegmentEditor {...editorProps} />)

    // Main container
    const listbox = screen.getByRole('listbox')
    expect(listbox).toHaveAttribute('aria-label')

    // Tier groups
    const groups = screen.getAllByRole('group')
    groups.forEach((group) => {
      expect(group).toHaveAttribute('aria-label')
    })

    // Individual segments
    const options = screen.getAllByRole('option')
    options.forEach((option) => {
      expect(option).toHaveAttribute('aria-label')
      expect(option).toHaveAttribute('aria-selected')
    })
  })

  it('focus moves logically through the interface', async () => {
    render(<SegmentEditor {...editorProps} />)

    // Start at body
    document.body.focus()

    // Tab through interface
    const focusOrder: string[] = []

    for (let i = 0; i < 20; i++) {
      await user.tab()
      const focused = document.activeElement

      if (focused && focused !== document.body) {
        const role = focused.getAttribute('role')
        const label = focused.getAttribute('aria-label') || focused.textContent
        focusOrder.push(`${role || 'element'}: ${label?.slice(0, 20)}`)
      }
    }

    // Should include both toolbar buttons and segments
    expect(focusOrder.some((item) => item.includes('button'))).toBe(true)
    expect(focusOrder.some((item) => item.includes('option'))).toBe(true)
  })

  it('maintains focus when segment is selected via keyboard', async () => {
    render(<SegmentEditor {...editorProps} />)

    const segments = screen.getAllByRole('option')
    segments[0].focus()

    expect(segments[0]).toHaveFocus()

    await user.keyboard('{Enter}')

    // Focus should remain on the segment after selection
    expect(segments[0]).toHaveFocus()
  })
})
