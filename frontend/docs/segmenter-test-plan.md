# Segmentation Tool Testing Strategy

## Overview

This document outlines the comprehensive testing strategy for the SLTK Segmentation Tool frontend components. The testing approach covers unit tests, integration tests, end-to-end (E2E) tests, and accessibility testing.

## Test Stack

### Recommended Testing Tools

| Tool | Purpose | Installation |
|------|---------|--------------|
| **Vitest** | Unit & integration testing (Vite-native) | `npm install -D vitest @testing-library/react @testing-library/jest-dom @testing-library/user-event` |
| **jsdom** | Browser environment simulation | `npm install -D jsdom` |
| **MSW** | API mocking | `npm install -D msw` |
| **Playwright** | E2E testing | `npm install -D @playwright/test` |
| **axe-core** | Accessibility testing | `npm install -D @axe-core/playwright` |

### Configuration Files

**vitest.config.ts**
```typescript
import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.{test,spec}.{ts,tsx}'],
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json', 'html'],
      include: ['src/components/segmenter/**/*'],
    },
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
})
```

**src/test/setup.ts**
```typescript
import '@testing-library/jest-dom'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

// Cleanup after each test
afterEach(() => {
  cleanup()
})

// Mock window.matchMedia
Object.defineProperty(window, 'matchMedia', {
  writable: true,
  value: vi.fn().mockImplementation(query => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })),
})

// Mock ResizeObserver
global.ResizeObserver = vi.fn().mockImplementation(() => ({
  observe: vi.fn(),
  unobserve: vi.fn(),
  disconnect: vi.fn(),
}))
```

---

## Component Architecture

### Core Components to Test

| Component | Description | Priority |
|-----------|-------------|----------|
| `DualTimeline` | Main timeline with overview and detail views | High |
| `EditableSegment` | Individual segment with drag handles | High |
| `SegmentEditor` | Container managing selection and editing | High |
| `TierRow` | Single tier track with segments | Medium |
| `Playhead` | Current time indicator | Medium |
| `TimeRuler` | Time scale display | Low |
| `ZoomControls` | Zoom in/out/reset | Low |

### Supporting Components

| Component | Description | Priority |
|-----------|-------------|----------|
| `Timeline` (existing) | Read-only timeline display | Medium |
| `VideoPlayer` (existing) | Synchronized video playback | Medium |

---

## Test Categories

### 1. Unit Tests

Unit tests verify individual components in isolation with mocked dependencies.

#### 1.1 EditableSegment Component

```typescript
// src/components/segmenter/__tests__/EditableSegment.test.tsx

describe('EditableSegment', () => {
  describe('Rendering', () => {
    it('renders segment with correct position and width')
    it('displays label when showLabel is true')
    it('hides label when segment is too narrow')
    it('applies selected styling when isSelected is true')
    it('applies multi-selected styling when isMultiSelected is true')
    it('applies tier color correctly')
  })

  describe('Selection', () => {
    it('calls onSelect with id when clicked')
    it('passes addToSelection=true when Ctrl/Cmd+click')
    it('passes rangeSelect=true when Shift+click')
    it('does not propagate click to parent')
  })

  describe('Boundary Dragging', () => {
    it('calls onBoundaryChangeStart when drag handle mousedown')
    it('calls onBoundaryChange during drag')
    it('calls onBoundaryChangeEnd when drag released')
    it('prevents boundary from going negative')
    it('prevents boundary from exceeding duration')
    it('prevents start from exceeding end')
    it('prevents end from going below start')
    it('respects minSegmentWidth constraint')
  })

  describe('Accessibility', () => {
    it('has correct ARIA role')
    it('has accessible name from label')
    it('drag handles are keyboard focusable')
    it('announces boundary changes to screen readers')
  })
})
```

#### 1.2 SegmentEditor Component

```typescript
// src/components/segmenter/__tests__/SegmentEditor.test.tsx

describe('SegmentEditor', () => {
  describe('Segment Management', () => {
    it('renders all segments from props')
    it('groups segments by tier')
    it('calls onSegmentsChange when segments modified')
    it('maintains segment order within tiers')
  })

  describe('Selection', () => {
    it('selects single segment on click')
    it('adds to selection with Ctrl+click')
    it('range selects with Shift+click')
    it('selects all with Ctrl+A')
    it('clears selection on background click')
    it('calls onSelectionChange when selection changes')
  })

  describe('Keyboard Shortcuts', () => {
    it('deletes selected segments on Delete key')
    it('deletes selected segments on Backspace key')
    it('merges adjacent segments on M key')
    it('splits segment at playhead on S key')
    it('undoes last action on Ctrl+Z')
    it('redoes action on Ctrl+Y')
    it('redoes action on Ctrl+Shift+Z')
    it('ignores shortcuts when readOnly is true')
  })

  describe('Undo/Redo', () => {
    it('undoes boundary change')
    it('undoes delete action')
    it('undoes merge action')
    it('undoes split action')
    it('redoes undone action')
    it('clears redo stack on new action')
  })
})
```

#### 1.3 Utility Functions

```typescript
// src/components/segmenter/utils/__tests__/segmentUtils.test.ts

describe('Segment Utilities', () => {
  describe('generateSegmentId', () => {
    it('generates unique IDs')
    it('IDs are stable for same input')
  })

  describe('canMergeSegments', () => {
    it('returns true for adjacent segments on same tier')
    it('returns false for non-adjacent segments')
    it('returns false for segments on different tiers')
    it('returns false for single segment')
  })

  describe('mergeSegments', () => {
    it('combines adjacent segments into one')
    it('preserves first segment label by default')
    it('spans from earliest start to latest end')
    it('throws for non-mergeable segments')
  })

  describe('splitSegment', () => {
    it('creates two segments from one')
    it('first part ends at split point')
    it('second part starts at split point')
    it('preserves original label on both')
    it('throws if split point outside segment')
  })

  describe('validateSegments', () => {
    it('detects overlapping segments')
    it('detects segments with negative duration')
    it('detects segments exceeding video duration')
    it('returns empty array for valid segments')
  })
})
```

---

### 2. Integration Tests

Integration tests verify component combinations work correctly together.

#### 2.1 Timeline + VideoPlayer Sync

```typescript
// src/components/segmenter/__tests__/TimelineVideoSync.test.tsx

describe('Timeline-Video Synchronization', () => {
  it('timeline playhead follows video currentTime')
  it('clicking timeline seeks video')
  it('dragging playhead updates video position')
  it('segment click seeks video to segment start')
  it('video play/pause reflects in timeline state')
})
```

#### 2.2 Segment Editing Flow

```typescript
// src/components/segmenter/__tests__/SegmentEditingFlow.test.tsx

describe('Segment Editing Flow', () => {
  it('load segments -> select -> resize -> save')
  it('load segments -> multi-select -> delete -> undo')
  it('load segments -> select adjacent -> merge')
  it('load segments -> select -> split at time -> verify two segments')
})
```

#### 2.3 ELAN Export Integration

```typescript
// src/components/segmenter/__tests__/ElanExport.test.tsx

describe('ELAN Export', () => {
  it('exports all tiers correctly')
  it('preserves segment timing precision')
  it('handles special characters in labels')
  it('includes media reference when video path provided')
  it('validates output against ELAN schema')
})
```

---

### 3. End-to-End Tests (Playwright)

E2E tests verify complete user workflows in a real browser.

#### 3.1 Test Scenarios

```typescript
// e2e/segmenter.spec.ts

import { test, expect } from '@playwright/test'

test.describe('Segmentation Tool', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/viewer?segments=/test/segments.json')
  })

  test('Load and display segments', async ({ page }) => {
    // Verify segments rendered
    await expect(page.locator('[data-testid="segment"]')).toHaveCount(10)

    // Verify timeline visible
    await expect(page.locator('[data-testid="timeline"]')).toBeVisible()

    // Verify tier labels displayed
    await expect(page.locator('[data-testid="tier-label"]').first()).toHaveText('Gloss')
  })

  test('Select and edit segment', async ({ page }) => {
    // Click segment to select
    const segment = page.locator('[data-testid="segment"]').first()
    await segment.click()

    // Verify selection
    await expect(segment).toHaveAttribute('data-selected', 'true')

    // Drag right edge to resize
    const rightHandle = segment.locator('[data-testid="handle-end"]')
    await rightHandle.dragTo(rightHandle, { targetPosition: { x: 50, y: 0 } })

    // Verify segment width changed
    // (specific assertion depends on implementation)
  })

  test('Delete segment with keyboard', async ({ page }) => {
    // Select segment
    await page.locator('[data-testid="segment"]').first().click()

    // Press Delete
    await page.keyboard.press('Delete')

    // Verify segment removed
    await expect(page.locator('[data-testid="segment"]')).toHaveCount(9)
  })

  test('Merge adjacent segments', async ({ page }) => {
    // Select first segment
    await page.locator('[data-testid="segment"]').first().click()

    // Ctrl+Click second segment
    await page.locator('[data-testid="segment"]').nth(1).click({
      modifiers: ['Control']
    })

    // Press M to merge
    await page.keyboard.press('m')

    // Verify merged (one less segment)
    await expect(page.locator('[data-testid="segment"]')).toHaveCount(9)
  })

  test('Undo/Redo operations', async ({ page }) => {
    const initialCount = await page.locator('[data-testid="segment"]').count()

    // Delete a segment
    await page.locator('[data-testid="segment"]').first().click()
    await page.keyboard.press('Delete')

    // Verify deleted
    await expect(page.locator('[data-testid="segment"]')).toHaveCount(initialCount - 1)

    // Undo
    await page.keyboard.press('Control+z')
    await expect(page.locator('[data-testid="segment"]')).toHaveCount(initialCount)

    // Redo
    await page.keyboard.press('Control+y')
    await expect(page.locator('[data-testid="segment"]')).toHaveCount(initialCount - 1)
  })

  test('Export to ELAN format', async ({ page }) => {
    // Click export button
    await page.locator('[data-testid="export-elan"]').click()

    // Fill output path
    await page.locator('input[name="outputPath"]').fill('/tmp/test-export.eaf')

    // Confirm export
    const downloadPromise = page.waitForEvent('download')
    await page.locator('button:has-text("Export")').click()

    // Verify download initiated
    const download = await downloadPromise
    expect(download.suggestedFilename()).toBe('test-export.eaf')
  })

  test('Keyboard navigation between segments', async ({ page }) => {
    // Select first segment
    await page.locator('[data-testid="segment"]').first().click()

    // Press Tab to move to next
    await page.keyboard.press('Tab')

    // Verify second segment focused
    await expect(page.locator('[data-testid="segment"]').nth(1)).toBeFocused()

    // Press Shift+Tab to go back
    await page.keyboard.press('Shift+Tab')

    // Verify first segment focused
    await expect(page.locator('[data-testid="segment"]').first()).toBeFocused()
  })
})
```

---

### 4. Accessibility Tests

#### 4.1 Automated Accessibility Audit

```typescript
// e2e/accessibility.spec.ts

import { test, expect } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'

test.describe('Accessibility', () => {
  test('Timeline has no critical accessibility violations', async ({ page }) => {
    await page.goto('/viewer?segments=/test/segments.json')

    const accessibilityScanResults = await new AxeBuilder({ page })
      .include('[data-testid="timeline"]')
      .analyze()

    expect(accessibilityScanResults.violations).toEqual([])
  })

  test('Segment editor is keyboard accessible', async ({ page }) => {
    await page.goto('/viewer?segments=/test/segments.json')

    // Tab through all interactive elements
    let tabCount = 0
    const maxTabs = 50

    while (tabCount < maxTabs) {
      await page.keyboard.press('Tab')
      tabCount++

      const focused = await page.evaluate(() => document.activeElement?.tagName)
      if (focused === 'BODY') break
    }

    // Should be able to reach segments
    expect(tabCount).toBeLessThan(maxTabs)
  })
})
```

#### 4.2 Manual Accessibility Checklist

| Check | Component | Status |
|-------|-----------|--------|
| **Focus visible** | All interactive elements have visible focus indicator | [ ] |
| **Focus order** | Tab order follows logical reading order | [ ] |
| **ARIA labels** | All segments have accessible names | [ ] |
| **ARIA roles** | Timeline uses appropriate landmark roles | [ ] |
| **Color contrast** | Text meets WCAG AA (4.5:1 ratio) | [ ] |
| **Non-color indicators** | Selection uses more than color alone | [ ] |
| **Keyboard operation** | All actions possible without mouse | [ ] |
| **Screen reader** | Segment changes announced | [ ] |
| **Reduced motion** | Respects prefers-reduced-motion | [ ] |
| **Touch targets** | Drag handles at least 44x44px | [ ] |

---

## Test Data Fixtures

### Sample Segments Data

```typescript
// src/test/fixtures/segments.ts

import type { EditableSegmentData } from '@/components/segmenter/types'

export const sampleSegments: EditableSegmentData[] = [
  {
    id: 'seg-1',
    start: 0.0,
    end: 1.5,
    label: 'HELLO',
    tier: 'Gloss',
    confidence: 0.95,
  },
  {
    id: 'seg-2',
    start: 1.5,
    end: 3.0,
    label: 'WORLD',
    tier: 'Gloss',
    confidence: 0.88,
  },
  {
    id: 'seg-3',
    start: 0.0,
    end: 3.0,
    label: 'Hello World',
    tier: 'Translation',
    confidence: 1.0,
  },
]

export const overlappingSegments: EditableSegmentData[] = [
  { id: 'seg-1', start: 0.0, end: 2.0, label: 'A', tier: 'Gloss' },
  { id: 'seg-2', start: 1.5, end: 3.0, label: 'B', tier: 'Gloss' }, // Overlaps!
]

export const emptySegments: EditableSegmentData[] = []

export const singleSegment: EditableSegmentData[] = [
  { id: 'seg-1', start: 0.5, end: 2.5, label: 'ONLY', tier: 'Gloss' },
]
```

### Mock API Handlers

```typescript
// src/test/mocks/handlers.ts

import { rest } from 'msw'

export const handlers = [
  rest.get('/api/segments/load', (req, res, ctx) => {
    const path = req.url.searchParams.get('path')

    if (path === '/test/segments.json') {
      return res(ctx.json({
        tiers: ['Gloss', 'Translation'],
        segments: sampleSegments,
        count: 3,
      }))
    }

    return res(ctx.status(404))
  }),

  rest.post('/api/segments/export', async (req, res, ctx) => {
    const body = await req.json()

    return res(ctx.json({
      status: 'success',
      path: body.output_path,
    }))
  }),
]
```

---

## Coverage Requirements

### Minimum Coverage Thresholds

| Metric | Target | Critical Components |
|--------|--------|---------------------|
| Line coverage | 80% | 90% for segment editing |
| Branch coverage | 75% | 85% for keyboard handlers |
| Function coverage | 85% | 95% for utilities |

### Critical Paths (100% coverage required)

1. Segment boundary validation
2. Undo/redo state management
3. ELAN export formatting
4. Keyboard shortcut handling

---

## Test Execution

### Scripts for package.json

```json
{
  "scripts": {
    "test": "vitest",
    "test:ui": "vitest --ui",
    "test:run": "vitest run",
    "test:coverage": "vitest run --coverage",
    "test:e2e": "playwright test",
    "test:e2e:ui": "playwright test --ui",
    "test:a11y": "playwright test e2e/accessibility.spec.ts"
  }
}
```

### CI Pipeline Configuration

```yaml
# .github/workflows/frontend-tests.yml
name: Frontend Tests

on:
  push:
    paths:
      - 'frontend/**'
  pull_request:
    paths:
      - 'frontend/**'

jobs:
  unit-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: '20'
          cache: 'npm'
          cache-dependency-path: frontend/package-lock.json

      - name: Install dependencies
        working-directory: frontend
        run: npm ci

      - name: Run unit tests
        working-directory: frontend
        run: npm run test:coverage

      - name: Upload coverage
        uses: codecov/codecov-action@v3
        with:
          files: frontend/coverage/coverage-final.json

  e2e-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: '20'

      - name: Install dependencies
        working-directory: frontend
        run: npm ci

      - name: Install Playwright browsers
        working-directory: frontend
        run: npx playwright install --with-deps

      - name: Run E2E tests
        working-directory: frontend
        run: npm run test:e2e

      - name: Upload test artifacts
        if: failure()
        uses: actions/upload-artifact@v3
        with:
          name: playwright-report
          path: frontend/playwright-report/
```

---

## Test Development Guidelines

### 1. Test Naming Convention

```typescript
// Pattern: describe('Component/Function') > describe('Feature/Method') > it('should...')

describe('EditableSegment', () => {
  describe('Boundary Dragging', () => {
    it('should prevent start boundary from exceeding end boundary')
    it('should call onBoundaryChange with clamped value')
  })
})
```

### 2. Arrange-Act-Assert Pattern

```typescript
it('should select segment on click', async () => {
  // Arrange
  const onSelect = vi.fn()
  const segment = { id: 'seg-1', start: 0, end: 1, tier: 'Gloss' }

  render(<EditableSegment segment={segment} onSelect={onSelect} />)

  // Act
  await userEvent.click(screen.getByRole('button'))

  // Assert
  expect(onSelect).toHaveBeenCalledWith('seg-1', false, false)
})
```

### 3. Testing Async Operations

```typescript
it('should load segments from API', async () => {
  render(<SegmentEditor path="/test/segments.json" />)

  // Wait for loading state to resolve
  await waitFor(() => {
    expect(screen.queryByText('Loading...')).not.toBeInTheDocument()
  })

  // Verify segments rendered
  expect(screen.getAllByRole('button', { name: /segment/i })).toHaveLength(3)
})
```

### 4. Testing Keyboard Interactions

```typescript
it('should delete segment on Delete key', async () => {
  const onChange = vi.fn()
  render(<SegmentEditor segments={sampleSegments} onSegmentsChange={onChange} />)

  // Select first segment
  await userEvent.click(screen.getByText('HELLO'))

  // Press Delete
  await userEvent.keyboard('{Delete}')

  // Verify callback with segment removed
  expect(onChange).toHaveBeenCalledWith(
    expect.not.arrayContaining([expect.objectContaining({ id: 'seg-1' })])
  )
})
```

---

## Appendix: Component Data-TestId Reference

| Element | data-testid | Description |
|---------|-------------|-------------|
| Timeline container | `timeline` | Main timeline wrapper |
| Overview track | `timeline-overview` | Zoomed-out full view |
| Detail track | `timeline-detail` | Zoomed-in working view |
| Segment element | `segment` | Individual segment |
| Segment start handle | `handle-start` | Left drag handle |
| Segment end handle | `handle-end` | Right drag handle |
| Playhead | `playhead` | Current time indicator |
| Tier row | `tier-row` | Single tier track |
| Tier label | `tier-label` | Tier name display |
| Time ruler | `time-ruler` | Time scale |
| Zoom in button | `zoom-in` | Increase zoom |
| Zoom out button | `zoom-out` | Decrease zoom |
| Zoom reset button | `zoom-reset` | Reset to 1x |
| Export button | `export-elan` | Export to ELAN |
| Undo button | `undo` | Undo last action |
| Redo button | `redo` | Redo action |
