/**
 * Test Setup Configuration
 *
 * This file runs before all tests and sets up the testing environment.
 * It includes:
 * - DOM testing library matchers
 * - Mock implementations for browser APIs
 * - Global test utilities
 *
 * Install dependencies:
 * npm install -D vitest @testing-library/react @testing-library/jest-dom @testing-library/user-event jsdom
 */

import '@testing-library/jest-dom'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

// Cleanup after each test to prevent test pollution
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

// ============================================================================
// Browser API Mocks
// ============================================================================

/**
 * Mock window.matchMedia for responsive design testing
 */
Object.defineProperty(window, 'matchMedia', {
  writable: true,
  value: vi.fn().mockImplementation((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: vi.fn(), // Deprecated but still used
    removeListener: vi.fn(), // Deprecated but still used
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })),
})

/**
 * Mock ResizeObserver for components that observe element dimensions
 */
const MockResizeObserver = vi.fn().mockImplementation(() => ({
  observe: vi.fn(),
  unobserve: vi.fn(),
  disconnect: vi.fn(),
}))

global.ResizeObserver = MockResizeObserver

/**
 * Mock IntersectionObserver for lazy loading and visibility detection
 */
const MockIntersectionObserver = vi.fn().mockImplementation(() => ({
  observe: vi.fn(),
  unobserve: vi.fn(),
  disconnect: vi.fn(),
  root: null,
  rootMargin: '',
  thresholds: [],
}))

global.IntersectionObserver = MockIntersectionObserver

/**
 * Mock requestAnimationFrame for animation testing
 */
global.requestAnimationFrame = vi.fn((callback: FrameRequestCallback) => {
  return setTimeout(() => callback(performance.now()), 0) as unknown as number
})

global.cancelAnimationFrame = vi.fn((id: number) => {
  clearTimeout(id)
})

/**
 * Mock performance.now for timing tests
 */
const mockPerformanceNow = vi.fn(() => Date.now())
Object.defineProperty(performance, 'now', {
  writable: true,
  value: mockPerformanceNow,
})

/**
 * Mock URL.createObjectURL and URL.revokeObjectURL for file handling
 */
global.URL.createObjectURL = vi.fn(() => 'blob:mock-url')
global.URL.revokeObjectURL = vi.fn()

/**
 * Mock HTMLMediaElement for video/audio testing
 */
Object.defineProperty(HTMLMediaElement.prototype, 'play', {
  writable: true,
  value: vi.fn().mockResolvedValue(undefined),
})

Object.defineProperty(HTMLMediaElement.prototype, 'pause', {
  writable: true,
  value: vi.fn(),
})

Object.defineProperty(HTMLMediaElement.prototype, 'load', {
  writable: true,
  value: vi.fn(),
})

// ============================================================================
// Console Filtering
// ============================================================================

/**
 * Filter out known console warnings/errors from tests
 * Add patterns for expected warnings that shouldn't fail tests
 */
const originalConsoleError = console.error
console.error = (...args: unknown[]) => {
  const message = args[0]?.toString() || ''

  // Filter out React 18 strict mode warnings
  if (message.includes('ReactDOM.render is no longer supported')) {
    return
  }

  // Filter out expected act() warnings during async operations
  if (message.includes('inside a test was not wrapped in act')) {
    return
  }

  originalConsoleError(...args)
}

const originalConsoleWarn = console.warn
console.warn = (...args: unknown[]) => {
  const message = args[0]?.toString() || ''

  // Filter out known deprecation warnings
  if (message.includes('componentWillMount')) {
    return
  }

  originalConsoleWarn(...args)
}

// ============================================================================
// Custom Matchers (optional, can extend jest-dom)
// ============================================================================

/**
 * Example custom matcher for segment testing
 */
expect.extend({
  toHaveSegmentPosition(
    element: HTMLElement,
    expected: { left: string; width: string }
  ) {
    const style = window.getComputedStyle(element)
    const pass =
      style.left === expected.left && style.width === expected.width

    return {
      pass,
      message: () =>
        pass
          ? `Expected element not to have position left: ${expected.left}, width: ${expected.width}`
          : `Expected element to have position left: ${expected.left}, width: ${expected.width}, but got left: ${style.left}, width: ${style.width}`,
    }
  },
})

// Extend vitest types for custom matchers
declare module 'vitest' {
  interface Assertion {
    toHaveSegmentPosition(expected: { left: string; width: string }): void
  }
}

// ============================================================================
// Global Test Utilities
// ============================================================================

/**
 * Helper to wait for all pending promises to resolve
 */
export const flushPromises = () => new Promise(resolve => setTimeout(resolve, 0))

/**
 * Helper to advance timers and flush promises
 */
export const advanceTimersAndFlush = async (ms: number) => {
  vi.advanceTimersByTime(ms)
  await flushPromises()
}

/**
 * Create a mock DragEvent for testing drag operations
 */
export const createMockDragEvent = (
  type: string,
  options: {
    clientX?: number
    clientY?: number
    dataTransfer?: Partial<DataTransfer>
  } = {}
): MouseEvent => {
  const event = new MouseEvent(type, {
    bubbles: true,
    cancelable: true,
    clientX: options.clientX || 0,
    clientY: options.clientY || 0,
  })

  return event
}

/**
 * Helper to mock element getBoundingClientRect
 */
export const mockBoundingClientRect = (
  element: HTMLElement,
  rect: Partial<DOMRect>
) => {
  const fullRect: DOMRect = {
    x: 0,
    y: 0,
    width: 100,
    height: 100,
    top: 0,
    right: 100,
    bottom: 100,
    left: 0,
    toJSON: () => ({}),
    ...rect,
  }

  vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(fullRect)
}
