import { useCallback, useEffect, useRef } from 'react'

/**
 * Custom hook for attaching event listeners with proper cleanup.
 * Uses a ref to store the handler to avoid recreating the listener
 * when the handler changes.
 *
 * @param eventType - The event type to listen for
 * @param handler - The event handler function
 * @param element - The target element (defaults to window)
 * @param options - Event listener options
 */
export function useEventListener<K extends keyof WindowEventMap>(
  eventType: K,
  handler: (event: WindowEventMap[K]) => void,
  element?: Window | null,
  options?: boolean | AddEventListenerOptions
): void

export function useEventListener<K extends keyof HTMLElementEventMap>(
  eventType: K,
  handler: (event: HTMLElementEventMap[K]) => void,
  element: HTMLElement | null,
  options?: boolean | AddEventListenerOptions
): void

export function useEventListener<K extends keyof DocumentEventMap>(
  eventType: K,
  handler: (event: DocumentEventMap[K]) => void,
  element: Document | null,
  options?: boolean | AddEventListenerOptions
): void

export function useEventListener(
  eventType: string,
  handler: (event: Event) => void,
  element: Window | Document | HTMLElement | null = typeof window !== 'undefined' ? window : null,
  options?: boolean | AddEventListenerOptions
): void {
  // Use a ref to store the latest handler
  const savedHandler = useRef(handler)

  // Update ref when handler changes
  useEffect(() => {
    savedHandler.current = handler
  }, [handler])

  useEffect(() => {
    // Make sure element is available
    if (!element) return

    // Create event listener that calls handler function stored in ref
    const eventListener = (event: Event) => savedHandler.current(event)

    element.addEventListener(eventType, eventListener, options)

    // Cleanup
    return () => {
      element.removeEventListener(eventType, eventListener, options)
    }
  }, [eventType, element, options])
}

/**
 * Hook for keyboard shortcuts with proper cleanup
 */
export function useKeyboardShortcut(
  key: string,
  callback: () => void,
  options: {
    ctrl?: boolean
    shift?: boolean
    alt?: boolean
    meta?: boolean
    preventDefault?: boolean
  } = {}
): void {
  const { ctrl, shift, alt, meta, preventDefault = true } = options

  const handler = useCallback(
    (event: KeyboardEvent) => {
      // Check if the event target is an input or textarea
      const target = event.target as HTMLElement
      const isInputElement =
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.isContentEditable

      // Don't trigger shortcuts when typing in inputs
      if (isInputElement) return

      // Check modifiers
      if (ctrl !== undefined && event.ctrlKey !== ctrl) return
      if (shift !== undefined && event.shiftKey !== shift) return
      if (alt !== undefined && event.altKey !== alt) return
      if (meta !== undefined && event.metaKey !== meta) return

      // Check key
      if (event.key.toLowerCase() !== key.toLowerCase()) return

      // Prevent default if specified
      if (preventDefault) {
        event.preventDefault()
      }

      callback()
    },
    [key, ctrl, shift, alt, meta, preventDefault, callback]
  )

  useEventListener('keydown', handler)
}

export default useEventListener
