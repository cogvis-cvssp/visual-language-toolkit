import { useCallback, useRef, useEffect } from 'react'

// ============================================================================
// Types
// ============================================================================

type AnnouncePriority = 'polite' | 'assertive'

interface AnnounceOptions {
  priority?: AnnouncePriority
}

// ============================================================================
// Singleton aria-live region management
// ============================================================================

let politeRegion: HTMLDivElement | null = null
let assertiveRegion: HTMLDivElement | null = null

function getOrCreateRegion(priority: AnnouncePriority): HTMLDivElement {
  const existing = priority === 'assertive' ? assertiveRegion : politeRegion

  if (existing && document.body.contains(existing)) {
    return existing
  }

  const el = document.createElement('div')
  el.setAttribute('role', 'status')
  el.setAttribute('aria-live', priority)
  el.setAttribute('aria-atomic', 'true')
  el.className = 'sr-only'
  el.style.cssText =
    'position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0'
  document.body.appendChild(el)

  if (priority === 'assertive') {
    assertiveRegion = el
  } else {
    politeRegion = el
  }

  return el
}

// ============================================================================
// Hook
// ============================================================================

/**
 * Screen reader announcement hook.
 *
 * Returns an `announce(message, options?)` function that pushes text into
 * a hidden aria-live region so screen readers pick it up.
 *
 * @example
 * const announce = useAnnounce()
 * announce('Segment created')
 * announce('Unsaved changes will be lost', { priority: 'assertive' })
 */
export function useAnnounce() {
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const announce = useCallback((message: string, options?: AnnounceOptions) => {
    const priority = options?.priority ?? 'polite'
    const region = getOrCreateRegion(priority)

    // Clear then set after a micro-delay so the screen reader re-announces
    region.textContent = ''
    if (timeoutRef.current) clearTimeout(timeoutRef.current)

    timeoutRef.current = setTimeout(() => {
      region.textContent = message
    }, 50)
  }, [])

  // Cleanup timeout on unmount
  useEffect(() => {
    return () => {
      if (timeoutRef.current) clearTimeout(timeoutRef.current)
    }
  }, [])

  return announce
}
