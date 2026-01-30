import { useState, useEffect, useCallback, useRef } from 'react'

export interface ServerStatus {
  isServerUp: boolean
  lastChecked: Date | null
  checkNow: () => Promise<void>
}

/**
 * Hook to periodically check server availability
 *
 * Uses a resilient checking strategy:
 * - Requires multiple consecutive failures before marking server as down
 * - Uses a longer timeout (10s) to handle slow responses
 * - Automatically recovers on first successful response
 *
 * @param checkInterval - Interval in ms between health checks (default: 60000ms / 60 seconds)
 */
export function useServerStatus(checkInterval = 60000): ServerStatus {
  const [isServerUp, setIsServerUp] = useState(true)
  const [lastChecked, setLastChecked] = useState<Date | null>(null)

  // Track consecutive failures - only mark down after 2+ failures
  const consecutiveFailures = useRef(0)
  const FAILURE_THRESHOLD = 2

  const checkServer = useCallback(async () => {
    try {
      const controller = new AbortController()
      // Use 10 second timeout - servers can be slow during heavy processing
      const timeoutId = setTimeout(() => controller.abort(), 10000)

      const response = await fetch('/api/health', {
        method: 'GET',
        signal: controller.signal,
      })

      clearTimeout(timeoutId)

      if (response.ok) {
        // Success - reset failure count and mark as up
        consecutiveFailures.current = 0
        setIsServerUp(true)
      } else {
        // HTTP error - count as failure
        consecutiveFailures.current++
        if (consecutiveFailures.current >= FAILURE_THRESHOLD) {
          setIsServerUp(false)
        }
      }
    } catch {
      // Network error or timeout - count as failure
      consecutiveFailures.current++
      if (consecutiveFailures.current >= FAILURE_THRESHOLD) {
        setIsServerUp(false)
      }
    }
    setLastChecked(new Date())
  }, [])

  useEffect(() => {
    // Initial check
    checkServer()

    // Set up interval
    const interval = setInterval(checkServer, checkInterval)

    return () => clearInterval(interval)
  }, [checkInterval, checkServer])

  return { isServerUp, lastChecked, checkNow: checkServer }
}
