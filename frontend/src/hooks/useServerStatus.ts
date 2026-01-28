import { useState, useEffect, useCallback } from 'react'

export interface ServerStatus {
  isServerUp: boolean
  lastChecked: Date | null
  checkNow: () => Promise<void>
}

/**
 * Hook to periodically check server availability
 * @param checkInterval - Interval in ms between health checks (default: 30000ms / 30 seconds)
 */
export function useServerStatus(checkInterval = 30000): ServerStatus {
  const [isServerUp, setIsServerUp] = useState(true)
  const [lastChecked, setLastChecked] = useState<Date | null>(null)

  const checkServer = useCallback(async () => {
    try {
      const controller = new AbortController()
      const timeoutId = setTimeout(() => controller.abort(), 5000)

      const response = await fetch('/api/health', {
        method: 'GET',
        signal: controller.signal,
      })

      clearTimeout(timeoutId)
      setIsServerUp(response.ok)
    } catch {
      setIsServerUp(false)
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
