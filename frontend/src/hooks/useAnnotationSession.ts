import { useCallback, useEffect, useRef, useState } from 'react'
import { useAnnotationStore } from '@/stores/useAnnotationStore'
import type { AnnotationSegment, TierConfig } from '@/stores/useAnnotationStore'
import { useAppStore } from '@/stores/appStore'

const API_BASE = '/api'
const SYNC_DEBOUNCE_MS = 2000
const MAX_RETRIES = 3
const RETRY_BASE_DELAY_MS = 1000

// ============================================================================
// Types
// ============================================================================

interface SessionResponse {
  session_id: string
  segments: AnnotationSegment[]
  tiers: TierConfig[]
  source_path: string
}

interface ConflictResponse {
  has_conflict: boolean
  server_mtime?: string
  local_mtime?: string
}

interface BatchOperation {
  op: 'create' | 'update' | 'delete'
  segment?: AnnotationSegment
  id?: string
  updates?: Partial<AnnotationSegment>
}

export interface AnnotationSessionManager {
  sessionId: string | null
  isLoading: boolean
  isSaving: boolean
  error: string | null
  syncError: string | null
  hasConflict: boolean
  conflictServerMtime: string | undefined
  conflictLocalMtime: string | undefined
  createSession: (sourcePath?: string, videoPath?: string) => Promise<void>
  syncToBackend: () => void
  retrySyncNow: () => void
  saveToFile: (path?: string) => Promise<void>
  saveAsNewFile: (path: string) => Promise<void>
  checkConflict: () => Promise<boolean>
  resolveConflictOverwrite: () => Promise<void>
  resolveConflictReload: () => Promise<void>
  closeSession: () => void
}

// ============================================================================
// Helpers
// ============================================================================

async function fetchJSON<T>(
  url: string,
  options: RequestInit = {},
  timeout = 30000,
): Promise<T> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeout)

  try {
    const response = await fetch(url, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
      signal: controller.signal,
    })
    clearTimeout(timeoutId)

    if (!response.ok) {
      const body = await response.json().catch(() => ({ detail: response.statusText }))
      const err = new Error(body.detail || `API error: ${response.status}`) as Error & { status: number }
      err.status = response.status
      throw err
    }
    return response.json()
  } catch (err) {
    clearTimeout(timeoutId)
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(`Request to ${url} timed out after ${timeout}ms`)
    }
    throw err
  }
}

async function withRetry<T>(
  fn: () => Promise<T>,
  retries: number = MAX_RETRIES,
): Promise<T> {
  let lastError: unknown
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      return await fn()
    } catch (err) {
      lastError = err
      // Don't retry on 4xx client errors (except 408/429)
      const status = (err as { status?: number }).status
      if (status && status >= 400 && status < 500 && status !== 408 && status !== 429) {
        throw err
      }
      if (attempt < retries) {
        await new Promise(r => setTimeout(r, RETRY_BASE_DELAY_MS * (attempt + 1)))
      }
    }
  }
  throw lastError
}

function diffSegments(
  previous: AnnotationSegment[],
  current: AnnotationSegment[],
): BatchOperation[] {
  const ops: BatchOperation[] = []
  const prevMap = new Map(previous.map(s => [s.id, s]))
  const currMap = new Map(current.map(s => [s.id, s]))

  // Deletions: in previous but not in current
  for (const [id] of prevMap) {
    if (!currMap.has(id)) {
      ops.push({ op: 'delete', id })
    }
  }

  // Creates and updates
  for (const [id, seg] of currMap) {
    const prev = prevMap.get(id)
    if (!prev) {
      ops.push({ op: 'create', segment: seg })
    } else if (
      prev.start !== seg.start ||
      prev.end !== seg.end ||
      prev.label !== seg.label ||
      prev.tier !== seg.tier ||
      prev.confidence !== seg.confidence
    ) {
      ops.push({ op: 'update', id, updates: { start: seg.start, end: seg.end, label: seg.label, tier: seg.tier, confidence: seg.confidence } })
    }
  }

  return ops
}

// ============================================================================
// Hook
// ============================================================================

export function useAnnotationSessionManager(): AnnotationSessionManager {
  const store = useAnnotationStore()
  const [isLoading, setIsLoading] = useState(false)
  const [isSaving, setIsSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [syncError, setSyncError] = useState<string | null>(null)
  const [hasConflict, setHasConflict] = useState(false)
  const [conflictServerMtime, setConflictServerMtime] = useState<string | undefined>()
  const [conflictLocalMtime, setConflictLocalMtime] = useState<string | undefined>()

  // Refs for sync diffing
  const lastSyncedSegmentsRef = useRef<AnnotationSegment[]>([])
  const syncTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const isMountedRef = useRef(true)
  const recoveryAttemptedRef = useRef(false)

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      if (syncTimerRef.current) clearTimeout(syncTimerRef.current)
    }
  }, [])

  // beforeunload warning when dirty
  useEffect(() => {
    const isDirty = store.isDirty
    if (!isDirty) return

    const handler = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [store.isDirty])

  // Check conflict on window focus / visibility change
  const checkConflict = useCallback(async (): Promise<boolean> => {
    const sessionId = useAnnotationStore.getState().sessionId
    if (!sessionId) return false

    try {
      const result = await fetchJSON<ConflictResponse>(
        `${API_BASE}/segments/session/${sessionId}/conflict`,
      )
      if (isMountedRef.current) {
        setHasConflict(result.has_conflict)
        if (result.has_conflict) {
          setConflictServerMtime(result.server_mtime)
          setConflictLocalMtime(result.local_mtime)
        }
      }
      return result.has_conflict
    } catch {
      // Silently fail conflict checks - non-critical
      return false
    }
  }, [])

  useEffect(() => {
    const handler = () => {
      if (document.visibilityState === 'visible') {
        checkConflict()
      }
    }
    document.addEventListener('visibilitychange', handler)
    return () => document.removeEventListener('visibilitychange', handler)
  }, [checkConflict])

  // -------------------------------------------------------
  // Session recovery on mount
  // -------------------------------------------------------
  useEffect(() => {
    if (recoveryAttemptedRef.current) return
    recoveryAttemptedRef.current = true

    const state = useAnnotationStore.getState()
    // If store has a sessionId and is dirty, try to reconnect
    if (!state.sessionId || !state.isDirty) return

    const sessionId = state.sessionId
    const sourcePath = state.sourcePath
    const addNotification = useAppStore.getState().addNotification

    // Ping the backend session to check if it's alive
    fetch(`${API_BASE}/segments/session/${sessionId}/conflict`)
      .then(res => {
        if (res.ok) {
          // Session still alive on backend; snapshot current segments for diff baseline
          lastSyncedSegmentsRef.current = [...state.segments]
          addNotification('info', 'Recovered unsaved changes from previous session', {
            title: 'Session Restored',
          })
        } else if (res.status === 404 && sourcePath) {
          // Session expired; recreate and re-sync all segments
          fetchJSON<SessionResponse>(`${API_BASE}/segments/create-session`, {
            method: 'POST',
            body: JSON.stringify({ source_path: sourcePath }),
          }).then(data => {
            if (!isMountedRef.current) return
            // Update session ID in store but keep local segments (they are the truth)
            useAnnotationStore.setState({ sessionId: data.session_id })
            // Re-sync local segments to new session
            const ops = diffSegments(data.segments, state.segments)
            if (ops.length > 0) {
              fetchJSON<{ status: string }>(
                `${API_BASE}/segments/session/${data.session_id}/batch`,
                {
                  method: 'POST',
                  body: JSON.stringify({ operations: ops }),
                },
              ).then(() => {
                lastSyncedSegmentsRef.current = [...state.segments]
              }).catch(() => {
                // Will be retried on next sync
              })
            } else {
              lastSyncedSegmentsRef.current = [...data.segments]
            }
            addNotification('info', 'Recovered unsaved changes from previous session', {
              title: 'Session Recreated',
            })
          }).catch(() => {
            // Recovery failed - clear stale session
            addNotification('warning', 'Could not restore previous session. Your local changes are preserved.', {
              title: 'Session Recovery Failed',
            })
          })
        }
      })
      .catch(() => {
        // Backend unreachable - local data persisted in localStorage
      })
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  // -------------------------------------------------------
  // createSession
  // -------------------------------------------------------
  const createSession = useCallback(async (sourcePath?: string, _videoPath?: string) => {
    setIsLoading(true)
    setError(null)
    setHasConflict(false)
    setSyncError(null)

    try {
      const body: Record<string, string> = {}
      if (sourcePath) body.source_path = sourcePath

      const data = await withRetry(() =>
        fetchJSON<SessionResponse>(`${API_BASE}/segments/create-session`, {
          method: 'POST',
          body: JSON.stringify(body),
        }),
      )

      if (!isMountedRef.current) return

      // Load data into annotation store
      store.loadFromBackend(
        data.segments,
        data.tiers,
        data.session_id,
        data.source_path,
      )
      lastSyncedSegmentsRef.current = data.segments
    } catch (err) {
      if (isMountedRef.current) {
        const msg = err instanceof Error ? err.message : 'Failed to create session'
        setError(msg)
      }
    } finally {
      if (isMountedRef.current) setIsLoading(false)
    }
  }, [store])

  // -------------------------------------------------------
  // syncToBackend (debounced) with retry + persistent error
  // -------------------------------------------------------
  const doSync = useCallback(async () => {
    const state = useAnnotationStore.getState()
    if (!state.sessionId) return

    const ops = diffSegments(lastSyncedSegmentsRef.current, state.segments)
    if (ops.length === 0) return

    try {
      await withRetry(() =>
        fetchJSON<{ status: string }>(
          `${API_BASE}/segments/session/${state.sessionId}/batch`,
          {
            method: 'POST',
            body: JSON.stringify({ operations: ops }),
          },
        ),
      )
      // Update last-synced snapshot on success
      lastSyncedSegmentsRef.current = [...state.segments]
      if (isMountedRef.current) setSyncError(null)
    } catch (err) {
      if (isMountedRef.current) {
        const msg = err instanceof Error ? err.message : 'Sync failed'
        setSyncError(msg)
        // Changes remain in store for next sync attempt (optimistic UI)
      }
    }
  }, [])

  const syncToBackend = useCallback(() => {
    if (syncTimerRef.current) clearTimeout(syncTimerRef.current)
    syncTimerRef.current = setTimeout(doSync, SYNC_DEBOUNCE_MS)
  }, [doSync])

  const retrySyncNow = useCallback(() => {
    setSyncError(null)
    doSync()
  }, [doSync])

  // -------------------------------------------------------
  // Conflict resolution: overwrite disk with local
  // -------------------------------------------------------
  const resolveConflictOverwrite = useCallback(async () => {
    const state = useAnnotationStore.getState()
    if (!state.sessionId) return

    try {
      await withRetry(() =>
        fetchJSON<{ status: string }>(
          `${API_BASE}/segments/session/${state.sessionId}/save`,
          { method: 'POST' },
        ),
      )
      if (isMountedRef.current) {
        setHasConflict(false)
        store.markClean()
      }
    } catch (err) {
      if (isMountedRef.current) {
        setError(err instanceof Error ? err.message : 'Overwrite failed')
      }
    }
  }, [store])

  // -------------------------------------------------------
  // Conflict resolution: reload from disk
  // -------------------------------------------------------
  const resolveConflictReload = useCallback(async () => {
    const state = useAnnotationStore.getState()
    if (!state.sourcePath) return

    try {
      setIsLoading(true)
      // Close current session and create a fresh one
      if (state.sessionId) {
        fetch(`${API_BASE}/segments/sessions/${state.sessionId}`, {
          method: 'DELETE',
        }).catch(() => {})
      }

      const data = await withRetry(() =>
        fetchJSON<SessionResponse>(`${API_BASE}/segments/create-session`, {
          method: 'POST',
          body: JSON.stringify({ source_path: state.sourcePath }),
        }),
      )

      if (!isMountedRef.current) return

      store.loadFromBackend(data.segments, data.tiers, data.session_id, data.source_path)
      lastSyncedSegmentsRef.current = data.segments
      setHasConflict(false)
    } catch (err) {
      if (isMountedRef.current) {
        setError(err instanceof Error ? err.message : 'Reload failed')
      }
    } finally {
      if (isMountedRef.current) setIsLoading(false)
    }
  }, [store])

  // -------------------------------------------------------
  // saveToFile
  // -------------------------------------------------------
  const saveToFile = useCallback(async (path?: string) => {
    const state = useAnnotationStore.getState()
    if (!state.sessionId) {
      setError('No active session')
      return
    }

    setIsSaving(true)
    setError(null)

    try {
      // Flush any pending sync first
      if (syncTimerRef.current) {
        clearTimeout(syncTimerRef.current)
        syncTimerRef.current = null
      }
      await doSync()

      const endpoint = path
        ? `${API_BASE}/segments/session/${state.sessionId}/save-as`
        : `${API_BASE}/segments/session/${state.sessionId}/save`

      const body = path ? JSON.stringify({ path }) : undefined

      await withRetry(() =>
        fetchJSON<{ status: string }>(endpoint, {
          method: 'POST',
          ...(body ? { body } : {}),
        }),
      )

      if (isMountedRef.current) {
        store.markClean()
      }
    } catch (err) {
      if (isMountedRef.current) {
        const msg = err instanceof Error ? err.message : 'Save failed'
        setError(msg)
      }
    } finally {
      if (isMountedRef.current) setIsSaving(false)
    }
  }, [store, doSync])

  // -------------------------------------------------------
  // saveAsNewFile
  // -------------------------------------------------------
  const saveAsNewFile = useCallback(async (path: string) => {
    await saveToFile(path)
  }, [saveToFile])

  // -------------------------------------------------------
  // closeSession
  // -------------------------------------------------------
  const closeSession = useCallback(() => {
    const state = useAnnotationStore.getState()

    // Cancel pending sync
    if (syncTimerRef.current) {
      clearTimeout(syncTimerRef.current)
      syncTimerRef.current = null
    }

    // Fire-and-forget cleanup on backend
    if (state.sessionId) {
      fetch(`${API_BASE}/segments/sessions/${state.sessionId}`, {
        method: 'DELETE',
      }).catch(() => {})
    }

    store.reset()
    lastSyncedSegmentsRef.current = []
    setError(null)
    setSyncError(null)
    setHasConflict(false)
  }, [store])

  return {
    sessionId: store.sessionId,
    isLoading,
    isSaving,
    error,
    syncError,
    hasConflict,
    conflictServerMtime,
    conflictLocalMtime,
    createSession,
    syncToBackend,
    retrySyncNow,
    saveToFile,
    saveAsNewFile,
    checkConflict,
    resolveConflictOverwrite,
    resolveConflictReload,
    closeSession,
  }
}
