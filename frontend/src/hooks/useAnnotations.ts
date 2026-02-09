/**
 * useAnnotations Hook
 *
 * React Query hook for loading ELAN annotation data via the
 * GET /api/segments/load endpoint. Returns tier names, segments,
 * metadata, and count.
 *
 * Supports optional tier filtering via the `tiers` query parameter
 * (comma-separated). When no tiers are specified, all tiers are loaded.
 *
 * staleTime: 5 minutes -- ELAN files rarely change during a session.
 */

import { useQuery } from '@tanstack/react-query'
import type { Segment } from '@/types'

// ============================================================================
// Types
// ============================================================================

export interface AnnotationData {
  /** All available tier names in the ELAN file */
  tiers: string[]
  /** Loaded segments (may be filtered by selectedTiers) */
  segments: Segment[]
  /** ELAN file metadata */
  metadata: Record<string, unknown>
  /** Total number of loaded segments */
  count: number
}

// ============================================================================
// Query Keys
// ============================================================================

export const ANNOTATION_QUERY_KEYS = {
  annotations: (path: string, tiers?: string) =>
    ['annotations', path, tiers ?? 'all'] as const,
} as const

// ============================================================================
// Hook
// ============================================================================

/**
 * Load ELAN annotations for the given file path.
 *
 * @param elanPath - Absolute path to the .eaf file (or undefined to disable)
 * @param selectedTiers - Optional array of tier names to filter by
 * @param enabled - Whether the query should run (default: true)
 * @returns React Query result with AnnotationData
 */
export function useAnnotations(
  elanPath: string | undefined,
  selectedTiers?: string[],
  enabled = true
) {
  const tiersParam = selectedTiers?.length ? selectedTiers.join(',') : undefined

  return useQuery<AnnotationData>({
    queryKey: elanPath
      ? ANNOTATION_QUERY_KEYS.annotations(elanPath, tiersParam)
      : ['annotations', 'none'],
    queryFn: async () => {
      if (!elanPath) throw new Error('ELAN path is required')

      const params = new URLSearchParams({ path: elanPath })
      if (tiersParam) {
        params.set('tiers', tiersParam)
      }

      const response = await fetch(`/api/segments/load?${params}`)
      if (!response.ok) {
        const error = await response.json().catch(() => ({ detail: response.statusText }))
        throw new Error(error.detail || `Failed to load annotations: ${response.status}`)
      }

      const data = await response.json()

      // Normalize segments to match the Segment type (camelCase)
      const segments: Segment[] = (data.segments || []).map(
        (s: { start: number; end: number; label?: string; confidence?: number; tier: string }) => ({
          start: s.start,
          end: s.end,
          label: s.label,
          confidence: s.confidence,
          tier: s.tier,
        })
      )

      return {
        tiers: data.tiers || [],
        segments,
        metadata: data.metadata || {},
        count: data.count ?? segments.length,
      }
    },
    enabled: enabled && !!elanPath,
    staleTime: 5 * 60 * 1000, // 5 minutes
  })
}
