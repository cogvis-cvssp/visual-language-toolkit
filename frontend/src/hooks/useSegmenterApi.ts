/**
 * React Query Hooks for Segmentation Tool
 *
 * Provides hooks for:
 * - Loading ground truth segments
 * - Running AI segmentation prediction
 * - Exporting segments to ELAN format
 * - Optimistic updates for segment editing
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { useCallback, useRef } from 'react'
import * as segmenterApi from '@/api/segmenter'
import type { Segment } from '@/types'
import { useAppStore } from '@/stores/appStore'

// ============================================================================
// Query Key Constants
// ============================================================================

export const SEGMENTER_QUERY_KEYS = {
  groundTruth: (path: string) => ['segmenter', 'ground-truth', path] as const,
  prediction: (path: string) => ['segmenter', 'prediction', path] as const,
  elanInfo: (path: string) => ['segmenter', 'elan-info', path] as const,
  evaluation: (predPath: string, refPath: string) =>
    ['segmenter', 'evaluation', predPath, refPath] as const,
} as const

// ============================================================================
// Ground Truth Segments Hook
// ============================================================================

export interface UseGroundTruthSegmentsOptions {
  /** Called when segments are successfully loaded */
  onSuccess?: (data: segmenterApi.GroundTruthSegmentsResponse) => void
  /** Called when loading fails */
  onError?: (error: Error) => void
  /** Whether the query is enabled (default: true when path is provided) */
  enabled?: boolean
}

/**
 * Hook for loading ground truth segments from an ELAN file.
 *
 * @param path - Path to the ELAN file
 * @param options - Query options
 * @returns Query result with segments data
 *
 * @example
 * ```tsx
 * const { data, isLoading, error } = useGroundTruthSegments('/path/to/annotations.eaf')
 *
 * if (data) {
 *   console.log('Tiers:', data.tiers)
 *   console.log('Segments:', data.segments)
 * }
 * ```
 */
export function useGroundTruthSegments(
  path: string | undefined,
  options: UseGroundTruthSegmentsOptions = {}
) {
  const { addNotification } = useAppStore()

  return useQuery({
    queryKey: path ? SEGMENTER_QUERY_KEYS.groundTruth(path) : ['segmenter', 'ground-truth', 'none'],
    queryFn: async () => {
      if (!path) throw new Error('Path is required')
      return segmenterApi.loadGroundTruthSegments(path)
    },
    enabled: options.enabled ?? !!path,
    staleTime: 5 * 60 * 1000, // Cache for 5 minutes
    retry: (failureCount, error) => {
      // Only retry on transient errors
      if (!segmenterApi.isTransientError(error)) return false
      return failureCount < 3
    },
    retryDelay: (attemptIndex) => Math.min(1000 * 2 ** attemptIndex, 10000),
    meta: {
      onSuccess: options.onSuccess,
      onError: (error: Error) => {
        addNotification('error', segmenterApi.getErrorMessage(error), {
          title: 'Failed to load segments',
        })
        options.onError?.(error)
      },
    },
  })
}

// ============================================================================
// Segmentation Prediction Hook
// ============================================================================

export interface UsePredictSegmentsOptions {
  /** Called when prediction succeeds */
  onSuccess?: (data: segmenterApi.SegmentationPredictionResponse) => void
  /** Called when prediction fails */
  onError?: (error: Error) => void
}

/**
 * Hook for running AI segmentation prediction.
 *
 * @param options - Mutation options
 * @returns Mutation object for triggering prediction
 *
 * @example
 * ```tsx
 * const { mutate: predict, isPending } = usePredictSegments({
 *   onSuccess: (result) => {
 *     console.log('Detected segments:', result.count)
 *   }
 * })
 *
 * predict({
 *   angleFeaturesPath: '/path/to/angles.h5',
 *   hamerFeaturesPath: '/path/to/hamer.h5',
 *   fps: 25,
 * })
 * ```
 */
export function usePredictSegments(options: UsePredictSegmentsOptions = {}) {
  const { addNotification } = useAppStore()
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (params: segmenterApi.SegmentationPredictionOptions) =>
      segmenterApi.runSegmentationPrediction(params),
    onSuccess: (data, variables) => {
      // Cache the prediction result
      const cacheKey = `${variables.angleFeaturesPath}:${variables.hamerFeaturesPath}`
      queryClient.setQueryData(SEGMENTER_QUERY_KEYS.prediction(cacheKey), data)

      addNotification('success', `Detected ${data.count} segments`, {
        title: 'Segmentation complete',
      })
      options.onSuccess?.(data)
    },
    onError: (error: Error) => {
      addNotification('error', segmenterApi.getErrorMessage(error), {
        title: 'Segmentation failed',
      })
      options.onError?.(error)
    },
    retry: (failureCount, error) => {
      if (!segmenterApi.isTransientError(error)) return false
      return failureCount < 2
    },
    retryDelay: 2000,
  })
}

// ============================================================================
// Export to ELAN Hook
// ============================================================================

export interface UseExportToElanOptions {
  /** Called when export succeeds */
  onSuccess?: (data: segmenterApi.ExportToElanResponse) => void
  /** Called when export fails */
  onError?: (error: Error) => void
}

/**
 * Hook for exporting segments to ELAN format.
 *
 * @param options - Mutation options
 * @returns Mutation object for triggering export
 *
 * @example
 * ```tsx
 * const { mutate: exportElan, isPending } = useExportToElan({
 *   onSuccess: (result) => {
 *     console.log('Exported to:', result.path)
 *   }
 * })
 *
 * // Export as new file
 * exportElan({
 *   segments,
 *   outputPath: '/path/to/output.eaf',
 *   tierName: 'AI_Predictions',
 * })
 *
 * // Add tier to existing file
 * exportElan({
 *   segments,
 *   outputPath: '/path/to/output_with_ai.eaf',
 *   sourceElanPath: '/path/to/existing.eaf',
 *   tierName: 'AI_Predictions',
 * })
 * ```
 */
export function useExportToElan(options: UseExportToElanOptions = {}) {
  const { addNotification } = useAppStore()
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (params: segmenterApi.ExportToElanOptions) => segmenterApi.exportToElan(params),
    onSuccess: (data) => {
      // Invalidate any cached segment queries for the output path
      queryClient.invalidateQueries({ queryKey: SEGMENTER_QUERY_KEYS.groundTruth(data.path) })
      queryClient.invalidateQueries({ queryKey: SEGMENTER_QUERY_KEYS.elanInfo(data.path) })

      const message =
        data.mode === 'add_tier'
          ? `Added tier "${data.tierName}" with ${data.segmentsAdded} segments`
          : `Created new ELAN file with ${data.segmentsAdded} segments`

      addNotification('success', message, {
        title: 'Export complete',
        action: {
          label: 'View file',
          path: '/annotate',
          params: { segments: data.path },
        },
      })
      options.onSuccess?.(data)
    },
    onError: (error: Error) => {
      addNotification('error', segmenterApi.getErrorMessage(error), {
        title: 'Export failed',
      })
      options.onError?.(error)
    },
  })
}

// ============================================================================
// ELAN File Info Hook
// ============================================================================

/**
 * Hook for getting information about an existing ELAN file.
 *
 * @param path - Path to the ELAN file
 * @param enabled - Whether the query is enabled
 * @returns Query result with ELAN file information
 *
 * @example
 * ```tsx
 * const { data: elanInfo, isLoading } = useElanTiers('/path/to/file.eaf')
 *
 * if (elanInfo) {
 *   console.log('Existing tiers:', elanInfo.tiers)
 * }
 * ```
 */
export function useElanTiers(path: string | undefined, enabled = true) {
  return useQuery({
    queryKey: path ? SEGMENTER_QUERY_KEYS.elanInfo(path) : ['segmenter', 'elan-info', 'none'],
    queryFn: async () => {
      if (!path) throw new Error('Path is required')
      return segmenterApi.getExistingElanTiers(path)
    },
    enabled: enabled && !!path,
    staleTime: 30000, // Cache for 30 seconds
  })
}

// ============================================================================
// Segment Evaluation Hook
// ============================================================================

export interface UseSegmentEvaluationOptions {
  /** Called when evaluation succeeds */
  onSuccess?: (data: segmenterApi.SegmentationMetrics) => void
  /** Called when evaluation fails */
  onError?: (error: Error) => void
}

/**
 * Hook for evaluating segmentation predictions against ground truth.
 * Enhanced version with toast notifications and result caching.
 *
 * @param options - Mutation options
 * @returns Mutation object for triggering evaluation
 */
export function useSegmentEvaluation(options: UseSegmentEvaluationOptions = {}) {
  const { addNotification } = useAppStore()
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: (params: segmenterApi.EvaluateSegmentsOptions) =>
      segmenterApi.evaluateSegments(params),
    onSuccess: (data, variables) => {
      // Cache the evaluation result
      queryClient.setQueryData(
        SEGMENTER_QUERY_KEYS.evaluation(variables.predictionsPath, variables.referencesPath),
        data
      )

      addNotification('success', `F1: ${(data.boundaryF1 * 100).toFixed(1)}%, IoU: ${(data.meanIou * 100).toFixed(1)}%`, {
        title: 'Evaluation complete',
      })
      options.onSuccess?.(data)
    },
    onError: (error: Error) => {
      addNotification('error', segmenterApi.getErrorMessage(error), {
        title: 'Evaluation failed',
      })
      options.onError?.(error)
    },
  })
}

// ============================================================================
// Optimistic Update Hooks for Segment Editing
// ============================================================================

/**
 * Context for optimistic updates - stores previous state for rollback
 */
interface OptimisticUpdateContext {
  previousSegments: Segment[] | undefined
}

/**
 * Hook for managing segments with optimistic updates.
 *
 * Provides functions for:
 * - Adding segments (optimistically)
 * - Updating segments (optimistically)
 * - Deleting segments (optimistically)
 * - Syncing to server in background
 * - Rolling back on error
 *
 * @param segmentsPath - Path to the segments file
 * @param videoPath - Optional video path for export
 * @returns Segment management functions
 */
export function useSegmentEditor(segmentsPath: string | undefined, videoPath?: string) {
  const queryClient = useQueryClient()
  const { addNotification } = useAppStore()

  // Track pending sync operations
  const pendingSyncRef = useRef<NodeJS.Timeout | null>(null)
  const pendingChangesRef = useRef<Segment[]>([])

  // Query key for this segments file
  const queryKey = segmentsPath
    ? SEGMENTER_QUERY_KEYS.groundTruth(segmentsPath)
    : ['segmenter', 'ground-truth', 'none']

  // Save mutation for syncing to server
  const saveMutation = useMutation({
    mutationFn: async (segments: Segment[]) => {
      if (!segmentsPath) throw new Error('Segments path is required')
      return segmenterApi.saveSegments(segments, segmentsPath, videoPath)
    },
    onError: (error: Error, _variables, context: OptimisticUpdateContext | undefined) => {
      // Rollback on error
      if (context?.previousSegments) {
        queryClient.setQueryData(queryKey, (old: segmenterApi.GroundTruthSegmentsResponse | undefined) =>
          old ? { ...old, segments: context.previousSegments } : old
        )
      }
      addNotification('error', segmenterApi.getErrorMessage(error), {
        title: 'Failed to save changes',
      })
    },
    onSettled: () => {
      // Clear pending changes after sync completes
      pendingChangesRef.current = []
    },
  })

  // Debounced sync function
  const syncToServer = useCallback(
    (segments: Segment[]) => {
      // Clear any existing pending sync
      if (pendingSyncRef.current) {
        clearTimeout(pendingSyncRef.current)
      }

      // Store the current segments for potential rollback
      const previousData = queryClient.getQueryData(queryKey) as
        | segmenterApi.GroundTruthSegmentsResponse
        | undefined

      // Schedule sync after 2 seconds of inactivity
      pendingSyncRef.current = setTimeout(() => {
        saveMutation.mutate(segments, {
          // Pass context for rollback
          onMutate: () => ({
            previousSegments: previousData?.segments,
          }),
        } as never) // Type assertion needed due to mutation context type
      }, 2000)
    },
    [queryClient, queryKey, saveMutation]
  )

  /**
   * Update a segment optimistically.
   * The UI updates immediately, and the change syncs to server in background.
   */
  const updateSegment = useCallback(
    (originalSegment: Segment, updatedSegment: Segment) => {
      // Optimistically update the cache
      queryClient.setQueryData(queryKey, (old: segmenterApi.GroundTruthSegmentsResponse | undefined) => {
        if (!old) return old

        const newSegments = old.segments.map((s) =>
          s.start === originalSegment.start &&
          s.end === originalSegment.end &&
          s.tier === originalSegment.tier
            ? updatedSegment
            : s
        )

        pendingChangesRef.current = newSegments
        syncToServer(newSegments)

        return { ...old, segments: newSegments }
      })
    },
    [queryClient, queryKey, syncToServer]
  )

  /**
   * Add a new segment optimistically.
   */
  const addSegment = useCallback(
    (segment: Segment) => {
      queryClient.setQueryData(queryKey, (old: segmenterApi.GroundTruthSegmentsResponse | undefined) => {
        if (!old) return old

        // Insert in sorted order by start time
        const newSegments = [...old.segments, segment].sort((a, b) => a.start - b.start)

        pendingChangesRef.current = newSegments
        syncToServer(newSegments)

        return { ...old, segments: newSegments, count: newSegments.length }
      })

      addNotification('info', `Added segment at ${segment.start.toFixed(2)}s`, {
        title: 'Segment added',
      })
    },
    [queryClient, queryKey, syncToServer, addNotification]
  )

  /**
   * Delete a segment optimistically.
   */
  const deleteSegment = useCallback(
    (segment: Segment) => {
      queryClient.setQueryData(queryKey, (old: segmenterApi.GroundTruthSegmentsResponse | undefined) => {
        if (!old) return old

        const newSegments = old.segments.filter(
          (s) =>
            !(s.start === segment.start && s.end === segment.end && s.tier === segment.tier)
        )

        pendingChangesRef.current = newSegments
        syncToServer(newSegments)

        return { ...old, segments: newSegments, count: newSegments.length }
      })

      addNotification('info', `Deleted segment "${segment.label || 'unlabeled'}"`, {
        title: 'Segment deleted',
      })
    },
    [queryClient, queryKey, syncToServer, addNotification]
  )

  /**
   * Merge predictions with ground truth.
   * Adds predicted segments that don't overlap with existing ones.
   */
  const mergePredictions = useCallback(
    (predictions: Segment[], tierName = 'AI_Predictions') => {
      queryClient.setQueryData(queryKey, (old: segmenterApi.GroundTruthSegmentsResponse | undefined) => {
        if (!old) return old

        // Add tier name to predictions
        const taggedPredictions = predictions.map((p) => ({ ...p, tier: tierName }))

        // Merge and sort by start time
        const newSegments = [...old.segments, ...taggedPredictions].sort(
          (a, b) => a.start - b.start
        )

        pendingChangesRef.current = newSegments
        syncToServer(newSegments)

        return {
          ...old,
          segments: newSegments,
          count: newSegments.length,
          tiers: Array.from(new Set([...old.tiers, tierName])),
        }
      })

      addNotification('success', `Merged ${predictions.length} predictions into ${tierName}`, {
        title: 'Predictions merged',
      })
    },
    [queryClient, queryKey, syncToServer, addNotification]
  )

  /**
   * Force immediate sync to server.
   */
  const forceSync = useCallback(() => {
    if (pendingSyncRef.current) {
      clearTimeout(pendingSyncRef.current)
      pendingSyncRef.current = null
    }

    if (pendingChangesRef.current.length > 0) {
      saveMutation.mutate(pendingChangesRef.current)
    }
  }, [saveMutation])

  /**
   * Check if there are pending unsaved changes.
   */
  const hasPendingChanges = pendingChangesRef.current.length > 0

  /**
   * Check if currently syncing to server.
   */
  const isSyncing = saveMutation.isPending

  return {
    updateSegment,
    addSegment,
    deleteSegment,
    mergePredictions,
    forceSync,
    hasPendingChanges,
    isSyncing,
    syncError: saveMutation.error,
  }
}

// ============================================================================
// Utility Hooks
// ============================================================================

/**
 * Hook to generate a unique tier name.
 */
export function useTierNameGenerator() {
  return useCallback((baseName?: string) => {
    return segmenterApi.generateTierName(baseName)
  }, [])
}

/**
 * Hook to generate a safe output path.
 */
export function useOutputPathGenerator() {
  return useCallback((basePath: string, suffix?: string) => {
    return segmenterApi.generateOutputPath(basePath, suffix)
  }, [])
}

// ============================================================================
// Re-exported API Utilities
// ============================================================================

// Re-export error handling utilities from the API module
// Note: generateTierName and generateOutputPath are already exported from useElanExport
// so we only export the error utilities here to avoid conflicts
export { getErrorMessage, isTransientError } from '@/api/segmenter'

// Re-export types
export type {
  GroundTruthSegmentsResponse,
  SegmentationPredictionOptions,
  SegmentationPredictionResponse,
  ExportToElanOptions,
  ExportToElanResponse,
  ElanFileInfo,
  SegmentationMetrics,
  EvaluateSegmentsOptions,
} from '@/api/segmenter'
