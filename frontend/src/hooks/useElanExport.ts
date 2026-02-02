import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import * as api from '@/api'
import type { Segment } from '@/types'

/**
 * Options for the ELAN export operation
 */
export interface ElanExportOptions {
  /** Segments to export */
  segments: Segment[]
  /** Output path for the .eaf file */
  outputPath: string
  /** If provided, adds segments as new tier to copy of this file */
  sourceElanPath?: string
  /** Name for the tier (default: "AI_Segmentation") */
  tierName?: string
  /** Video path to link in the ELAN file (for new files) */
  videoPath?: string
}

/**
 * Result from the export operation
 */
export interface ElanExportResult {
  status: string
  path: string
  tierName: string
  mode: 'new_file' | 'add_tier'
  sourceTiers: string[]
  segmentsAdded: number
}

/**
 * Hook for exporting segments to ELAN format with tier support.
 *
 * Supports two modes:
 * 1. Create new ELAN file with segments
 * 2. Add segments as new tier to copy of existing ELAN file
 *
 * @example
 * ```tsx
 * const { mutate: exportToElan, isPending } = useElanExport({
 *   onSuccess: (result) => {
 *     console.log(`Exported to ${result.path}`)
 *   }
 * })
 *
 * // Export to new file
 * exportToElan({
 *   segments,
 *   outputPath: '/path/to/output.eaf',
 *   tierName: 'AI_Segmentation_20240101'
 * })
 *
 * // Add tier to existing file
 * exportToElan({
 *   segments,
 *   outputPath: '/path/to/output_with_ai.eaf',
 *   sourceElanPath: '/path/to/existing.eaf',
 *   tierName: 'AI_Segmentation'
 * })
 * ```
 */
export function useElanExport(options?: {
  onSuccess?: (result: ElanExportResult) => void
  onError?: (error: Error) => void
}) {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async (exportOptions: ElanExportOptions): Promise<ElanExportResult> => {
      const response = await api.exportToElan({
        segments: exportOptions.segments,
        outputPath: exportOptions.outputPath,
        sourceElanPath: exportOptions.sourceElanPath,
        tierName: exportOptions.tierName,
        videoPath: exportOptions.videoPath,
      })

      return {
        status: response.status,
        path: response.path,
        tierName: response.tier_name,
        mode: response.mode,
        sourceTiers: response.source_tiers,
        segmentsAdded: response.segments_added,
      }
    },
    onSuccess: (result) => {
      // Invalidate any cached segments queries for the output path
      queryClient.invalidateQueries({ queryKey: ['segments', result.path] })
      options?.onSuccess?.(result)
    },
    onError: (error: Error) => {
      options?.onError?.(error)
    },
  })
}

/**
 * Hook to get information about an existing ELAN file.
 * Useful for previewing tiers before adding a new one.
 *
 * @example
 * ```tsx
 * const { data: elanInfo, isLoading } = useElanFileInfo('/path/to/file.eaf')
 *
 * if (elanInfo) {
 *   console.log('Existing tiers:', elanInfo.tiers)
 * }
 * ```
 */
export function useElanFileInfo(path: string | undefined, enabled = true) {
  return useQuery({
    queryKey: ['elan-info', path],
    queryFn: () => api.getElanInfo(path!),
    enabled: enabled && !!path,
    staleTime: 30000, // Cache for 30 seconds
  })
}

/**
 * Generate a unique tier name with timestamp.
 *
 * @param baseName - Base name for the tier (default: "AI_Segmentation")
 * @returns Tier name with timestamp suffix
 *
 * @example
 * generateTierName() // "AI_Segmentation_20240101_143052"
 * generateTierName("Predictions") // "Predictions_20240101_143052"
 */
export function generateTierName(baseName = 'AI_Segmentation'): string {
  const now = new Date()
  const timestamp = now
    .toISOString()
    .replace(/[-:]/g, '')
    .replace('T', '_')
    .slice(0, 15)
  return `${baseName}_${timestamp}`
}

/**
 * Generate a safe output path that won't overwrite existing files.
 *
 * @param basePath - Original file path
 * @param suffix - Suffix to add before extension (default: "_with_ai")
 * @returns New path with suffix added
 *
 * @example
 * generateOutputPath('/path/to/annotations.eaf') // "/path/to/annotations_with_ai.eaf"
 * generateOutputPath('/path/to/annotations.eaf', '_predictions') // "/path/to/annotations_predictions.eaf"
 */
export function generateOutputPath(basePath: string, suffix = '_with_ai'): string {
  const lastDot = basePath.lastIndexOf('.')
  if (lastDot === -1) {
    return `${basePath}${suffix}.eaf`
  }
  const base = basePath.slice(0, lastDot)
  const ext = basePath.slice(lastDot)
  return `${base}${suffix}${ext}`
}
