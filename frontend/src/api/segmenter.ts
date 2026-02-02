/**
 * Segmentation Tool API Functions
 *
 * Provides API calls for the Segmentation Tool workflow:
 * - Loading ground truth segments from ELAN files
 * - Running AI segmentation predictions
 * - Exporting segments to ELAN format
 * - Managing ELAN tier information
 */

import type { Segment, SegmentsResponse } from '@/types'
import { apiLogger } from '@/lib/logger'

const API_BASE = '/api'

// Default timeout for API requests (30 seconds)
export const DEFAULT_API_TIMEOUT = 30000

// Extended timeout for long-running operations (5 minutes)
export const EXTENDED_API_TIMEOUT = 300000

// Retry configuration
const MAX_RETRIES = 3
const RETRY_DELAY = 1000

/**
 * Custom error class for API errors with additional context
 */
export class SegmenterApiError extends Error {
  constructor(
    message: string,
    public readonly code: string,
    public readonly statusCode?: number,
    public readonly details?: Record<string, unknown>
  ) {
    super(message)
    this.name = 'SegmenterApiError'
  }
}

/**
 * Custom error class for timeout errors
 */
export class ApiTimeoutError extends Error {
  constructor(endpoint: string, timeout: number) {
    super(`Request to ${endpoint} timed out after ${timeout}ms`)
    this.name = 'ApiTimeoutError'
  }
}

/**
 * Fetch with timeout support using AbortController
 */
async function fetchWithTimeout(
  url: string,
  options: RequestInit = {},
  timeout: number = DEFAULT_API_TIMEOUT
): Promise<Response> {
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeout)

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    })
    clearTimeout(timeoutId)
    return response
  } catch (error) {
    clearTimeout(timeoutId)
    if (error instanceof Error && error.name === 'AbortError') {
      throw new ApiTimeoutError(url, timeout)
    }
    throw error
  }
}

interface FetchAPIOptions extends RequestInit {
  timeout?: number
  retryOn5xx?: boolean
}

/**
 * Delay helper for retry logic
 */
function delay(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

async function fetchAPI<T>(
  endpoint: string,
  options?: FetchAPIOptions,
  retryCount: number = 0
): Promise<T> {
  const { timeout = DEFAULT_API_TIMEOUT, retryOn5xx, ...fetchOptions } = options || {}
  const method = fetchOptions?.method || 'GET'
  const startTime = performance.now()
  const shouldRetry = retryOn5xx ?? (method === 'GET')

  if (retryCount === 0) {
    apiLogger.request(endpoint, method, fetchOptions?.body ? { hasBody: true } : undefined)
  }

  try {
    const response = await fetchWithTimeout(
      `${API_BASE}${endpoint}`,
      {
        headers: {
          'Content-Type': 'application/json',
        },
        ...fetchOptions,
      },
      timeout
    )

    const duration = Math.round(performance.now() - startTime)

    // Retry on 5xx server errors
    if (response.status >= 500 && shouldRetry && retryCount < MAX_RETRIES) {
      const retryDelayMs = RETRY_DELAY * (retryCount + 1)
      apiLogger.error(endpoint, new Error(`Server error ${response.status}, retrying in ${retryDelayMs}ms...`), {
        status: response.status,
        duration,
        retryCount: retryCount + 1,
      })
      await delay(retryDelayMs)
      return fetchAPI<T>(endpoint, options, retryCount + 1)
    }

    if (!response.ok) {
      const error = await response.json().catch(() => ({ detail: response.statusText }))
      const errorMessage = error.detail || `API error: ${response.status}`
      apiLogger.error(endpoint, new Error(errorMessage), { status: response.status, duration })
      throw new SegmenterApiError(
        errorMessage,
        error.code || 'API_ERROR',
        response.status,
        error
      )
    }

    const data = await response.json()
    apiLogger.response(endpoint, response.status, { duration, ...(retryCount > 0 && { retriesNeeded: retryCount }) })
    return data
  } catch (error) {
    const duration = Math.round(performance.now() - startTime)
    if (error instanceof ApiTimeoutError) {
      if (shouldRetry && retryCount < MAX_RETRIES) {
        const retryDelayMs = RETRY_DELAY * (retryCount + 1)
        apiLogger.error(endpoint, error, { duration, timeout: true, retryCount: retryCount + 1 })
        await delay(retryDelayMs)
        return fetchAPI<T>(endpoint, options, retryCount + 1)
      }
      apiLogger.error(endpoint, error, { duration, timeout: true })
      throw new SegmenterApiError(
        'Request timed out. The server took too long to respond. Please try again.',
        'TIMEOUT',
        undefined,
        { originalError: error.message }
      )
    }
    if (error instanceof SegmenterApiError) {
      throw error
    }
    if (error instanceof Error) {
      apiLogger.error(endpoint, error, { duration })
      throw new SegmenterApiError(
        error.message,
        'NETWORK_ERROR',
        undefined,
        { originalError: error.message }
      )
    }
    throw error
  }
}

// ============================================================================
// Ground Truth Segment Loading
// ============================================================================

/**
 * Response from loading ground truth segments
 */
export interface GroundTruthSegmentsResponse extends SegmentsResponse {
  /** Source file path */
  sourcePath: string
  /** Video file linked in the ELAN file (if any) */
  linkedVideo?: string
}

/**
 * Load ground truth segments from an ELAN file.
 *
 * @param path - Path to the ELAN (.eaf) file
 * @returns Segments with metadata and tier information
 */
export async function loadGroundTruthSegments(path: string): Promise<GroundTruthSegmentsResponse> {
  const response = await fetchAPI<SegmentsResponse & { metadata?: Record<string, unknown> }>(
    `/segments/load?path=${encodeURIComponent(path)}`
  )

  return {
    ...response,
    sourcePath: path,
    linkedVideo: response.metadata?.video_path as string | undefined,
  }
}

// ============================================================================
// AI Segmentation Prediction
// ============================================================================

/**
 * Options for running segmentation prediction
 */
export interface SegmentationPredictionOptions {
  /** Path to angle features (H5 file) */
  angleFeaturesPath: string
  /** Path to HaMeR/WiLoR features (H5 file) */
  hamerFeaturesPath: string
  /** Video frame rate (default: 25.0) */
  fps?: number
  /** Minimum segment duration in seconds (default: 0.1) */
  minSegmentDuration?: number
  /** Path to custom model checkpoint */
  modelPath?: string
}

/**
 * Response from running segmentation prediction
 */
export interface SegmentationPredictionResponse {
  /** Detected segments */
  segments: Segment[]
  /** Number of segments detected */
  count: number
  /** Model used for prediction */
  modelUsed?: string
  /** Inference time in seconds */
  inferenceTimeSec?: number
}

/**
 * Run AI segmentation prediction on extracted features.
 *
 * @param options - Prediction options including feature paths
 * @returns Predicted segments with metadata
 */
export async function runSegmentationPrediction(
  options: SegmentationPredictionOptions
): Promise<SegmentationPredictionResponse> {
  return fetchAPI<SegmentationPredictionResponse>('/segments/detect', {
    method: 'POST',
    body: JSON.stringify({
      angle_features_path: options.angleFeaturesPath,
      hamer_features_path: options.hamerFeaturesPath,
      fps: options.fps ?? 25.0,
      min_segment_duration: options.minSegmentDuration ?? 0.1,
      model_path: options.modelPath,
    }),
    timeout: EXTENDED_API_TIMEOUT, // Prediction can take time
  })
}

// ============================================================================
// ELAN Export
// ============================================================================

/**
 * Options for exporting segments to ELAN format
 */
export interface ExportToElanOptions {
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
 * Response from ELAN export operation
 */
export interface ExportToElanResponse {
  /** Export status */
  status: string
  /** Path to the exported file */
  path: string
  /** Name of the tier used */
  tierName: string
  /** Export mode: new file or added tier */
  mode: 'new_file' | 'add_tier'
  /** Tiers from source file (if add_tier mode) */
  sourceTiers: string[]
  /** Number of segments exported */
  segmentsAdded: number
}

/**
 * Export segments to ELAN format.
 *
 * Supports two modes:
 * 1. Create a new ELAN file with the segments
 * 2. Add segments as a new tier to a copy of an existing ELAN file
 *
 * @param options - Export options
 * @returns Export result with file path and metadata
 */
export async function exportToElan(options: ExportToElanOptions): Promise<ExportToElanResponse> {
  const response = await fetchAPI<{
    status: string
    path: string
    tier_name: string
    mode: 'new_file' | 'add_tier'
    source_tiers: string[]
    segments_added: number
  }>('/segments/export-with-tier', {
    method: 'POST',
    body: JSON.stringify({
      segments: options.segments,
      output_path: options.outputPath,
      source_elan_path: options.sourceElanPath,
      tier_name: options.tierName ?? 'AI_Segmentation',
      video_path: options.videoPath,
    }),
  })

  return {
    status: response.status,
    path: response.path,
    tierName: response.tier_name,
    mode: response.mode,
    sourceTiers: response.source_tiers,
    segmentsAdded: response.segments_added,
  }
}

// ============================================================================
// ELAN File Information
// ============================================================================

/**
 * Information about an ELAN file
 */
export interface ElanFileInfo {
  /** File path */
  path: string
  /** List of tier names */
  tiers: string[]
  /** Author of the file */
  author?: string
  /** Creation/modification date */
  date?: string
  /** Linked media files */
  mediaFiles: Array<{
    relative_url?: string
    mime_type?: string
  }>
}

/**
 * Get metadata and tier information from an existing ELAN file.
 *
 * Useful for previewing tiers before adding a new one.
 *
 * @param path - Path to the ELAN file
 * @returns File information with tiers and metadata
 */
export async function getExistingElanTiers(path: string): Promise<ElanFileInfo> {
  const response = await fetchAPI<{
    path: string
    tiers: string[]
    author?: string
    date?: string
    media_files: Array<{ relative_url?: string; mime_type?: string }>
  }>(`/segments/elan-info?path=${encodeURIComponent(path)}`)

  return {
    path: response.path,
    tiers: response.tiers,
    author: response.author,
    date: response.date,
    mediaFiles: response.media_files,
  }
}

// ============================================================================
// Segment Evaluation
// ============================================================================

/**
 * Segmentation evaluation metrics
 */
export interface SegmentationMetrics {
  /** Boundary precision (0-1) */
  boundaryPrecision: number
  /** Boundary recall (0-1) */
  boundaryRecall: number
  /** Boundary F1 score (0-1) */
  boundaryF1: number
  /** Mean Intersection over Union */
  meanIou: number
}

/**
 * Options for evaluating segmentation predictions
 */
export interface EvaluateSegmentsOptions {
  /** Path to predictions ELAN file */
  predictionsPath: string
  /** Path to ground truth ELAN file */
  referencesPath: string
  /** Tolerance in seconds for boundary matching (default: 0.1) */
  toleranceSec?: number
}

/**
 * Evaluate segmentation predictions against ground truth.
 *
 * @param options - Evaluation options with prediction and reference paths
 * @returns Segmentation metrics
 */
export async function evaluateSegments(
  options: EvaluateSegmentsOptions
): Promise<SegmentationMetrics> {
  const response = await fetchAPI<{
    boundary_precision: number
    boundary_recall: number
    boundary_f1: number
    mean_iou: number
  }>('/segments/evaluate', {
    method: 'POST',
    body: JSON.stringify({
      predictions_path: options.predictionsPath,
      references_path: options.referencesPath,
      tolerance_sec: options.toleranceSec ?? 0.1,
    }),
  })

  return {
    boundaryPrecision: response.boundary_precision,
    boundaryRecall: response.boundary_recall,
    boundaryF1: response.boundary_f1,
    meanIou: response.mean_iou,
  }
}

// ============================================================================
// Segment CRUD Operations (for optimistic updates)
// ============================================================================

/**
 * Update a segment on the server.
 * Used for syncing local edits.
 */
export interface UpdateSegmentOptions {
  /** Original segment */
  originalSegment: Segment
  /** Updated segment data */
  updatedSegment: Segment
  /** Path to the segments file */
  segmentsPath: string
}

/**
 * Save updated segments to a file.
 *
 * @param segments - All segments to save
 * @param outputPath - Path to save the segments
 * @param videoPath - Optional video path to link
 */
export async function saveSegments(
  segments: Segment[],
  outputPath: string,
  videoPath?: string
): Promise<{ status: string; path: string }> {
  return fetchAPI('/segments/export', {
    method: 'POST',
    body: JSON.stringify({
      segments,
      output_path: outputPath,
      video_path: videoPath,
    }),
  })
}

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Generate a unique tier name with timestamp.
 *
 * @param baseName - Base name for the tier (default: "AI_Segmentation")
 * @returns Tier name with timestamp suffix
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

/**
 * Check if an error is a transient failure that can be retried.
 */
export function isTransientError(error: unknown): boolean {
  if (error instanceof SegmenterApiError) {
    // Retry on server errors (5xx)
    if (error.statusCode && error.statusCode >= 500) return true
    // Retry on timeout
    if (error.code === 'TIMEOUT') return true
    // Retry on network errors
    if (error.code === 'NETWORK_ERROR') return true
  }
  return false
}

/**
 * Get user-friendly error message from API error.
 */
export function getErrorMessage(error: unknown): string {
  if (error instanceof SegmenterApiError) {
    switch (error.code) {
      case 'TIMEOUT':
        return 'The request timed out. Please try again.'
      case 'NETWORK_ERROR':
        return 'Network error. Please check your connection.'
      case 'NOT_FOUND':
        return 'The requested resource was not found.'
      case 'VALIDATION_ERROR':
        return error.message || 'Invalid input. Please check your data.'
      default:
        return error.message
    }
  }
  if (error instanceof Error) {
    return error.message
  }
  return 'An unexpected error occurred.'
}
