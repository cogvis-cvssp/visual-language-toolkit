import type {
  VideoDiscoveryResponse,
  ExtractionConfig,
  ExtractionJob,
  PoseData,
  PoseFrame,
  SegmentsResponse,
  Segment,
  DatasetInfo,
  VocabularyStats,
  SegmentationMetrics,
  DatasetSamplesResponse,
  SampleDetail,
} from '@/types'
import { apiLogger } from '@/lib/logger'

const API_BASE = '/api'

// Default timeout for API requests (30 seconds)
export const DEFAULT_API_TIMEOUT = 30000

// Extended timeout for long-running operations (5 minutes)
export const EXTENDED_API_TIMEOUT = 300000

// Retry configuration for transient failures
const MAX_RETRIES = 3
const RETRY_DELAY = 1000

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
  /** Request timeout in milliseconds. Defaults to DEFAULT_API_TIMEOUT (30s) */
  timeout?: number
  /** Whether to retry on 5xx errors. Defaults to true for GET requests. */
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
  // By default, only retry GET requests (idempotent operations)
  const shouldRetry = retryOn5xx ?? (method === 'GET')

  // Log the request (only on first attempt)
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
      const retryDelayMs = RETRY_DELAY * (retryCount + 1) // Exponential backoff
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
      throw new Error(errorMessage)
    }

    const data = await response.json()
    apiLogger.response(endpoint, response.status, { duration, ...(retryCount > 0 && { retriesNeeded: retryCount }) })
    return data
  } catch (error) {
    const duration = Math.round(performance.now() - startTime)
    if (error instanceof ApiTimeoutError) {
      // Retry on timeout for idempotent requests
      if (shouldRetry && retryCount < MAX_RETRIES) {
        const retryDelayMs = RETRY_DELAY * (retryCount + 1)
        apiLogger.error(endpoint, error, { duration, timeout: true, retryCount: retryCount + 1 })
        await delay(retryDelayMs)
        return fetchAPI<T>(endpoint, options, retryCount + 1)
      }
      apiLogger.error(endpoint, error, { duration, timeout: true })
      throw new Error(`Request timed out. The server took too long to respond. Please try again.`)
    }
    if (error instanceof Error && !error.message.startsWith('API error')) {
      apiLogger.error(endpoint, error, { duration })
    }
    throw error
  }
}

// Video Discovery
export async function discoverVideos(
  rootPath: string,
  recursive = true,
  extensions = ['.mp4', '.mov', '.avi', '.mkv']
): Promise<VideoDiscoveryResponse> {
  return fetchAPI('/videos/discover', {
    method: 'POST',
    body: JSON.stringify({
      root_path: rootPath,
      recursive,
      extensions,
    }),
  })
}

export async function getVideoInfo(path: string) {
  return fetchAPI(`/videos/info?path=${encodeURIComponent(path)}`)
}

// Extraction
export async function startExtraction(
  inputPath: string,
  outputRoot: string,
  config: Partial<ExtractionConfig> = {},
  recursive = true,
  videoPaths?: string[]
): Promise<ExtractionJob> {
  return fetchAPI('/extraction/start', {
    method: 'POST',
    body: JSON.stringify({
      input_path: inputPath,
      output_root: outputRoot,
      config: {
        enable_mediapipe: true,
        enable_wilor: true,
        enable_nlf: false,
        enable_segmentation: true,
        mediapipe_hands: true,
        mediapipe_face: false,
        device: 'cuda:0',
        batch_size: 32,
        skip_existing: true,
        output_format: 'h5',
        compress: true,
        ...config,
      },
      recursive,
      video_paths: videoPaths,
    }),
  })
}

export async function getExtractionStatus(jobId: string): Promise<ExtractionJob> {
  return fetchAPI(`/extraction/status/${jobId}`)
}

export async function cancelExtraction(jobId: string): Promise<{ status: string }> {
  return fetchAPI(`/extraction/cancel/${jobId}`, { method: 'POST' })
}

export async function listExtractionJobs(): Promise<ExtractionJob[]> {
  return fetchAPI('/extraction/jobs')
}

// Poses
export async function loadPoses(
  path: string,
  startFrame = 0,
  endFrame?: number,
  subsample = 1
): Promise<PoseData> {
  const params = new URLSearchParams({
    path,
    start_frame: startFrame.toString(),
    subsample: subsample.toString(),
  })
  if (endFrame !== undefined) {
    params.set('end_frame', endFrame.toString())
  }
  return fetchAPI(`/poses/load?${params}`)
}

export async function getPoseFrame(path: string, frame: number): Promise<PoseFrame> {
  return fetchAPI(`/poses/frame?path=${encodeURIComponent(path)}&frame=${frame}`)
}

export async function getPoseMetadata(path: string) {
  return fetchAPI(`/poses/metadata?path=${encodeURIComponent(path)}`)
}

// Segments
export async function loadSegments(path: string): Promise<SegmentsResponse> {
  return fetchAPI(`/segments/load?path=${encodeURIComponent(path)}`)
}

export async function detectSegments(
  angleFeaturesPath: string,
  hamerFeaturesPath: string,
  fps = 25.0,
  minSegmentDuration = 0.1,
  modelPath?: string
): Promise<{ segments: Segment[]; count: number }> {
  return fetchAPI('/segments/detect', {
    method: 'POST',
    body: JSON.stringify({
      angle_features_path: angleFeaturesPath,
      hamer_features_path: hamerFeaturesPath,
      fps,
      min_segment_duration: minSegmentDuration,
      model_path: modelPath,
    }),
  })
}

export async function evaluateSegments(
  predictionsPath: string,
  referencesPath: string,
  toleranceSec = 0.1
): Promise<SegmentationMetrics> {
  const raw = await fetchAPI<{
    boundary_precision: number
    boundary_recall: number
    boundary_f1: number
    mean_iou: number
  }>('/segments/evaluate', {
    method: 'POST',
    body: JSON.stringify({
      predictions_path: predictionsPath,
      references_path: referencesPath,
      tolerance_sec: toleranceSec,
    }),
  })
  return {
    boundaryPrecision: raw.boundary_precision,
    boundaryRecall: raw.boundary_recall,
    boundaryF1: raw.boundary_f1,
    meanIou: raw.mean_iou,
  }
}

export async function exportSegments(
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

// ELAN Export with Tier Support
export interface ExportToElanOptions {
  segments: Segment[]
  outputPath: string
  sourceElanPath?: string
  tierName?: string
  videoPath?: string
}

export interface ExportToElanResponse {
  status: string
  path: string
  tier_name: string
  mode: 'new_file' | 'add_tier'
  source_tiers: string[]
  segments_added: number
}

export interface ElanFileInfo {
  path: string
  tiers: string[]
  author: string | null
  date: string | null
  media_files: Array<{
    url: string | null
    mime_type: string | null
    relative_url: string | null
  }>
}

/**
 * Export segments to ELAN format with optional tier-adding to existing file.
 *
 * If sourceElanPath is provided, segments are added as a new tier to a copy
 * of that file. The original file is never modified.
 */
export async function exportToElan(options: ExportToElanOptions): Promise<ExportToElanResponse> {
  return fetchAPI('/segments/export-with-tier', {
    method: 'POST',
    body: JSON.stringify({
      segments: options.segments,
      output_path: options.outputPath,
      source_elan_path: options.sourceElanPath,
      tier_name: options.tierName ?? 'AI_Segmentation',
      video_path: options.videoPath,
    }),
  })
}

/**
 * Get metadata and tier information from an existing ELAN file.
 * Useful for previewing before adding a new tier.
 */
export async function getElanInfo(path: string): Promise<ElanFileInfo> {
  return fetchAPI(`/segments/elan-info?path=${encodeURIComponent(path)}`)
}

// New Annotation (create blank ELAN)
export interface NewAnnotationResponse {
  session_id: string
  created_at: string
  segment_count: number
  source_path: string | null
  video_path: string | null
}

export async function createNewAnnotation(videoPath: string): Promise<NewAnnotationResponse> {
  return fetchAPI(`/segments/new-annotation?video_path=${encodeURIComponent(videoPath)}`, {
    method: 'POST',
  })
}

// Datasets
export async function listDatasets(): Promise<DatasetInfo[]> {
  return fetchAPI('/datasets/list')
}

export async function getDatasetSamples(
  name: string,
  split = 'all',
  limit = 50,
  offset = 0
): Promise<DatasetSamplesResponse> {
  return fetchAPI(
    `/datasets/${name}/samples?split=${split}&limit=${limit}&offset=${offset}`
  )
}

export async function getDatasetSample(
  name: string,
  sampleId: string
): Promise<SampleDetail> {
  return fetchAPI(`/datasets/${name}/sample/${sampleId}`)
}

export async function getDatasetVocabulary(
  name: string,
  limit = 100
): Promise<VocabularyStats> {
  return fetchAPI(`/datasets/${name}/vocabulary?limit=${limit}`)
}

// Analysis
export async function getVocabularyStats(elanPaths: string[]): Promise<VocabularyStats> {
  const params = new URLSearchParams()
  elanPaths.forEach((p) => params.append('elan_paths', p))
  return fetchAPI(`/analysis/vocabulary?${params}`)
}

// Extraction logs
export async function getExtractionLogs(
  jobId: string,
  offset = 0,
  limit = 100
): Promise<{ job_id: string; logs: string[]; total: number; offset: number; has_more: boolean }> {
  return fetchAPI(`/extraction/logs/${jobId}?offset=${offset}&limit=${limit}`)
}

// Feature detection
export interface DetectedFeatures {
  video_name: string
  video_path?: string
  mediapipe?: string
  wilor?: string
  nlf?: string
  smpl?: string
  segments?: string
  angles?: string
  hamer?: string
}

export async function detectFeatures(
  videoPaths: string[],
  featureRoot?: string
): Promise<{ videos_checked: number; features: DetectedFeatures[] }> {
  const params = featureRoot ? `?feature_root=${encodeURIComponent(featureRoot)}` : ''
  return fetchAPI(`/features/detect${params}`, {
    method: 'POST',
    body: JSON.stringify(videoPaths),
  })
}

export async function scanFeatureDirectory(
  root: string
): Promise<{ root: string; video_count: number; features: Record<string, Record<string, string>> }> {
  return fetchAPI(`/features/scan?root=${encodeURIComponent(root)}`)
}

// Health
export async function healthCheck(): Promise<{ status: string; timestamp: string }> {
  return fetchAPI('/health')
}

export async function getApiInfo() {
  return fetchAPI('/info')
}

// Video streaming
export function getVideoStreamUrl(path: string): string {
  return `${API_BASE}/video/stream?path=${encodeURIComponent(path)}`
}

// Gloss examples
export interface GlossExample {
  sample_id: string
  video_path?: string
  start: number
  end: number
  label: string
  tier: string
  context: string[]
}

export interface GlossExamplesResponse {
  gloss: string
  dataset: string
  count: number
  examples: GlossExample[]
}

export async function getGlossExamples(
  datasetName: string,
  gloss: string,
  limit = 20
): Promise<GlossExamplesResponse> {
  return fetchAPI(
    `/datasets/${datasetName}/gloss/${encodeURIComponent(gloss)}/examples?limit=${limit}`
  )
}

// Quality metrics
export interface QualityMetrics {
  video_path: string
  hand_detection_rate: number
  body_detection_rate: number
  mean_confidence: number
  problem_frames: number[]
  total_frames: number
}

export interface QualityMetricsResponse {
  metrics: QualityMetrics[]
  summary: {
    avg_hand_detection: number
    avg_body_detection: number
    avg_confidence: number
    total_problem_frames: number
  }
}

export async function getQualityMetrics(h5Paths: string[]): Promise<QualityMetricsResponse> {
  return fetchAPI('/analysis/quality', {
    method: 'POST',
    body: JSON.stringify({ h5_paths: h5Paths }),
  })
}

// Linguistic analysis
// These use the dataset-based endpoints at /api/datasets/{name}/analysis/*

export interface ConcordanceEntry {
  sample_id: string
  left_context: string[]
  target: string
  right_context: string[]
  start_time?: number
  end_time?: number
  duration?: number
  tier?: string
  signer_id?: string
}

export interface ConcordanceResponse {
  gloss: string
  dataset: string
  context_window: number
  total_occurrences: number
  entries: ConcordanceEntry[]
}

export async function buildConcordance(
  datasetName: string,
  gloss: string,
  contextWindow: number = 5
): Promise<ConcordanceResponse> {
  return fetchAPI(
    `/datasets/${datasetName}/analysis/concordance?gloss=${encodeURIComponent(gloss)}&context_window=${contextWindow}`
  )
}

export interface NgramEntry {
  ngram: string[]
  frequency: number
  examples?: Array<{ file_id: string; start_idx: number; end_idx: number }>
}

export interface NgramsResponse {
  dataset: string
  n: number
  min_freq: number
  total_ngrams: number
  ngrams: NgramEntry[]
}

export async function extractNgrams(
  datasetName: string,
  n: number = 2,
  minFreq: number = 2,
  maxNgrams: number = 100
): Promise<NgramsResponse> {
  return fetchAPI(
    `/datasets/${datasetName}/analysis/ngrams?n=${n}&min_freq=${minFreq}&max_ngrams=${maxNgrams}`
  )
}

export interface CooccurrenceEntry {
  gloss1: string
  gloss2: string
  count: number
  pmi?: number
}

export interface CooccurrenceResponse {
  dataset: string
  target_gloss: string
  window_size: number
  min_freq: number
  total_occurrences: number
  total_pairs: number
  cooccurrences: CooccurrenceEntry[]
  left_collocates?: Record<string, number>
  right_collocates?: Record<string, number>
}

export async function getCooccurrence(
  datasetName: string,
  gloss: string,
  windowSize: number = 3,
  minFreq: number = 2
): Promise<CooccurrenceResponse> {
  return fetchAPI(
    `/datasets/${datasetName}/analysis/cooccurrence?gloss=${encodeURIComponent(gloss)}&window_size=${windowSize}&min_freq=${minFreq}`
  )
}

export interface DurationStats {
  gloss: string
  count: number
  mean_duration: number
  std_duration: number
  min_duration: number
  max_duration: number
  median_duration?: number
  by_signer?: Record<string, { mean: number; std: number; count: number }>
}

export interface DurationAnalysisResponse {
  dataset: string
  gloss_filter?: string
  total_glosses: number
  stats: DurationStats[]
}

export async function getDurationAnalysis(
  datasetName: string,
  gloss?: string,
  minOccurrences: number = 5
): Promise<DurationAnalysisResponse> {
  const params = new URLSearchParams({
    min_occurrences: minOccurrences.toString(),
  })
  if (gloss) {
    params.set('gloss', gloss)
  }
  return fetchAPI(`/datasets/${datasetName}/analysis/duration?${params}`)
}

export interface MinimalPair {
  gloss1: string
  gloss2: string
  similarity: number
  distance: number
  difference_type: string
}

export interface MinimalPairsResponse {
  dataset: string
  similarity_threshold: number
  vocabulary_size: number
  total_pairs: number
  pairs: MinimalPair[]
}

export async function findMinimalPairs(
  datasetName: string,
  similarityThreshold: number = 0.7,
  maxPairs: number = 50
): Promise<MinimalPairsResponse> {
  return fetchAPI(
    `/datasets/${datasetName}/analysis/minimal-pairs?similarity_threshold=${similarityThreshold}&max_pairs=${maxPairs}`
  )
}

// Co-occurrence matrix endpoint
export interface CooccurrenceMatrixResponse {
  dataset: string
  top_n: number
  window_size: number
  glosses: string[]
  matrix: number[][]
  frequencies: Record<string, number>
}

export async function getCooccurrenceMatrix(
  datasetName: string,
  topN: number = 30,
  windowSize: number = 2
): Promise<CooccurrenceMatrixResponse> {
  return fetchAPI(
    `/datasets/${datasetName}/analysis/cooccurrence-matrix?top_n=${topN}&window_size=${windowSize}`
  )
}

// API Health check
export interface ApiHealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy'
  version: string
  timestamp: string
  services: {
    database: boolean
    extraction: boolean
    segmentation: boolean
  }
}

export async function checkApiHealth(): Promise<ApiHealthResponse> {
  // Use /health endpoint and provide a compatible response
  const health = await fetchAPI<{ status: string; timestamp: string }>('/health')
  return {
    status: health.status === 'healthy' ? 'healthy' : 'unhealthy',
    version: '0.1.0',
    timestamp: health.timestamp,
    services: {
      database: true,
      extraction: true,
      segmentation: true,
    },
  }
}

// Server logs
export interface ServerLog {
  timestamp: string
  level: 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR'
  message: string
  source?: string
}

export interface ServerLogsResponse {
  logs: ServerLog[]
  total: number
}

export async function getServerLogs(limit = 100): Promise<ServerLogsResponse> {
  return fetchAPI(`/logs?limit=${limit}`)
}

// File upload
export interface UploadResponse {
  path: string
  filename: string
  size: number
  type: 'video' | 'elan'
}

export async function uploadFile(
  file: File,
  onProgress?: (progress: number) => void,
  timeout: number = EXTENDED_API_TIMEOUT // 5 minutes for uploads
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const formData = new FormData()
    formData.append('file', file)

    const xhr = new XMLHttpRequest()
    let timeoutId: ReturnType<typeof setTimeout> | null = null

    // Set up timeout
    timeoutId = setTimeout(() => {
      xhr.abort()
      reject(new Error('Upload timed out. The file may be too large or the connection is slow.'))
    }, timeout)

    const clearTimeoutHandler = () => {
      if (timeoutId) {
        clearTimeout(timeoutId)
        timeoutId = null
      }
    }

    xhr.upload.addEventListener('progress', (e) => {
      if (e.lengthComputable && onProgress) {
        const progress = Math.round((e.loaded / e.total) * 100)
        onProgress(progress)
      }
    })

    xhr.addEventListener('load', () => {
      clearTimeoutHandler()
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const response = JSON.parse(xhr.responseText)
          resolve(response)
        } catch {
          reject(new Error('Invalid response'))
        }
      } else {
        try {
          const error = JSON.parse(xhr.responseText)
          reject(new Error(error.detail || `Upload failed: ${xhr.status}`))
        } catch {
          reject(new Error(`Upload failed: ${xhr.status}`))
        }
      }
    })

    xhr.addEventListener('error', () => {
      clearTimeoutHandler()
      reject(new Error('Upload failed. Please check your connection and try again.'))
    })

    xhr.addEventListener('abort', () => {
      clearTimeoutHandler()
      // Only reject if not already rejected by timeout
      // The timeout handler will have already called reject
    })

    xhr.open('POST', `${API_BASE}/upload`)
    xhr.send(formData)
  })
}

// Dataset loading for extraction
export async function loadDatasetForExtraction(
  datasetName: string
): Promise<{ dataset: string; videos: Array<{ path: string; name: string; size_mb?: number }> }> {
  return fetchAPI(`/datasets/${datasetName}/videos`)
}

// ============================================================================
// Unified Annotations API
// ============================================================================

export interface UnifiedDatasetInfo {
  name: string
  total_samples: number
  unique_glosses: number
  unique_signers: number
  tiers: string[]
  samples_by_split: Record<string, number>
  source_format: string
  version: string
}

export interface UnifiedAnnotationsResponse {
  datasets: UnifiedDatasetInfo[]
  annotation_root: string
  total_datasets: number
}

export interface AnnotationSampleSummary {
  sample_id: string
  split?: string
  num_segments: number
  duration_sec?: number
  signer_id?: string
}

export interface AnnotationSamplesResponse {
  dataset: string
  split?: string
  samples: AnnotationSampleSummary[]
  total: number
  offset: number
  limit: number
}

export interface UnifiedAnnotation {
  sample_id: string
  dataset: string
  schema_version: string
  split?: string
  signer_id?: string
  duration_sec?: number
  fps?: number
  video_relative_path?: string
  glosses?: string[]
  text?: string
  segments: Segment[]
  tiers: string[]
  metadata: Record<string, unknown>
}

/**
 * List all datasets with unified annotations available.
 */
export async function listAnnotationDatasets(): Promise<UnifiedAnnotationsResponse> {
  return fetchAPI('/annotations/datasets')
}

/**
 * List samples from a dataset's unified annotations.
 */
export async function listAnnotationSamples(
  dataset: string,
  split?: string,
  limit = 100,
  offset = 0
): Promise<AnnotationSamplesResponse> {
  const params = new URLSearchParams({
    limit: limit.toString(),
    offset: offset.toString(),
  })
  if (split) params.set('split', split)
  return fetchAPI(`/annotations/${dataset}/samples?${params}`)
}

/**
 * Get full annotation for a specific sample.
 */
export async function getAnnotationSample(
  dataset: string,
  sampleId: string
): Promise<UnifiedAnnotation> {
  return fetchAPI(`/annotations/${dataset}/sample/${encodeURIComponent(sampleId)}`)
}

/**
 * Get just the segments for a sample (lightweight endpoint for Timeline).
 */
export async function getSampleSegments(
  dataset: string,
  sampleId: string,
  tier?: string
): Promise<SegmentsResponse> {
  const params = tier ? `?tier=${encodeURIComponent(tier)}` : ''
  return fetchAPI(`/annotations/${dataset}/sample/${encodeURIComponent(sampleId)}/segments${params}`)
}

/**
 * Clear the annotation cache on the server.
 */
export async function clearAnnotationCache(): Promise<{ status: string; message: string }> {
  return fetchAPI('/annotations/cache/clear', { method: 'POST' })
}

// ============================================================================
// System & Settings API
// ============================================================================

export interface WeightStatus {
  path: string
  exists: boolean
  size_mb: number
  source: 'bundled' | 'env' | 'missing'
  description: string
}

export interface WeightsStatusResponse {
  [key: string]: WeightStatus
}

/**
 * Get status of all bundled model weights.
 */
export async function getWeightsStatus(): Promise<WeightsStatusResponse> {
  return fetchAPI('/system/weights')
}

export interface UserSettings {
  wilor_checkpoint?: string | null
  wilor_detector?: string | null
  nlf_checkpoint?: string | null
  segmentor_checkpoint?: string | null
  default_output_dir?: string | null
  default_device: string
  batch_size: number
  compress_output: boolean
  skip_existing: boolean
  theme: string
  sidebar_collapsed: boolean
}

/**
 * Get user settings from the backend.
 */
export async function getUserSettings(): Promise<UserSettings> {
  return fetchAPI('/settings')
}

/**
 * Save user settings to the backend.
 */
export async function saveUserSettings(settings: UserSettings): Promise<{ status: string; path: string }> {
  return fetchAPI('/settings', {
    method: 'POST',
    body: JSON.stringify(settings),
  })
}

// ============================================================================
// Workspace API
// ============================================================================

/**
 * Information about a single file discovered in the workspace.
 */
export interface WorkspaceFileInfo {
  path: string
  name: string
  stem: string
  extension: string
  size_mb: number
  type: 'video' | 'elan' | 'features'
  feature_type?: string | null  // "wilor", "smpl", "mediapipe"
  fps?: number
  duration_sec?: number
}

/**
 * A matched group: a video paired with its ELAN annotation and any feature files.
 */
export interface WorkspaceMatch {
  id: string
  video: WorkspaceFileInfo
  elan?: WorkspaceFileInfo | null
  features: WorkspaceFileInfo[]
}

/**
 * Response from workspace scan / rescan / status endpoints.
 */
export interface WorkspaceScanResponse {
  workspace_name: string
  path: string
  matches: WorkspaceMatch[]
  unmatched_videos: WorkspaceFileInfo[]
  unmatched_elan: WorkspaceFileInfo[]
  features: WorkspaceFileInfo[]
  counts: Record<string, number>
  annotator_id: string
}

/**
 * Summary of a workspace for the list endpoint.
 */
export interface WorkspaceListItem {
  name: string
  folder_path: string
  video_count: number
  last_accessed: string
}

/**
 * Response from the workspace list endpoint.
 */
export interface WorkspaceListResponse {
  workspaces: WorkspaceListItem[]
  active_workspace: string | null
}

export type WorkspaceStatusResponse = WorkspaceScanResponse

/**
 * Scan a directory for videos, ELAN files, and features.
 */
export async function scanWorkspace(
  path: string,
  recursive = true
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/scan', {
    method: 'POST',
    body: JSON.stringify({ path, recursive }),
  })
}

/**
 * Get current workspace status (what was last scanned).
 */
export async function getWorkspaceStatus(): Promise<WorkspaceStatusResponse> {
  return fetchAPI('/workspace/status')
}

/**
 * Manually pair (or unpair) a video with an ELAN annotation file.
 * Pass elan_path = null to unpair.
 */
export async function manualMatchWorkspace(
  videoPath: string,
  elanPath: string | null
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/match', {
    method: 'PATCH',
    body: JSON.stringify({ video_path: videoPath, elan_path: elanPath }),
  })
}

/**
 * Upload files to the workspace.
 * Files are uploaded one at a time. Each upload triggers a rescan on the
 * backend. Returns the final scan response after the last file.
 */
export async function uploadWorkspaceFiles(
  files: File[]
): Promise<WorkspaceScanResponse> {
  let lastResponse: WorkspaceScanResponse | null = null
  for (const file of files) {
    const formData = new FormData()
    formData.append('file', file)
    const resp = await fetch('/api/workspace/upload', { method: 'POST', body: formData })
    if (!resp.ok) {
      const detail = await resp.text().catch(() => resp.statusText)
      throw new Error(`Upload failed for ${file.name}: ${detail}`)
    }
    lastResponse = await resp.json()
  }
  return lastResponse ?? fetchAPI<WorkspaceScanResponse>('/workspace/status')
}

/**
 * Download a file from a URL into the workspace.
 */
export async function fetchWorkspaceUrl(
  url: string,
  filename?: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/fetch-url', {
    method: 'POST',
    body: JSON.stringify({ url, filename }),
  })
}

/**
 * Clear the workspace (delete temp files, reset state).
 */
export async function clearWorkspace(): Promise<{ status: string }> {
  return fetchAPI('/workspace/clear', { method: 'DELETE' })
}

/**
 * Rescan the current workspace directory.
 */
export async function rescanWorkspace(): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/rescan', { method: 'POST' })
}

/**
 * Set the annotator ID for ELAN exports.
 */
export async function setAnnotatorId(
  annotatorId: string
): Promise<{ annotator_id: string }> {
  return fetchAPI('/workspace/annotator', {
    method: 'PUT',
    body: JSON.stringify({ annotator_id: annotatorId }),
  })
}

// ============================================================================
// Multi-Workspace API
// ============================================================================

/**
 * List all workspaces with summary info.
 */
export async function listWorkspaces(): Promise<WorkspaceListResponse> {
  return fetchAPI('/workspace/list')
}

/**
 * Create a new named workspace from a folder path.
 * Scans the folder and returns the initial scan response.
 */
export async function createWorkspace(
  name: string,
  folderPath: string,
  recursive = true
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/create', {
    method: 'POST',
    body: JSON.stringify({ name, folder_path: folderPath, recursive }),
  })
}

/**
 * Switch to a different workspace by name.
 * Returns the scan response for the newly active workspace.
 */
export async function switchWorkspace(
  name: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/switch', {
    method: 'POST',
    body: JSON.stringify({ name }),
  })
}

/**
 * Delete a workspace configuration (does NOT delete files on disk).
 */
export async function deleteWorkspace(
  name: string
): Promise<{ status: string; name: string }> {
  return fetchAPI(`/workspace/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  })
}

/**
 * Rename a workspace.
 */
export async function renameWorkspace(
  oldName: string,
  newName: string
): Promise<{ status: string; new_name: string }> {
  return fetchAPI('/workspace/rename', {
    method: 'PUT',
    body: JSON.stringify({ old_name: oldName, new_name: newName }),
  })
}

/**
 * Detach (hide) a video from the active workspace.
 * The file is NOT deleted -- only removed from workspace view.
 */
export async function detachVideo(
  videoPath: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/detach-video', {
    method: 'POST',
    body: JSON.stringify({ video_path: videoPath }),
  })
}

/**
 * Re-attach a previously detached video in the active workspace.
 */
export async function reattachVideo(
  videoPath: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/reattach-video', {
    method: 'POST',
    body: JSON.stringify({ video_path: videoPath }),
  })
}

/**
 * Add an external video reference to the active workspace.
 * The video can be located outside the workspace folder.
 */
export async function addVideoRef(
  videoPath: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/add-video', {
    method: 'POST',
    body: JSON.stringify({ video_path: videoPath }),
  })
}

// ============================================================================
// Dataset Validation API
// ============================================================================

/**
 * Dataset validation status for a single dataset.
 */
export interface DatasetValidationStatus {
  status: 'connected' | 'empty' | 'inaccessible' | 'unconfigured' | 'error'
  accessible: boolean
  path?: string
  video_root?: string
  annotation_root?: string | null
  video_count?: number
  has_content?: boolean
  error?: string
}

/**
 * Response from dataset validation endpoint.
 */
export interface DatasetValidationResponse {
  builtin: Record<string, DatasetValidationStatus>
  user: Record<string, DatasetValidationStatus>
  timestamp: number
}

/**
 * Validate all dataset connections and check accessibility.
 * Returns status for each built-in dataset and user connection.
 */
export async function validateDatasetConnections(): Promise<DatasetValidationResponse> {
  return fetchAPI('/datasets/validate')
}

// ============================================================================
// Feature Connection API
// ============================================================================

import type {
  FeatureSource,
  FeatureConnectionConfig,
  FeatureAvailability,
  FeatureSummary,
  ExtractionPlan,
  FeatureScanJob,
  NamingPatternDetection,
} from '@/types'

export interface ConnectFeaturesRequest {
  sources: FeatureSource[]
}

export interface ScanFeaturesRequest {
  sample_ids?: string[] | null
  feature_types?: string[] | null
}

export interface ExtractFeaturesRequest {
  target_features: string[]
  output_path: string
  sample_ids?: string[] | null
  mode?: 'fill_missing' | 'overwrite' | 'selected_only'
}

export interface FeatureAvailabilityResponse {
  dataset_name: string
  samples: FeatureAvailability[]
  total: number
  offset: number
  limit: number
  error?: string
}

/**
 * Connect feature sources to a dataset.
 */
export async function connectFeatures(
  datasetName: string,
  request: ConnectFeaturesRequest
): Promise<FeatureConnectionConfig> {
  return fetchAPI(`/datasets/${encodeURIComponent(datasetName)}/features/connect`, {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

/**
 * Get the current feature connection config for a dataset.
 */
export async function getFeatureConfig(datasetName: string): Promise<FeatureConnectionConfig | null> {
  return fetchAPI(`/datasets/${encodeURIComponent(datasetName)}/features/config`)
}

/**
 * Start a feature scan for a dataset.
 * Returns a job ID to track progress.
 */
export async function startFeatureScan(
  datasetName: string,
  request: ScanFeaturesRequest = {}
): Promise<FeatureScanJob> {
  return fetchAPI(`/datasets/${encodeURIComponent(datasetName)}/features/scan`, {
    method: 'POST',
    body: JSON.stringify(request),
    timeout: EXTENDED_API_TIMEOUT,  // Scans can take a while
  })
}

/**
 * Get the status of a feature scan job.
 */
export async function getFeatureScanStatus(
  datasetName: string,
  jobId: string
): Promise<FeatureScanJob> {
  return fetchAPI(`/datasets/${encodeURIComponent(datasetName)}/features/scan/${jobId}`)
}

/**
 * Get feature availability matrix (paginated).
 */
export async function getFeatureAvailability(
  datasetName: string,
  offset = 0,
  limit = 100
): Promise<FeatureAvailabilityResponse> {
  return fetchAPI(
    `/datasets/${encodeURIComponent(datasetName)}/features/availability?offset=${offset}&limit=${limit}`
  )
}

/**
 * Get quick summary of feature availability from cache.
 */
export async function getFeatureSummary(datasetName: string): Promise<FeatureSummary> {
  return fetchAPI(`/datasets/${encodeURIComponent(datasetName)}/features/summary`)
}

/**
 * Get all feature file paths for a specific sample.
 */
export async function getSampleFeatures(
  datasetName: string,
  sampleId: string
): Promise<Record<string, string>> {
  return fetchAPI(
    `/datasets/${encodeURIComponent(datasetName)}/samples/${encodeURIComponent(sampleId)}/features`
  )
}

/**
 * Preview extraction plan (dry-run).
 * Shows dependency resolution and step ordering without executing.
 */
export async function getExtractionPlan(
  datasetName: string,
  targetFeatures: string[]
): Promise<ExtractionPlan> {
  const features = targetFeatures.join(',')
  return fetchAPI(
    `/datasets/${encodeURIComponent(datasetName)}/features/extract/plan?target_features=${encodeURIComponent(features)}`
  )
}

/**
 * Start feature extraction for missing features.
 */
export async function startFeatureExtraction(
  datasetName: string,
  request: ExtractFeaturesRequest
): Promise<{ job_id: string; status: string; plan: ExtractionPlan }> {
  return fetchAPI(`/datasets/${encodeURIComponent(datasetName)}/features/extract`, {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

/**
 * Detect naming patterns in a feature directory.
 */
export async function detectNamingPatterns(path: string): Promise<NamingPatternDetection[]> {
  return fetchAPI(`/features/detect-patterns?path=${encodeURIComponent(path)}`)
}

// ============================================================================
// Embedding Visualization API
// ============================================================================

export interface EmbeddingPoint {
  sample_id: string
  x: number
  y: number
  z?: number
  gloss: string | null
  signer_id: string | null
  video_path: string | null
  cluster_id: number
  label: string
}

export interface VisualizationResponse {
  dataset_name: string
  projection_method: string
  num_points: number
  points: EmbeddingPoint[]
  unique_labels: string[]
  explained_variance?: number[]
  statistics: Record<string, unknown>
}

export interface EmbeddingVisualizationOptions {
  projectionMethod?: 'pca' | 'tsne' | 'umap'
  colorBy?: 'gloss' | 'signer' | 'cluster'
  clusterMethod?: 'none' | 'hdbscan' | 'kmeans'
  maxSamples?: number
}

/**
 * Compute SignRep embeddings for a dataset.
 * This must be called before getEmbeddingVisualization.
 */
export async function computeEmbeddings(
  datasetName: string,
  options?: {
    maxSamples?: number
    aggregation?: 'mean' | 'max' | 'first' | 'last'
    forceRecompute?: boolean
  }
): Promise<{
  dataset_name: string
  num_embeddings: number
  embedding_dim: number
  cached: boolean
  compute_time_sec?: number
  errors: string[]
}> {
  return fetchAPI('/embeddings/compute', {
    method: 'POST',
    body: JSON.stringify({
      dataset_name: datasetName,
      max_samples: options?.maxSamples ?? 500,
      aggregation: options?.aggregation ?? 'mean',
      force_recompute: options?.forceRecompute ?? false,
    }),
    timeout: EXTENDED_API_TIMEOUT, // Embedding computation can take a while
  })
}

/**
 * Get embedding visualization data for a dataset.
 * Projects high-dimensional embeddings to 2D using PCA, t-SNE, or UMAP.
 * Requires embeddings to be computed first via computeEmbeddings().
 */
export async function getEmbeddingVisualization(
  datasetName: string,
  options?: EmbeddingVisualizationOptions
): Promise<VisualizationResponse> {
  return fetchAPI('/embeddings/visualize', {
    method: 'POST',
    body: JSON.stringify({
      dataset_name: datasetName,
      projection_method: options?.projectionMethod ?? 'pca',
      cluster_method: options?.clusterMethod ?? 'none',
      max_samples: options?.maxSamples ?? 500,
    }),
    timeout: EXTENDED_API_TIMEOUT, // Dimensionality reduction can take a while
  })
}

/**
 * Check embedding cache status for a dataset.
 */
export async function getEmbeddingStatus(
  datasetName: string
): Promise<{
  dataset_name: string
  cached: boolean
  num_embeddings: number
  embedding_dim: number
  cached_at: string | null
  expires_in_sec: number | null
  signrep_available: boolean
  signrep_loaded: boolean
}> {
  return fetchAPI(`/embeddings/status/${encodeURIComponent(datasetName)}`)
}

// ============================================================================
// Video Classification API (for Embedding Workflow)
// ============================================================================

export interface SampleClassification {
  sample_id: string
  classification: 'ready-to-embed' | 'needs-segmentation' | 'needs-features' | 'unannotated'
  video_path: string | null
  video_duration_sec: number | null
  has_video: boolean
  has_poses: boolean
  has_segments: boolean
  has_glosses: boolean
  num_segments: number
  reason: string
}

export interface DatasetClassificationResponse {
  dataset_name: string
  total_samples: number
  ready_count: number
  needs_segmentation_count: number
  needs_features_count: number
  unannotated_count: number
  samples: SampleClassification[]
  prerequisites: {
    has_videos: boolean
    has_poses: boolean
    has_annotations: boolean
  }
  recommended_action: string
}

export interface DatasetPrerequisites {
  dataset_name: string
  has_videos: boolean
  has_poses: boolean
  has_segments: boolean
  has_embeddings: boolean
  video_count: number
  pose_count: number
  segment_count: number
  embedding_count: number
  all_ready: boolean
  next_step: string
  next_step_description: string
}

/**
 * Classify dataset samples for embedding workflow.
 * Determines which samples are ready, need segmentation, or need features.
 */
export async function classifyDatasetForEmbedding(
  datasetName: string,
  maxSamples = 100
): Promise<DatasetClassificationResponse> {
  return fetchAPI(`/embeddings/classify?dataset_name=${encodeURIComponent(datasetName)}&max_samples=${maxSamples}`, {
    method: 'POST',
  })
}

/**
 * Get prerequisite status for embedding visualization.
 */
export async function getDatasetPrerequisites(datasetName: string): Promise<DatasetPrerequisites> {
  return fetchAPI(`/embeddings/prerequisites/${encodeURIComponent(datasetName)}`)
}

/**
 * Start an embedding computation job with GPU management.
 */
export async function startEmbeddingJob(
  datasetName: string,
  options?: {
    maxSamples?: number
    aggregation?: 'mean' | 'max' | 'first' | 'last'
  }
): Promise<{
  job_id: string | null
  status: string
  message: string
  cached: boolean
  num_embeddings: number
}> {
  return fetchAPI('/embeddings/compute/job', {
    method: 'POST',
    body: JSON.stringify({
      dataset_name: datasetName,
      max_samples: options?.maxSamples ?? 500,
      aggregation: options?.aggregation ?? 'mean',
    }),
  })
}

// ============================================================================
// GPU & Jobs API
// ============================================================================

export interface GPUInfo {
  device_id: number
  name: string
  total_memory_mb: number
  used_memory_mb: number
  free_memory_mb: number
  utilization_percent: number
  temperature_celsius: number | null
  timestamp: string
}

export interface JobInfo {
  job_id: string
  job_type: 'extraction' | 'embedding' | 'segmentation'
  status: 'pending' | 'queued' | 'running' | 'cancelling' | 'cancelled' | 'completed' | 'failed'
  created_at: string
  started_at: string | null
  completed_at: string | null
  progress_percent: number
  current_step: string
  total_items: number
  processed_items: number
  error: string | null
  warnings: string[]
  metadata: Record<string, unknown>
  result: Record<string, unknown>
}

export interface SystemStatusResponse {
  gpu_available: boolean
  gpus: GPUInfo[]
  has_active_gpu_job: boolean
  current_gpu_job_id: string | null
  current_gpu_job: JobInfo | null
  total_jobs: number
  pending_jobs: number
  running_jobs: number
}

/**
 * Get system status including GPU info and active jobs.
 */
export async function getSystemStatus(): Promise<SystemStatusResponse> {
  return fetchAPI('/jobs/status')
}

/**
 * Get detailed GPU information.
 */
export async function getGPUStatus(): Promise<GPUInfo[]> {
  return fetchAPI('/jobs/gpu')
}

/**
 * List jobs with optional filtering.
 */
export async function listJobs(options?: {
  jobType?: 'extraction' | 'embedding' | 'segmentation'
  status?: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  limit?: number
}): Promise<JobInfo[]> {
  const params = new URLSearchParams()
  if (options?.jobType) params.set('job_type', options.jobType)
  if (options?.status) params.set('status', options.status)
  if (options?.limit) params.set('limit', options.limit.toString())
  return fetchAPI(`/jobs/list?${params}`)
}

/**
 * Get detailed information about a specific job.
 */
export async function getJobInfo(jobId: string): Promise<JobInfo> {
  return fetchAPI(`/jobs/${jobId}`)
}

/**
 * Cancel a running or pending job.
 */
export async function cancelJob(jobId: string): Promise<{
  job_id: string
  status: string
  message: string
}> {
  return fetchAPI(`/jobs/${jobId}/cancel`, { method: 'POST' })
}

/**
 * Force release GPU memory.
 */
export async function forceReleaseGPU(): Promise<{ status: string; message: string }> {
  return fetchAPI('/jobs/gpu/release', { method: 'POST' })
}

// ============================================================================
// Cross-Dataset Search API
// ============================================================================

export interface GlossSearchResult {
  dataset: string
  sample_id: string
  match_type: 'exact_gloss' | 'fuzzy_gloss' | 'transcription'
  matched_text: string
  similarity: number
  start: number
  end: number
  context: string[]
  video_path: string | null
  signer_id: string | null
  tier: string | null
}

export interface GlossSearchResponse {
  query: string
  total_results: number
  datasets_searched: number
  results: GlossSearchResult[]
  search_time_ms: number
}

export interface SearchSuggestionsResponse {
  query: string
  suggestions: string[]
}

/**
 * Search for glosses across all connected datasets.
 * Supports exact matching, fuzzy matching, and transcription search.
 */
export async function searchGlosses(
  query: string,
  options?: {
    datasets?: string[]
    includeTranscriptions?: boolean
    minSimilarity?: number
    limit?: number
    maxSamplesPerDataset?: number
  }
): Promise<GlossSearchResponse> {
  const params = new URLSearchParams({ q: query })

  if (options?.datasets && options.datasets.length > 0) {
    params.set('datasets', options.datasets.join(','))
  }
  if (options?.includeTranscriptions !== undefined) {
    params.set('include_transcriptions', options.includeTranscriptions.toString())
  }
  if (options?.minSimilarity !== undefined) {
    params.set('min_similarity', options.minSimilarity.toString())
  }
  if (options?.limit !== undefined) {
    params.set('limit', options.limit.toString())
  }
  if (options?.maxSamplesPerDataset !== undefined) {
    params.set('max_samples_per_dataset', options.maxSamplesPerDataset.toString())
  }

  return fetchAPI(`/search/glosses?${params}`)
}

/**
 * Get autocomplete suggestions for gloss search.
 */
export async function getSearchSuggestions(
  query: string,
  limit = 10
): Promise<SearchSuggestionsResponse> {
  return fetchAPI(`/search/suggestions?q=${encodeURIComponent(query)}&limit=${limit}`)
}
