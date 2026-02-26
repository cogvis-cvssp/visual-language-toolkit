import type {
  VideoDiscoveryResponse,
  SegmentsResponse,
  Segment,
  SegmentationMetrics,
  CorpusStatus,
  CorpusSummary,
  GlossFrequency,
  GlossOccurrence,
  GlossDurationStats,
  SignerDurationStats,
  ConcordanceResult,
  NgramResult,
  CooccurrenceResult,
  ProcessingJob,
  CorpusVocabularyResponse,
  CorpusCooccurrenceMatrixResponse,
  CorpusDurationAnalysisResponse,
  CorpusMinimalPairsResponse,
  WorkspaceGlossComparison,
  DashboardStats,
  FrequencyDistributionItem,
  DurationHistogramBin,
  LexicalRichness,
  SignerRichnessItem,
  TransitionsResponse,
  FluencyResponse,
  SignerFluencyItem,
  UniversalSearchResponse,
  AvailableTier,
  MultiTierConcordanceResponse,
  NonManualCooccurrenceResponse,
  ConstructedActionResponse,
  ClauseStructureResponse,
  SemanticSimilarityResponse,
  CrossTierCooccurrenceResponse,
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

// ============================================================================
// Video Discovery
// ============================================================================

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

// ============================================================================
// Segments
// ============================================================================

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

// ============================================================================
// Health
// ============================================================================

export async function healthCheck(): Promise<{ status: string; timestamp: string }> {
  return fetchAPI('/health')
}

export async function getApiInfo() {
  return fetchAPI('/info')
}

// ============================================================================
// Video streaming
// ============================================================================

export function getVideoStreamUrl(path: string): string {
  return `${API_BASE}/video/stream?path=${encodeURIComponent(path)}`
}

// ============================================================================
// File upload
// ============================================================================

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
    })

    xhr.open('POST', `${API_BASE}/upload`)
    xhr.send(formData)
  })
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

export async function listAnnotationDatasets(): Promise<UnifiedAnnotationsResponse> {
  return fetchAPI('/annotations/datasets')
}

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

export async function getAnnotationSample(
  dataset: string,
  sampleId: string
): Promise<UnifiedAnnotation> {
  return fetchAPI(`/annotations/${dataset}/sample/${encodeURIComponent(sampleId)}`)
}

export async function getSampleSegments(
  dataset: string,
  sampleId: string,
  tier?: string
): Promise<SegmentsResponse> {
  const params = tier ? `?tier=${encodeURIComponent(tier)}` : ''
  return fetchAPI(`/annotations/${dataset}/sample/${encodeURIComponent(sampleId)}/segments${params}`)
}

export async function clearAnnotationCache(): Promise<{ status: string; message: string }> {
  return fetchAPI('/annotations/cache/clear', { method: 'POST' })
}

// ============================================================================
// System & Settings API
// ============================================================================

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
  ai_provider: string
  openai_api_key?: string | null
  openai_model: string
  anthropic_api_key?: string | null
  anthropic_model: string
}

export async function getUserSettings(): Promise<UserSettings> {
  return fetchAPI('/settings')
}

export async function saveUserSettings(settings: UserSettings): Promise<{ status: string; path: string }> {
  return fetchAPI('/settings', {
    method: 'POST',
    body: JSON.stringify(settings),
  })
}

// ============================================================================
// Workspace API
// ============================================================================

export interface WorkspaceFileInfo {
  path: string
  name: string
  stem: string
  extension: string
  size_mb: number
  type: 'video' | 'elan' | 'features'
  feature_type?: string | null
  fps?: number
  duration_sec?: number
}

export interface WorkspaceMatch {
  id: string
  video: WorkspaceFileInfo
  elan?: WorkspaceFileInfo | null
  features: WorkspaceFileInfo[]
}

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

export interface WorkspaceListItem {
  name: string
  folder_path: string
  video_count: number
  last_accessed: string
}

export interface WorkspaceListResponse {
  workspaces: WorkspaceListItem[]
  active_workspace: string | null
}

export type WorkspaceStatusResponse = WorkspaceScanResponse

export async function scanWorkspace(
  path: string,
  recursive = true
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/scan', {
    method: 'POST',
    body: JSON.stringify({ path, recursive }),
    timeout: EXTENDED_API_TIMEOUT,
  })
}

export async function getWorkspaceStatus(): Promise<WorkspaceStatusResponse> {
  return fetchAPI('/workspace/status')
}

export async function manualMatchWorkspace(
  videoPath: string,
  elanPath: string | null
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/match', {
    method: 'PATCH',
    body: JSON.stringify({ video_path: videoPath, elan_path: elanPath }),
  })
}

export async function uploadWorkspaceFiles(
  files: File[],
  onProgress?: (completed: number, total: number, currentFile: string) => void,
): Promise<WorkspaceScanResponse> {
  const formData = new FormData()
  for (const file of files) {
    formData.append('files', file)
  }

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/workspace/upload-batch`)

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        let accumulated = 0
        let currentIdx = 0
        for (let i = 0; i < files.length; i++) {
          accumulated += files[i].size
          if (accumulated >= e.loaded) {
            currentIdx = i
            break
          }
        }
        onProgress(currentIdx, files.length, files[currentIdx].name)
      }
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText))
        } catch {
          reject(new Error('Invalid response from server'))
        }
      } else {
        try {
          const error = JSON.parse(xhr.responseText)
          reject(new Error(error.detail || `Upload failed: ${xhr.status}`))
        } catch {
          reject(new Error(`Upload failed: ${xhr.status}`))
        }
      }
    }

    xhr.onerror = () => reject(new Error('Upload failed: network error'))
    xhr.send(formData)
  })
}

export async function fetchWorkspaceUrl(
  url: string,
  filename?: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/fetch-url', {
    method: 'POST',
    body: JSON.stringify({ url, filename }),
  })
}

export async function clearWorkspace(): Promise<{ status: string }> {
  return fetchAPI('/workspace/clear', { method: 'DELETE' })
}

export async function rescanWorkspace(): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/rescan', { method: 'POST', timeout: EXTENDED_API_TIMEOUT })
}

export interface IngestionStatus {
  running: boolean
  total: number
  completed: number
  failed: number
  current_file: string | null
}

export async function getIngestionStatus(): Promise<IngestionStatus> {
  return fetchAPI('/workspace/ingestion-status')
}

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

export async function listWorkspaces(): Promise<WorkspaceListResponse> {
  return fetchAPI('/workspace/list')
}

export interface DiscoverDirectoryResponse {
  path: string
  videos: WorkspaceFileInfo[]
  elan_files: WorkspaceFileInfo[]
  feature_files: WorkspaceFileInfo[]
  matches: WorkspaceMatch[]
  unmatched_videos: WorkspaceFileInfo[]
  unmatched_elan: WorkspaceFileInfo[]
  counts: Record<string, number>
}

export async function discoverDirectory(
  folderPath: string,
  recursive = true,
  signal?: AbortSignal
): Promise<DiscoverDirectoryResponse> {
  return fetchAPI('/workspace/discover', {
    method: 'POST',
    body: JSON.stringify({ folder_path: folderPath, recursive }),
    timeout: EXTENDED_API_TIMEOUT,
    signal,
  })
}

export async function cancelScan(): Promise<void> {
  await fetchAPI('/workspace/cancel-scan', { method: 'POST' })
}

export interface BrowseResult {
  path: string
  dirs: { name: string; path: string }[]
  file_counts: { video: number; elan: number; other: number }
}

export async function browseDirectory(path: string): Promise<BrowseResult> {
  return fetchAPI(`/workspace/browse?path=${encodeURIComponent(path)}`)
}

export async function createWorkspace(
  name: string,
  folderPath: string,
  recursive = true,
  selectedVideoPaths?: string[]
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/create', {
    method: 'POST',
    body: JSON.stringify({
      name,
      folder_path: folderPath,
      recursive,
      selected_video_paths: selectedVideoPaths ?? null,
    }),
    timeout: EXTENDED_API_TIMEOUT,
  })
}

export async function switchWorkspace(
  name: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/switch', {
    method: 'POST',
    body: JSON.stringify({ name }),
    timeout: EXTENDED_API_TIMEOUT,
  })
}

export async function deleteWorkspace(
  name: string
): Promise<{ status: string; name: string }> {
  return fetchAPI(`/workspace/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  })
}

export async function renameWorkspace(
  oldName: string,
  newName: string
): Promise<{ status: string; new_name: string }> {
  return fetchAPI('/workspace/rename', {
    method: 'PUT',
    body: JSON.stringify({ old_name: oldName, new_name: newName }),
  })
}

export async function detachVideo(
  videoPath: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/detach-video', {
    method: 'POST',
    body: JSON.stringify({ video_path: videoPath }),
  })
}

export async function reattachVideo(
  videoPath: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/reattach-video', {
    method: 'POST',
    body: JSON.stringify({ video_path: videoPath }),
  })
}

export async function addVideoRef(
  videoPath: string
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/add-video', {
    method: 'POST',
    body: JSON.stringify({ video_path: videoPath }),
  })
}

export async function addFolder(
  folderPath: string,
  recursive = true
): Promise<WorkspaceScanResponse> {
  return fetchAPI('/workspace/add-folder', {
    method: 'POST',
    body: JSON.stringify({ folder_path: folderPath, recursive }),
    timeout: EXTENDED_API_TIMEOUT,
  })
}

export async function getWorkspaceMatches(
  workspaceName: string
): Promise<{ matches: WorkspaceMatch[] }> {
  return fetchAPI(`/workspace/${encodeURIComponent(workspaceName)}/matches`)
}

// ============================================================================
// Corpus API
// ============================================================================

function _wsParam(workspace?: string): string {
  return workspace ? `?workspace=${encodeURIComponent(workspace)}` : ''
}

function _wsParamAppend(workspace?: string): string {
  return workspace ? `&workspace=${encodeURIComponent(workspace)}` : ''
}

export interface FilterParams {
  metadataFilter?: Record<string, string>
  tierRoles?: string[]
  source?: string  // 'human' | 'model' | undefined (all)
}

/** Build a query string from workspace + optional filters */
function _qs(
  params: Record<string, string | number | undefined>,
  filters?: FilterParams
): string {
  const p = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null) p.set(k, String(v))
  }
  if (filters?.metadataFilter && Object.keys(filters.metadataFilter).length > 0) {
    p.set('metadata_filter', JSON.stringify(filters.metadataFilter))
  }
  if (filters?.tierRoles && filters.tierRoles.length > 0) {
    p.set('tier_roles', JSON.stringify(filters.tierRoles))
  }
  if (filters?.source) {
    p.set('source', filters.source)
  }
  const s = p.toString()
  return s ? `?${s}` : ''
}

export async function getCorpusStatus(workspace?: string): Promise<CorpusStatus> {
  return fetchAPI(`/corpus/status${_wsParam(workspace)}`)
}

export async function getCorpusSummary(workspace?: string): Promise<CorpusSummary> {
  return fetchAPI(`/corpus/summary${_wsParam(workspace)}`)
}

export async function getCorpusGlosses(topN = 100, workspace?: string, filters?: FilterParams): Promise<GlossFrequency[]> {
  return fetchAPI(`/corpus/glosses${_qs({ top_n: topN, workspace }, filters)}`)
}

export async function getGlossOccurrences(
  gloss: string,
  signerId?: string,
  workspace?: string,
  tierId?: string,
): Promise<GlossOccurrence[]> {
  const params = new URLSearchParams()
  if (signerId) params.set('signer_id', signerId)
  if (tierId) params.set('tier_id', tierId)
  if (workspace) params.set('workspace', workspace)
  const qs = params.toString()
  return fetchAPI(`/corpus/gloss/${encodeURIComponent(gloss)}${qs ? `?${qs}` : ''}`)
}

export async function getGlossStats(
  gloss: string,
  signerId?: string,
  workspace?: string,
  tierId?: string,
): Promise<GlossDurationStats> {
  const params = new URLSearchParams()
  if (signerId) params.set('signer_id', signerId)
  if (tierId) params.set('tier_id', tierId)
  if (workspace) params.set('workspace', workspace)
  const qs = params.toString()
  return fetchAPI(`/corpus/gloss/${encodeURIComponent(gloss)}/stats${qs ? `?${qs}` : ''}`)
}

export async function getGlossSignerComparison(
  gloss: string,
  workspace?: string,
  tierId?: string,
): Promise<SignerDurationStats[]> {
  const params = new URLSearchParams()
  if (tierId) params.set('tier_id', tierId)
  if (workspace) params.set('workspace', workspace)
  const qs = params.toString()
  return fetchAPI(`/corpus/gloss/${encodeURIComponent(gloss)}/compare-signers${qs ? `?${qs}` : ''}`)
}

export async function searchCorpus(
  query: string,
  limit = 100,
  workspace?: string
): Promise<GlossOccurrence[]> {
  return fetchAPI(`/corpus/search${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({ query, limit }),
  })
}

export async function getCorpusConcordance(
  target: string,
  contextWindow = 5,
  workspace?: string,
  limit = 0,
  filters?: FilterParams
): Promise<ConcordanceResult[]> {
  return fetchAPI(`/corpus/concordance${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({ target, context_window: contextWindow, limit }),
  })
}

export async function getCorpusNgrams(
  n = 2,
  limit = 50,
  workspace?: string,
  filters?: FilterParams
): Promise<NgramResult[]> {
  return fetchAPI(`/corpus/ngrams${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({ n, limit }),
  })
}

export async function getCorpusCooccurrence(
  target: string,
  window = 3,
  limit = 50,
  workspace?: string,
  filters?: FilterParams
): Promise<CooccurrenceResult[]> {
  return fetchAPI(`/corpus/cooccurrence${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({ target, window, limit }),
  })
}

export async function getCorpusVocabulary(
  workspace?: string,
  filters?: FilterParams
): Promise<CorpusVocabularyResponse> {
  return fetchAPI(`/corpus/vocabulary${_qs({ workspace }, filters)}`)
}

export async function getCorpusCooccurrenceMatrix(
  topN = 30,
  window = 2,
  workspace?: string,
  filters?: FilterParams
): Promise<CorpusCooccurrenceMatrixResponse> {
  return fetchAPI(`/corpus/cooccurrence-matrix${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({ top_n: topN, window }),
  })
}

export async function getCorpusDurationAnalysis(
  limit = 50,
  minCount = 5,
  workspace?: string,
  filters?: FilterParams
): Promise<CorpusDurationAnalysisResponse> {
  return fetchAPI(`/corpus/duration-analysis${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({ limit, min_count: minCount }),
  })
}

export async function getCorpusMinimalPairs(
  threshold = 0.7,
  maxPairs = 50,
  workspace?: string,
  source?: string
): Promise<CorpusMinimalPairsResponse> {
  return fetchAPI(`/corpus/minimal-pairs${_qs({ workspace }, source ? { source } as FilterParams : undefined)}`, {
    method: 'POST',
    body: JSON.stringify({ threshold, max_pairs: maxPairs }),
  })
}

export async function compareWorkspaces(
  gloss: string,
  workspaceNames: string[]
): Promise<WorkspaceGlossComparison[]> {
  return fetchAPI('/corpus/compare-workspaces', {
    method: 'POST',
    body: JSON.stringify({ gloss, workspace_names: workspaceNames }),
  })
}

export async function rebuildCorpus(): Promise<{ status: string; files_ingested: number }> {
  return fetchAPI('/corpus/rebuild', { method: 'POST' })
}

// Dashboard endpoints
export async function getDashboardStats(workspace?: string, source?: string): Promise<DashboardStats> {
  return fetchAPI(`/corpus/dashboard${_qs({ workspace }, source ? { source } as FilterParams : undefined)}`)
}

export async function getFrequencyDistribution(
  limit = 500,
  workspace?: string,
  source?: string
): Promise<FrequencyDistributionItem[]> {
  return fetchAPI(`/corpus/frequency-distribution${_qs({ limit, workspace }, source ? { source } as FilterParams : undefined)}`)
}

export async function getDurationHistogram(
  bins = 30,
  maxMs = 3000,
  workspace?: string,
  source?: string
): Promise<DurationHistogramBin[]> {
  return fetchAPI(`/corpus/duration-histogram${_qs({ bins, max_ms: maxMs, workspace }, source ? { source } as FilterParams : undefined)}`)
}

// Lexical richness endpoints
export async function getLexicalRichness(
  mattrWindow = 50,
  workspace?: string,
  filters?: FilterParams
): Promise<LexicalRichness> {
  return fetchAPI(`/corpus/lexical-richness${_qs({ mattr_window: mattrWindow, workspace }, filters)}`)
}

export async function getPerSignerRichness(
  mattrWindow = 50,
  workspace?: string,
  filters?: FilterParams
): Promise<SignerRichnessItem[]> {
  return fetchAPI(`/corpus/per-signer-richness${_qs({ mattr_window: mattrWindow, workspace }, filters)}`)
}

// Transition endpoints
export async function getSignTransitions(
  topN = 30,
  workspace?: string,
  filters?: FilterParams
): Promise<TransitionsResponse> {
  return fetchAPI(`/corpus/transitions${_qs({ top_n: topN, workspace }, filters)}`)
}

// Fluency endpoints
export async function getFluencyStats(workspace?: string, filters?: FilterParams): Promise<FluencyResponse> {
  return fetchAPI(`/corpus/fluency${_qs({ workspace }, filters)}`)
}

export async function getPerSignerFluency(workspace?: string, filters?: FilterParams): Promise<SignerFluencyItem[]> {
  return fetchAPI(`/corpus/per-signer-fluency${_qs({ workspace }, filters)}`)
}

export interface FilenameAnnotationResult {
  video_path: string
  stem: string
  gloss: string
  status: string
}

export interface FilenameAnnotationResponse {
  created: number
  skipped: number
  results: FilenameAnnotationResult[]
}

export async function universalSearch(
  query: string,
  limit = 20,
  workspace?: string,
  tierId?: string,
): Promise<UniversalSearchResponse> {
  return fetchAPI(`/corpus/universal-search${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({ query, limit, tier_id: tierId || undefined }),
  })
}

export async function ingestFromFilenames(
  entries: { videoPath: string; gloss: string }[],
  tierName = 'Gloss'
): Promise<FilenameAnnotationResponse> {
  return fetchAPI('/corpus/ingest-from-filenames', {
    method: 'POST',
    body: JSON.stringify({
      entries: entries.map((e) => ({ video_path: e.videoPath, gloss: e.gloss })),
      tier_name: tierName,
    }),
  })
}


// ============================================================================
// Processing API
// ============================================================================

export async function submitProcessing(data: {
  video_paths: string[]
  type: string
  model: string
  merge_into_existing: boolean
  workspace?: string
  dictionary_dirs?: string[]
  top_k?: number
  fps?: number
}): Promise<ProcessingJob> {
  return fetchAPI('/processing/submit', {
    method: 'POST',
    body: JSON.stringify(data),
    timeout: EXTENDED_API_TIMEOUT,
  })
}

export async function getProcessingStatus(jobId: string): Promise<ProcessingJob> {
  return fetchAPI(`/processing/status/${encodeURIComponent(jobId)}`)
}

export async function getProcessingJobs(): Promise<{ jobs: ProcessingJob[]; total: number }> {
  return fetchAPI('/processing/jobs')
}

// Processing outputs
export function getProcessingOutputUrl(jobId: string, filename: string): string {
  return `${API_BASE}/processing/output/${jobId}/${encodeURIComponent(filename)}`
}

// Source tagging
export async function getFileSources(workspace?: string): Promise<Array<{file_id: number, path: string, name: string, stem: string, source: string}>> {
  const params = workspace ? `?workspace=${encodeURIComponent(workspace)}` : ''
  return fetchAPI(`/corpus/files/sources${params}`)
}

export async function setFileSource(fileId: number, source: string, workspace?: string): Promise<{ok: boolean}> {
  const params = new URLSearchParams({ source })
  if (workspace) params.set('workspace', workspace)
  return fetchAPI(`/corpus/files/${fileId}/source?${params}`, { method: 'PUT' })
}

// Evaluation
export async function compareAnnotations(fileStem: string, toleranceMs?: number, workspace?: string): Promise<any> {
  const params = new URLSearchParams()
  if (toleranceMs != null) params.set('tolerance_ms', String(toleranceMs))
  if (workspace) params.set('workspace', workspace)
  const qs = params.toString()
  return fetchAPI(`/corpus/evaluation/compare/${encodeURIComponent(fileStem)}${qs ? '?' + qs : ''}`)
}

export async function batchCompare(toleranceMs?: number, workspace?: string): Promise<any[]> {
  const params = new URLSearchParams()
  if (toleranceMs != null) params.set('tolerance_ms', String(toleranceMs))
  if (workspace) params.set('workspace', workspace)
  const qs = params.toString()
  return fetchAPI(`/corpus/evaluation/batch-compare${qs ? '?' + qs : ''}`)
}

export async function spottingAccuracy(fileStem: string, rankThreshold?: number, workspace?: string): Promise<any> {
  const params = new URLSearchParams()
  if (rankThreshold != null) params.set('rank_threshold', String(rankThreshold))
  if (workspace) params.set('workspace', workspace)
  const qs = params.toString()
  return fetchAPI(`/corpus/evaluation/spotting-accuracy/${encodeURIComponent(fileStem)}${qs ? '?' + qs : ''}`)
}

// SignRep dictionaries
export async function getSignRepDictionaries(): Promise<Array<{path: string, name: string, dataset: string, num_files: number, format: string}>> {
  return fetchAPI('/signrep/dictionaries')
}

// ============================================================================
// Chat API
// ============================================================================

export interface ChatToolCall {
  name: string
  arguments: Record<string, unknown>
  result_preview: string
  result_data?: unknown
}

export interface ChatRequest {
  message: string
  history: Array<Record<string, unknown>>
  model?: string
}

export interface ChatResponse {
  reply: string
  tool_calls: ChatToolCall[]
  history: Array<Record<string, unknown>>
  error: string | null
}

export async function sendChatMessage(request: ChatRequest): Promise<ChatResponse> {
  return fetchAPI('/chat', {
    method: 'POST',
    body: JSON.stringify(request),
    timeout: EXTENDED_API_TIMEOUT,
    retryOn5xx: false,
  })
}

// ============================================================================
// Path Metadata Extraction API
// ============================================================================

export interface PathExtractionPreviewItem {
  file_id: number
  path: string
  extracted_value: string | null
}

export interface PathExtractionPreviewResponse {
  segment_index: number
  items: PathExtractionPreviewItem[]
  unique_values: string[]
  total_files: number
  empty_count: number
}

export interface PathExtractionApplyRequest {
  segment_index: number
  mode: 'participant' | 'tier'
  tier_name?: string
  only_empty?: boolean
}

export interface PathExtractionApplyResponse {
  mode: string
  updated_files: number
  updated_tiers: number
  created_tiers: number
  created_segments: number
}

export async function previewPathExtraction(
  segmentIndex: number,
  workspace?: string
): Promise<PathExtractionPreviewResponse> {
  return fetchAPI(
    `/corpus/path-extraction/preview?segment_index=${segmentIndex}${_wsParamAppend(workspace)}`
  )
}

export async function applyPathExtraction(
  request: PathExtractionApplyRequest,
  workspace?: string
): Promise<PathExtractionApplyResponse> {
  return fetchAPI(`/corpus/path-extraction/apply${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify(request),
  })
}

export async function getSignersPerFile(
  workspace?: string
): Promise<Record<string, string[]>> {
  return fetchAPI(`/corpus/signers-per-file${_wsParam(workspace)}`)
}

// ============================================================================
// Metadata API
// ============================================================================

export interface MetadataKeyInfo {
  key: string
  unique_values: number
  file_count: number
  sources: string[]
}

export interface MetadataStatusResponse {
  keys: MetadataKeyInfo[]
  elan_participants: number
  total_files: number
  files_with_metadata: number
}

export interface MetadataValueItem {
  value: string
  file_count: number
}

export async function getMetadataStatus(workspace?: string): Promise<MetadataStatusResponse> {
  return fetchAPI(`/corpus/metadata/status${_wsParam(workspace)}`)
}

export async function listMetadataKeys(workspace?: string): Promise<MetadataKeyInfo[]> {
  return fetchAPI(`/corpus/metadata/keys${_wsParam(workspace)}`)
}

export async function getMetadataValues(key: string, workspace?: string): Promise<MetadataValueItem[]> {
  return fetchAPI(`/corpus/metadata/values/${encodeURIComponent(key)}${_wsParam(workspace)}`)
}

// ============================================================================
// Tier Roles API
// ============================================================================

export interface TierRoleInfo {
  tier_id: string
  linguistic_type: string | null
  segment_count: number
  file_count: number
  role: string
  is_explicit: boolean
}

export interface TierAutoDetectItem {
  tier_id: string
  linguistic_type: string | null
  segment_count: number
  file_count: number
  suggested_role: string
  current_role: string | null
}

export async function getTierRoles(workspace?: string): Promise<TierRoleInfo[]> {
  return fetchAPI(`/corpus/tier-roles${_wsParam(workspace)}`)
}

export async function setTierRoles(
  assignments: Record<string, string>,
  workspace?: string
): Promise<{ updated: number }> {
  return fetchAPI(`/corpus/tier-roles${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({ assignments }),
  })
}

export async function deleteTierRole(
  pattern: string,
  workspace?: string
): Promise<{ deleted: boolean }> {
  return fetchAPI(`/corpus/tier-roles/${encodeURIComponent(pattern)}${_wsParam(workspace)}`, {
    method: 'DELETE',
  })
}

export async function deleteAllTierRoles(
  workspace?: string
): Promise<{ deleted: number }> {
  return fetchAPI(`/corpus/tier-roles${_wsParam(workspace)}`, {
    method: 'DELETE',
  })
}

export async function autoDetectTierRoles(
  workspace?: string
): Promise<TierAutoDetectItem[]> {
  return fetchAPI(`/corpus/tier-roles/auto-detect${_wsParam(workspace)}`, {
    method: 'POST',
  })
}

// ============================================================================
// Group Comparison API
// ============================================================================

export interface GroupComparisonItem {
  group_value: string
  vocabulary_size: number
  total_tokens: number
  avg_duration_ms: number
  file_count: number
}

export interface GroupComparisonResponse {
  group_by: string
  metadata_key: string | null
  groups: GroupComparisonItem[]
}

export interface GroupTopGlossItem {
  gloss: string
  freq: number
}

export interface GroupTopGlossesResponse {
  group_by: string
  group_value: string
  glosses: GroupTopGlossItem[]
}

export async function getGroupComparison(
  groupBy: string = 'participant',
  metadataKey?: string,
  workspace?: string,
  source?: string
): Promise<GroupComparisonResponse> {
  const params = new URLSearchParams()
  params.set('group_by', groupBy)
  if (metadataKey) params.set('metadata_key', metadataKey)
  if (workspace) params.set('workspace', workspace)
  if (source) params.set('source', source)
  return fetchAPI(`/corpus/group-comparison?${params}`)
}

export async function getGroupTopGlosses(
  groupBy: string,
  groupValue: string,
  metadataKey?: string,
  limit: number = 30,
  workspace?: string,
  source?: string
): Promise<GroupTopGlossesResponse> {
  const params = new URLSearchParams()
  params.set('group_by', groupBy)
  params.set('group_value', groupValue)
  if (metadataKey) params.set('metadata_key', metadataKey)
  params.set('limit', limit.toString())
  if (workspace) params.set('workspace', workspace)
  if (source) params.set('source', source)
  return fetchAPI(`/corpus/group-top-glosses?${params}`)
}

// ============================================================================
// Hand Comparison API
// ============================================================================

export interface HandStats {
  total_tokens: number
  vocabulary_size: number
  avg_duration_ms: number
  file_count: number
}

export interface HandVocabItem {
  gloss: string
  freq: number
}

export interface SimultaneousSignItem {
  left_gloss: string
  right_gloss: string
  freq: number
}

export interface HandComparisonResponse {
  left_hand: HandStats
  right_hand: HandStats
  left_vocab: HandVocabItem[]
  right_vocab: HandVocabItem[]
  shared_count: number
  left_only_count: number
  right_only_count: number
  simultaneous: SimultaneousSignItem[]
}

export async function getHandComparison(
  topN: number = 50,
  workspace?: string,
  leftTierIds?: string[],
  rightTierIds?: string[]
): Promise<HandComparisonResponse> {
  const params = new URLSearchParams()
  params.set('top_n', topN.toString())
  if (workspace) params.set('workspace', workspace)
  if (leftTierIds !== undefined) params.set('left_tier_ids', JSON.stringify(leftTierIds))
  if (rightTierIds !== undefined) params.set('right_tier_ids', JSON.stringify(rightTierIds))
  return fetchAPI(`/corpus/hand-comparison?${params}`)
}

// ============================================================================
// Substring Extraction API
// ============================================================================

export interface SubstringFieldDef {
  key: string
  start: number
  end: number
}

export interface SubstringExtractionPreviewFile {
  file_id: number
  path: string
  segment_value: string | null
  fields: Record<string, string | null>
}

export interface SubstringExtractionPreviewResponse {
  files: SubstringExtractionPreviewFile[]
  unique_per_key: Record<string, string[]>
  total_files: number
  empty_count: number
}

export interface SubstringExtractionApplyResponse {
  applied_files: number
  fields_created: number
  participant_updated: number
}

export async function previewSubstringExtraction(
  segmentIndex: number,
  definitions: SubstringFieldDef[],
  workspace?: string
): Promise<SubstringExtractionPreviewResponse> {
  return fetchAPI(`/corpus/extraction/substring/preview${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({ segment_index: segmentIndex, definitions }),
  })
}

export async function applySubstringExtraction(
  segmentIndex: number,
  definitions: SubstringFieldDef[],
  setParticipantKey?: string,
  workspace?: string
): Promise<SubstringExtractionApplyResponse> {
  return fetchAPI(`/corpus/extraction/substring/apply${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({
      segment_index: segmentIndex,
      definitions,
      set_participant_key: setParticipantKey ?? null,
    }),
  })
}

export async function applySegmentAsMetadata(
  segmentIndex: number,
  fieldName: string,
  setParticipantKey: boolean = false,
  workspace?: string
): Promise<SubstringExtractionApplyResponse> {
  return fetchAPI(`/corpus/extraction/segment/apply${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({
      segment_index: segmentIndex,
      field_name: fieldName,
      set_participant_key: setParticipantKey,
    }),
  })
}

// ============================================================================
// Delimiter Extraction API
// ============================================================================

export interface DelimiterFieldAssignment {
  token_index: number
  field_name: string
}

export async function previewDelimiterExtraction(
  segmentIndex: number,
  delimiter: string,
  assignments: DelimiterFieldAssignment[],
  workspace?: string
): Promise<SubstringExtractionPreviewResponse> {
  return fetchAPI(`/corpus/extraction/delimiter/preview${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({
      segment_index: segmentIndex,
      delimiter,
      assignments,
    }),
  })
}

export async function applyDelimiterExtraction(
  segmentIndex: number,
  delimiter: string,
  assignments: DelimiterFieldAssignment[],
  setParticipantKey?: string,
  workspace?: string
): Promise<SubstringExtractionApplyResponse> {
  return fetchAPI(`/corpus/extraction/delimiter/apply${_wsParam(workspace)}`, {
    method: 'POST',
    body: JSON.stringify({
      segment_index: segmentIndex,
      delimiter,
      assignments,
      set_participant_key: setParticipantKey ?? null,
    }),
  })
}

// ============================================================================
// Cross-Tier Analysis API
// ============================================================================

export async function getAvailableTiers(workspace?: string): Promise<AvailableTier[]> {
  return fetchAPI(`/corpus/available-tiers${_wsParam(workspace)}`)
}

export async function getMultiTierConcordance(
  target: string,
  anchorTierIds?: string[],
  displayTierIds?: string[],
  contextWindowMs = 2000,
  limit = 200,
  workspace?: string,
  filters?: FilterParams
): Promise<MultiTierConcordanceResponse> {
  return fetchAPI(`/corpus/multi-tier-concordance${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({
      target,
      anchor_tier_ids: anchorTierIds ?? null,
      display_tier_ids: displayTierIds ?? null,
      context_window_ms: contextWindowMs,
      limit,
    }),
  })
}

export async function getNonManualCooccurrence(
  manualTierIds?: string[],
  nonmanualTierIds?: string[],
  targetSign?: string,
  minCount = 5,
  topN = 100,
  workspace?: string,
  filters?: FilterParams
): Promise<NonManualCooccurrenceResponse> {
  return fetchAPI(`/corpus/nonmanual-cooccurrence${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({
      manual_tier_ids: manualTierIds ?? null,
      nonmanual_tier_ids: nonmanualTierIds ?? null,
      target_sign: targetSign ?? null,
      min_count: minCount,
      top_n: topN,
    }),
  })
}

export async function getConstructedAction(
  caTierIds?: string[],
  glossTierIds?: string[],
  topN = 50,
  workspace?: string,
  filters?: FilterParams
): Promise<ConstructedActionResponse> {
  return fetchAPI(`/corpus/constructed-action${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({
      ca_tier_ids: caTierIds ?? null,
      gloss_tier_ids: glossTierIds ?? null,
      top_n: topN,
    }),
  })
}

export async function getClauseStructure(
  clauseTierIds?: string[],
  glossTierIds?: string[],
  topN = 50,
  workspace?: string,
  filters?: FilterParams
): Promise<ClauseStructureResponse> {
  return fetchAPI(`/corpus/clause-structure${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({
      clause_tier_ids: clauseTierIds ?? null,
      gloss_tier_ids: glossTierIds ?? null,
      top_n: topN,
    }),
  })
}

export async function getSemanticSimilarity(
  topN = 200,
  minCount = 5,
  workspace?: string,
  filters?: FilterParams
): Promise<SemanticSimilarityResponse> {
  return fetchAPI(`/corpus/semantic-similarity${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({
      top_n: topN,
      min_count: minCount,
    }),
  })
}

export async function getCrossTierCooccurrence(
  rowTierIds: string[],
  colTierIds: string[],
  topNRows = 30,
  topNCols = 30,
  minOverlapMs = 0,
  workspace?: string,
  filters?: FilterParams
): Promise<CrossTierCooccurrenceResponse> {
  return fetchAPI(`/corpus/cross-tier-cooccurrence${_qs({ workspace }, filters)}`, {
    method: 'POST',
    body: JSON.stringify({
      row_tier_ids: rowTierIds,
      col_tier_ids: colTierIds,
      top_n_rows: topNRows,
      top_n_cols: topNCols,
      min_overlap_ms: minOverlapMs,
    }),
  })
}
