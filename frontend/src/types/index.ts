// Video and file types
export interface VideoInfo {
  path: string
  name: string
  size_mb: number
  duration_sec?: number
  fps?: number
  width?: number
  height?: number
  num_frames?: number
}

export interface VideoDiscoveryResponse {
  root_path: string
  videos: VideoInfo[]
  total_count: number
  total_size_mb: number
}

// Extraction types
export interface ExtractionConfig {
  enable_mediapipe: boolean
  enable_wilor: boolean
  enable_nlf: boolean
  enable_segmentation: boolean
  mediapipe_hands: boolean
  mediapipe_face: boolean
  wilor_checkpoint?: string
  wilor_detector?: string
  nlf_checkpoint?: string
  nlf_smplx_path?: string
  segmentor_path?: string
  segmentor_checkpoint?: string
  device: string
  batch_size: number
  skip_existing: boolean
  output_format: string
  compress: boolean
}

export interface StageStatus {
  name: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'skipped'
  error?: string
  start_time?: string
  end_time?: string
}

export interface ExtractionJob {
  job_id: string
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
  created_at: string
  started_at?: string
  completed_at?: string

  // Progress - video level
  total_videos: number
  processed_videos: number
  current_video?: string
  current_stage?: string

  // Progress - frame level
  current_frame: number
  total_frames: number

  // Progress - stage level
  stages: string[]
  stage_index: number
  stage_statuses: Record<string, StageStatus>

  // Timing
  video_start_time?: string
  estimated_remaining_sec?: number

  // Results
  successful: string[]
  failed: Array<{ path: string; error: string }>

  // Stage-level errors
  stage_errors: Record<string, string>

  // Config
  input_path: string
  output_root: string
  config?: ExtractionConfig
}

// Pose types
export interface PoseData {
  metadata: Record<string, unknown>
  num_frames: number
  num_keypoints: number
  fps: number
  format: string
  data: number[][][]  // [frame][keypoint][coordinate]
  confidence?: number[][]
}

export interface PoseFrame {
  frame: number
  time: number
  data: number[][]
  confidence?: number[]
}

export interface PoseMetadata {
  format?: string
  num_frames?: number
  features?: string[]
}

// Feature detection types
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

// Segment types
export interface Segment {
  start: number
  end: number
  label?: string
  confidence?: number
  tier: string
}

export interface SegmentsResponse {
  metadata?: Record<string, unknown>
  tiers: string[]
  segments: Segment[]
  count: number
}

// Dataset types
export interface DatasetInfo {
  name: string
  root: string
  splits: string[]
  total_samples: number
  languages: string[]
  tasks: string[]
}

export interface SampleInfo {
  id: string
  video_path?: string
  has_video: boolean
  has_poses: boolean
  num_segments: number
  num_glosses: number
  signer_id?: string
  duration_sec?: number
  metadata: Record<string, unknown>
}

export interface SampleDetail {
  id: string
  dataset: string
  video_path?: string
  has_video: boolean
  signer_id?: string
  glosses: string[]
  segments: Segment[]
  num_total_segments: number
  num_total_glosses: number
  metadata: Record<string, unknown>
}

export interface DatasetSamplesResponse {
  dataset: string
  split: string
  samples: SampleInfo[]
  total: number
  offset: number
  limit: number
  error?: string
}

// Analysis types
export interface VocabularyStats {
  total_tokens: number
  vocabulary_size: number
  frequencies: Record<string, number>
}

// Metrics types — canonical definition, camelCase to match JS conventions.
// The backend returns snake_case; API layers must transform before returning this type.
export interface SegmentationMetrics {
  boundaryPrecision: number
  boundaryRecall: number
  boundaryF1: number
  meanIou: number
}

// UI state types
export interface TimelineState {
  currentTime: number
  duration: number
  isPlaying: boolean
  zoom: number
  selectedSegment?: Segment
}

export interface ViewerState {
  videoPath?: string
  posePath?: string
  segmentsPath?: string
  showPoseOverlay: boolean
  showSegments: boolean
  activeView: '2d' | '3d' | 'mesh'
}

// Linguistic analysis types
export interface ConcordanceEntry {
  sample_id: string
  left_context: string[]
  target: string
  right_context: string[]
  start_time?: number
  end_time?: number
}

export interface NgramEntry {
  ngram: string[]
  frequency: number
}

export interface CooccurrenceEntry {
  gloss1: string
  gloss2: string
  count: number
  pmi?: number
}

export interface DurationStats {
  gloss: string
  count: number
  mean_duration: number
  std_duration: number
  min_duration: number
  max_duration: number
}

export interface MinimalPair {
  gloss1: string
  gloss2: string
  distance: number
  difference_type: string
}

// Quality metrics types
export interface QualityMetrics {
  video_path: string
  hand_detection_rate: number
  body_detection_rate: number
  mean_confidence: number
  problem_frames: number[]
  total_frames: number
}

// API health types
export interface ApiHealthStatus {
  status: 'healthy' | 'degraded' | 'unhealthy'
  version: string
  timestamp: string
  services: {
    database: boolean
    extraction: boolean
    segmentation: boolean
  }
}

// Feature connection types
export interface FeatureSource {
  path: string
  feature_types: string[]
  naming_pattern: string
}

export interface FeatureConnectionConfig {
  dataset_name: string
  feature_sources: FeatureSource[]
  last_scan: string | null
}

export interface FeatureAvailability {
  sample_id: string
  available: Record<string, string>  // feature_type -> file path
  missing: string[]
}

export interface FeatureSummary {
  dataset_name: string
  total_samples: number
  feature_counts: Record<string, number>  // feature_type -> count
  last_scan: string | null
}

export interface ExtractionStep {
  order: number
  feature_type: string
  sample_count: number
  sample_ids: string[]  // Limited to first 100 for display
  depends_on: string[]
  is_extraction: boolean
}

export interface ExtractionPlan {
  target_features: string[]
  steps: ExtractionStep[]
  total_samples: number
  total_extractions: number
}

export interface FeatureScanJob {
  job_id: string
  dataset_name: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  progress: number  // 0-100
  total_samples: number
  scanned_samples: number
  error?: string
}

export interface NamingPatternDetection {
  pattern: string
  example: string
  count: number
}

// Embedding visualization types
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
