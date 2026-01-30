"""
Pydantic models for VLTK API request/response schemas.

All request and response models are defined here for reuse across routers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ============================================================================
# Video Models
# ============================================================================


class VideoInfo(BaseModel):
    """Information about a video file."""

    path: str
    name: str
    size_mb: float
    duration_sec: float | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    num_frames: int | None = None


class VideoDiscoveryRequest(BaseModel):
    """Request to discover videos in a directory."""

    root_path: str
    recursive: bool = True
    extensions: list[str] = Field(default_factory=lambda: [".mp4", ".mov", ".avi", ".mkv"])


class VideoDiscoveryResponse(BaseModel):
    """Response with discovered videos."""

    root_path: str
    videos: list[VideoInfo]
    total_count: int
    total_size_mb: float


# ============================================================================
# Extraction Models
# ============================================================================


class ExtractionConfig(BaseModel):
    """Configuration for extraction pipeline."""

    # Extractors to run
    enable_mediapipe: bool = True
    enable_wilor: bool = True
    enable_nlf: bool = False
    enable_segmentation: bool = True

    # MediaPipe options
    mediapipe_hands: bool = True
    mediapipe_face: bool = False

    # WiLoR options
    wilor_checkpoint: str | None = None
    wilor_detector: str | None = None
    wilor_img_batch_size: int = 64  # Frames to process at once (reduce for smaller GPUs)
    wilor_det_batch_size: int = 128  # Detections to process at once (reduce for smaller GPUs)

    # NLF options
    nlf_checkpoint: str | None = None
    nlf_smplx_path: str | None = None

    # Segmentation options
    segmentor_path: str | None = None  # DEPRECATED: Code is now bundled (kept for API compat)
    segmentor_checkpoint: str | None = None  # Path to segmentation model checkpoint (.ckpt)

    # Processing options
    device: str = "cuda:0"
    batch_size: int = 32
    skip_existing: bool = True

    # Output options
    output_format: str = "h5"
    compress: bool = True


class ExtractionRequest(BaseModel):
    """Request to start extraction pipeline."""

    input_path: str  # Single video or directory (used if video_paths not provided)
    output_root: str
    config: ExtractionConfig = Field(default_factory=ExtractionConfig)
    recursive: bool = True
    video_paths: list[str] | None = None  # Specific video files to process


class StageStatus(BaseModel):
    """Status of a single extraction stage."""

    name: str
    status: Literal["pending", "running", "completed", "failed", "skipped"] = "pending"
    error: str | None = None
    start_time: str | None = None
    end_time: str | None = None


class ExtractionJob(BaseModel):
    """Status of an extraction job."""

    job_id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None

    # Progress - video level
    total_videos: int = 0
    processed_videos: int = 0
    current_video: str | None = None
    current_stage: str | None = None

    # Progress - frame level (for current video)
    current_frame: int = 0
    total_frames: int = 0

    # Progress - stage level
    stages: list[str] = Field(
        default_factory=lambda: ["mediapipe", "wilor", "features", "segmentation"]
    )
    stage_index: int = 0
    stage_statuses: dict[str, StageStatus] = Field(default_factory=dict)

    # Timing
    video_start_time: str | None = None
    estimated_remaining_sec: float | None = None

    # Results
    successful: list[str] = Field(default_factory=list)
    failed: list[dict[str, str]] = Field(default_factory=list)

    # Stage-level errors for current video
    stage_errors: dict[str, str] = Field(default_factory=dict)

    # Config
    input_path: str = ""
    output_root: str = ""
    config: ExtractionConfig | None = None


# ============================================================================
# Pose Models
# ============================================================================


class PoseDataRequest(BaseModel):
    """Request for pose data."""

    h5_path: str
    start_frame: int = 0
    end_frame: int | None = None
    format: str = "json"  # json, binary


# ============================================================================
# Segmentation Models
# ============================================================================


class SegmentationRequest(BaseModel):
    """Request for segmentation."""

    angle_features_path: str
    hamer_features_path: str
    fps: float = 25.0
    min_segment_duration: float = 0.1
    model_path: str | None = None


class SegmentationEvalRequest(BaseModel):
    """Request for segmentation evaluation."""

    predictions_path: str
    references_path: str
    tolerance_sec: float = 0.1


class SegmentData(BaseModel):
    """Segment information."""

    start: float
    end: float
    label: str | None = None
    confidence: float | None = None
    tier: str = "default"


# ============================================================================
# Annotation Models
# ============================================================================


class UnifiedDatasetInfo(BaseModel):
    """Information about a dataset's unified annotations."""

    name: str
    total_samples: int
    unique_glosses: int = 0
    unique_signers: int = 0
    tiers: list[str] = Field(default_factory=list)
    samples_by_split: dict[str, int] = Field(default_factory=dict)
    source_format: str = "unknown"
    version: str = "1.0.0"


class UnifiedAnnotationsResponse(BaseModel):
    """Response for listing available unified annotations."""

    datasets: list[UnifiedDatasetInfo]
    annotation_root: str
    total_datasets: int


class AnnotationSampleSummary(BaseModel):
    """Summary of a sample in unified annotations."""

    sample_id: str
    split: str | None = None
    num_segments: int = 0
    duration_sec: float | None = None
    signer_id: str | None = None


class UnifiedAnnotationResponse(BaseModel):
    """Full unified annotation for a sample."""

    sample_id: str
    dataset: str
    schema_version: str = "1.0.0"
    split: str | None = None
    signer_id: str | None = None
    duration_sec: float | None = None
    fps: float | None = None
    video_relative_path: str | None = None
    glosses: list[str] | None = None
    text: str | None = None
    segments: list[SegmentData]
    tiers: list[str]
    metadata: dict[str, Any] = Field(default_factory=dict)


# ============================================================================
# Dataset Models
# ============================================================================


class DatasetInfo(BaseModel):
    """Dataset information."""

    name: str
    root: str
    splits: list[str]
    total_samples: int
    languages: list[str]
    tasks: list[str]


class DatasetConnection(BaseModel):
    """A user-connected dataset configuration."""

    name: str
    language: str = "unknown"
    video_root: str
    annotation_root: str | None = None
    feature_root: str | None = None
    video_count: int = 0
    annotation_count: int = 0
    feature_count: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class ConnectDatasetRequest(BaseModel):
    """Request to connect a new dataset."""

    name: str
    language: str = "unknown"
    video_root: str
    annotation_root: str | None = None
    feature_root: str | None = None


class ConnectDatasetResponse(BaseModel):
    """Response after connecting a dataset."""

    name: str
    status: str
    video_count: int
    annotation_count: int
    feature_count: int


class SampleInfo(BaseModel):
    """Sample information for listing."""

    id: str
    video_path: str | None = None
    has_video: bool = False
    has_poses: bool = False
    num_segments: int = 0
    num_glosses: int = 0
    signer_id: str | None = None
    duration_sec: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GlossExample(BaseModel):
    """Example of a gloss occurrence."""

    sample_id: str
    video_path: str | None = None
    start: float
    end: float
    label: str
    tier: str
    context: list[str] = Field(default_factory=list)  # Surrounding glosses


# ============================================================================
# Analysis Models
# ============================================================================


class QualityMetricsRequest(BaseModel):
    """Request for extraction quality metrics."""

    h5_paths: list[str] = Field(
        ...,
        description="List of H5 pose file paths to analyze",
        max_length=50,  # Cap at 50 files to prevent resource exhaustion
    )
    check_confidence: bool = Field(default=True, description="Compute confidence statistics")
    check_coverage: bool = Field(default=True, description="Compute detection coverage")
    check_temporal: bool = Field(default=True, description="Check for temporal gaps")


class VideoQualityMetrics(BaseModel):
    """Quality metrics for a single video's extracted poses."""

    path: str
    format: str | None = None
    num_frames: int = 0
    fps: float | None = None
    duration_sec: float | None = None

    # Detection coverage
    frames_with_detection: int = 0
    detection_rate: float = 0.0  # Percentage of frames with valid detections

    # Confidence scores
    mean_confidence: float | None = None
    min_confidence: float | None = None
    max_confidence: float | None = None
    low_confidence_frames: int = 0  # Frames with confidence below threshold

    # Temporal quality
    max_gap_frames: int = 0  # Longest gap in detections
    num_gaps: int = 0  # Number of detection gaps
    gap_locations: list[tuple[int, int]] = Field(default_factory=list)  # Start/end of gaps

    # Per-keypoint quality
    keypoint_detection_rates: dict[str, float] | None = None

    # Error info
    error: str | None = None


class QualityMetricsResponse(BaseModel):
    """Response with quality metrics for multiple videos."""

    num_files: int
    num_successful: int
    num_failed: int
    metrics: list[VideoQualityMetrics]
    summary: dict[str, Any] = Field(default_factory=dict)


class DatasetStatistics(BaseModel):
    """Statistics for a dataset or collection of files."""

    num_samples: int
    total_segments: int
    total_duration_sec: float
    vocabulary_size: int
    avg_segments_per_sample: float
    avg_segment_duration_sec: float
    tier_counts: dict[str, int]
    top_glosses: dict[str, int]


class BatchExportRequest(BaseModel):
    """Request for batch export."""

    elan_paths: list[str]
    output_format: Literal["csv", "json", "parquet"] = "csv"
    output_path: str
    include_metadata: bool = True


# ============================================================================
# Feature Models
# ============================================================================


class DetectedFeatures(BaseModel):
    """Detected features for a video."""

    video_name: str
    video_path: str | None = None
    mediapipe: str | None = None
    wilor: str | None = None
    nlf: str | None = None
    smpl: str | None = None
    segments: str | None = None
    angles: str | None = None
    hamer: str | None = None


class FeatureSourceModel(BaseModel):
    """A feature source directory with naming pattern."""

    path: str
    feature_types: list[str] = []
    naming_pattern: str = "{sample_id}_{feature_type}.h5"


class FeatureConnectionConfigModel(BaseModel):
    """Configuration for connecting features to a dataset."""

    dataset_name: str
    feature_sources: list[FeatureSourceModel]
    last_scan: str | None = None


class FeatureAvailabilityModel(BaseModel):
    """Feature availability for a single sample."""

    sample_id: str
    available: dict[str, str]  # feature_type -> file path
    missing: list[str]


class FeatureSummaryModel(BaseModel):
    """Summary of feature availability across a dataset."""

    dataset_name: str
    total_samples: int
    feature_counts: dict[str, int]  # feature_type -> count
    last_scan: str | None = None


class ExtractionStepModel(BaseModel):
    """A single step in an extraction plan."""

    order: int
    feature_type: str
    sample_count: int
    sample_ids: list[str]
    depends_on: list[str]
    is_extraction: bool


class ExtractionPlanModel(BaseModel):
    """Plan for extracting missing features."""

    target_features: list[str]
    steps: list[ExtractionStepModel]
    total_samples: int
    total_extractions: int


class ConnectFeaturesRequest(BaseModel):
    """Request to connect feature sources to a dataset."""

    sources: list[FeatureSourceModel]


class ScanFeaturesRequest(BaseModel):
    """Request to scan for feature availability."""

    sample_ids: list[str] | None = None  # None = scan all samples
    feature_types: list[str] | None = None  # None = scan all types


class ExtractFeaturesRequest(BaseModel):
    """Request to extract missing features."""

    target_features: list[str]
    output_path: str
    sample_ids: list[str] | None = None  # None = all samples
    mode: str = "fill_missing"  # fill_missing | overwrite | selected_only


class NamingPatternDetectionModel(BaseModel):
    """Detected naming pattern in a directory."""

    pattern: str
    example: str
    count: int


class FeatureScanJobModel(BaseModel):
    """Status of a feature scan job."""

    job_id: str
    dataset_name: str
    status: str  # pending | running | completed | failed
    progress: int
    total_samples: int
    scanned_samples: int
    error: str | None = None


class FeatureAvailabilityResponseModel(BaseModel):
    """Paginated feature availability response."""

    dataset_name: str
    samples: list[dict]
    total: int
    offset: int
    limit: int
    error: str | None = None


class FeatureExtractionResponseModel(BaseModel):
    """Response from starting feature extraction."""

    status: str  # created | no_extraction_needed
    job_id: str | None = None
    plan: dict | None = None
    message: str | None = None


# ============================================================================
# Linguistic Analysis Models
# ============================================================================


class ConcordanceRequest(BaseModel):
    """Request for concordance (KWIC) view."""

    elan_paths: list[str]
    target_gloss: str
    context_window: int = 5
    case_sensitive: bool = False


class CooccurrenceRequest(BaseModel):
    """Request for co-occurrence analysis."""

    elan_paths: list[str]
    target_gloss: str
    window_size: int = 3


class NGramRequest(BaseModel):
    """Request for n-gram extraction."""

    elan_paths: list[str]
    n: int = 2
    min_frequency: int = 2
    max_ngrams: int = 50


class DurationAnalysisRequest(BaseModel):
    """Request for duration pattern analysis."""

    elan_paths: list[str]
    gloss: str | None = None
    min_occurrences: int = 5


class MinimalPairsRequest(BaseModel):
    """Request for minimal pairs detection."""

    elan_paths: list[str]
    similarity_threshold: float = 0.7
    max_pairs: int = 50


class CooccurrenceMatrixRequest(BaseModel):
    """Request for co-occurrence matrix."""

    elan_paths: list[str]
    top_n_glosses: int = 30
    window_size: int = 2


# ============================================================================
# Similarity Search Models
# ============================================================================


class SimilaritySearchRequest(BaseModel):
    """Request for cross-dataset similarity search."""

    video_path: str
    top_k: int = 10
    target_datasets: list[str] | None = None
    exclude_source: bool = True


class IndexVideoRequest(BaseModel):
    """Request to index a video for similarity search."""

    video_path: str
    video_id: str | None = None
    dataset: str
    gloss: str | None = None


class IndexDatasetRequest(BaseModel):
    """Request to index an entire dataset."""

    dataset_name: str
    dataset_root: str
    max_samples: int | None = None


# ============================================================================
# Research Utilities Models
# ============================================================================


class VocabularyMappingRequest(BaseModel):
    """Request for vocabulary mapping creation."""

    elan_paths: list[str]
    min_frequency: int = 1
    special_tokens: list[str] | None = Field(
        default_factory=lambda: ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    )


class DatasetComparisonRequest(BaseModel):
    """Request for dataset comparison."""

    dataset1_paths: list[str]
    dataset2_paths: list[str]
    dataset1_name: str = "Dataset 1"
    dataset2_name: str = "Dataset 2"


class GlossSearchRequest(BaseModel):
    """Request for gloss search."""

    gloss: str
    elan_paths: list[str]
    max_examples: int = 20
    context_window: int = 2


class ExportTrainingDataRequest(BaseModel):
    """Request for training data export."""

    elan_paths: list[str]
    output_path: str
    format: Literal["csv", "json", "jsonl"] = "csv"
    include_context: bool = True
    context_window: int = 2


# ============================================================================
# Settings Models
# ============================================================================


class UserSettings(BaseModel):
    """User settings that persist across sessions."""

    # Model paths (override bundled weights)
    wilor_checkpoint: str | None = None
    wilor_detector: str | None = None
    nlf_checkpoint: str | None = None
    segmentor_checkpoint: str | None = None

    # Output paths
    default_output_dir: str | None = None

    # Processing defaults
    default_device: str = "cuda:0"
    batch_size: int = 32
    compress_output: bool = True
    skip_existing: bool = True

    # UI preferences (synced from frontend)
    theme: str = "dark"
    sidebar_collapsed: bool = False


class WeightStatus(BaseModel):
    """Status of a model weight file."""

    path: str
    exists: bool
    size_mb: float
    source: str  # 'bundled', 'env', or 'missing'
    description: str


# ============================================================================
# Cross-Dataset Comparison Models
# ============================================================================


class GlossMatchResponse(BaseModel):
    """A single gloss match from cross-dataset search."""

    dataset: str
    sample_id: str
    segment_idx: int
    start: float
    end: float
    duration: float
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)
    signer_id: str | None = None
    video_path: str | None = None


class CrossDatasetSearchResponse(BaseModel):
    """Response for cross-dataset gloss search."""

    gloss: str
    total_matches: int
    matches_by_dataset: dict[str, list[GlossMatchResponse]] = Field(default_factory=dict)
    dataset_frequencies: dict[str, int] = Field(default_factory=dict)


class VocabularyComparisonRequest(BaseModel):
    """Request for vocabulary comparison across datasets."""

    datasets: list[str] = Field(..., min_length=2, description="At least 2 datasets required")
    tier: str = "gloss"
    min_frequency: int = Field(default=1, ge=1)


class VocabularyComparisonResponse(BaseModel):
    """Response for vocabulary comparison."""

    datasets: list[str]
    shared_vocabulary: list[str] = Field(default_factory=list)
    unique_by_dataset: dict[str, list[str]] = Field(default_factory=dict)
    vocabulary_sizes: dict[str, int] = Field(default_factory=dict)
    overlap_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)
    jaccard_similarity: dict[str, dict[str, float]] = Field(default_factory=dict)


class ParallelExamplesRequest(BaseModel):
    """Request for finding parallel examples across datasets."""

    glosses: list[str] = Field(..., min_length=1)
    datasets: list[str] = Field(..., min_length=1)
    tier: str = "gloss"
    max_examples_per_dataset: int = Field(default=5, ge=1, le=50)


class ParallelExampleMatch(BaseModel):
    """A parallel example match."""

    sample_id: str
    start: float
    end: float
    duration: float
    context_before: list[str] = Field(default_factory=list)
    context_after: list[str] = Field(default_factory=list)
    signer_id: str | None = None
    video_path: str | None = None


class ParallelExamplesResponse(BaseModel):
    """Response for parallel examples search."""

    glosses: list[str]
    examples_by_dataset: dict[str, dict[str, list[ParallelExampleMatch]]] = Field(
        default_factory=dict
    )
    coverage: dict[str, list[str]] = Field(
        default_factory=dict, description="Which glosses are found in each dataset"
    )


class DurationStatistics(BaseModel):
    """Duration statistics for a gloss."""

    count: int
    mean: float
    std: float
    min: float
    max: float
    median: float
    quartiles: tuple[float, float, float] | None = None


class DurationComparisonResponse(BaseModel):
    """Response for duration comparison across datasets."""

    gloss: str
    statistics_by_dataset: dict[str, DurationStatistics] = Field(default_factory=dict)
    cross_dataset_stats: DurationStatistics | None = None


class ContextPattern(BaseModel):
    """A context pattern with frequency."""

    pattern: str
    frequency: int
    datasets: list[str] = Field(default_factory=list)


class ContextPatternsResponse(BaseModel):
    """Response for context pattern analysis."""

    gloss: str
    left_contexts: list[ContextPattern] = Field(default_factory=list)
    right_contexts: list[ContextPattern] = Field(default_factory=list)
    bigrams_with_target: list[ContextPattern] = Field(default_factory=list)
    datasets_analyzed: list[str] = Field(default_factory=list)


class BatchSearchRequest(BaseModel):
    """Request for batch gloss search."""

    glosses: list[str] = Field(..., min_length=1, max_length=100)
    datasets: list[str] | None = None
    tier: str = "gloss"
    case_sensitive: bool = False
    max_results_per_gloss: int = Field(default=50, ge=1, le=500)


class BatchSearchResultItem(BaseModel):
    """Single gloss result in batch search."""

    gloss: str
    total_matches: int
    dataset_frequencies: dict[str, int] = Field(default_factory=dict)


class BatchSearchResponse(BaseModel):
    """Response for batch gloss search."""

    results: list[BatchSearchResultItem] = Field(default_factory=list)
    total_glosses_searched: int
    glosses_found: int
    glosses_not_found: list[str] = Field(default_factory=list)


class CrossDatasetInfo(BaseModel):
    """Information about a dataset available for cross-dataset comparison."""

    name: str
    total_samples: int
    vocabulary_size: int
    unique_signers: int = 0
    language: str = "unknown"
    tiers: list[str] = Field(default_factory=list)
    has_video: bool = False
    has_poses: bool = False
