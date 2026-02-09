"""
Pydantic models for VLTK API request/response schemas.

All request and response models are defined here for reuse across routers.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

import math

from pydantic import BaseModel, Field, field_validator, model_validator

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
    compute_confidence: bool = True
    include_uncertainties: bool = False
    thresholds: list[float] | None = Field(
        default=None,
        description="Optional list of probability thresholds for multi-threshold segmentation"
    )


class SegmentationEvalRequest(BaseModel):
    """Request for segmentation evaluation."""

    predictions_path: str
    references_path: str
    tolerance_sec: float = 0.1
    detailed: bool = Field(
        default=False,
        description="If True, return comprehensive metrics including per-class breakdown",
    )
    iou_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Minimum IoU for segment matching",
    )
    match_labels: bool = Field(
        default=True,
        description="If True, require label match for segment matching",
    )


class SegmentMatchData(BaseModel):
    """Data about a matched segment pair."""

    pred_idx: int
    ref_idx: int
    pred_start: float
    pred_end: float
    pred_label: str | None = None
    ref_start: float
    ref_end: float
    ref_label: str | None = None
    iou: float
    label_match: bool
    boundary_error_start: float
    boundary_error_end: float


class PerClassMetrics(BaseModel):
    """Metrics for a single class/label."""

    precision: float
    recall: float
    f1: float
    iou: float
    count: int


class SegmentationEvalResponse(BaseModel):
    """Response for segmentation evaluation with detailed metrics."""

    # Basic counts
    num_predictions: int = 0
    num_references: int = 0
    num_matched: int = 0

    # Boundary metrics (default tolerance)
    boundary_precision: float = 0.0
    boundary_recall: float = 0.0
    boundary_f1: float = 0.0

    # Boundary metrics at multiple tolerances
    boundary_f1_50ms: float = 0.0
    boundary_f1_100ms: float = 0.0
    boundary_f1_200ms: float = 0.0

    # IoU metrics
    mean_iou: float = 0.0
    per_segment_iou: list[float] = Field(default_factory=list)

    # Label accuracy
    label_accuracy: float = 0.0
    label_precision: float = 0.0
    label_recall: float = 0.0
    label_f1: float = 0.0

    # Segmentation rates
    over_segmentation_rate: float = 0.0
    under_segmentation_rate: float = 0.0
    fragmentation_rate: float = 0.0

    # Per-class metrics (optional, only if detailed=True)
    per_class_metrics: dict[str, PerClassMetrics] | None = None

    # Confusion matrix (optional, only if detailed=True)
    confusion_matrix: dict[str, dict[str, int]] | None = None

    # Matched segments (optional, only if detailed=True)
    matches: list[SegmentMatchData] | None = None

    # Unmatched indices (optional, only if detailed=True)
    unmatched_predictions: list[int] | None = None
    unmatched_references: list[int] | None = None


class SegmentData(BaseModel):
    """
    Segment information with validation.

    Attributes:
        id: Unique identifier for the segment (auto-generated UUID if not provided)
        start: Start time in seconds (must be >= 0)
        end: End time in seconds (must be > start)
        label: Optional label/gloss for the segment
        confidence: Optional confidence score in [0, 1]
        tier: ELAN tier name (default: "default")
    """

    id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the segment",
    )
    start: float = Field(..., ge=0, description="Start time in seconds (must be >= 0)")
    end: float = Field(..., description="End time in seconds (must be > start)")
    label: str | None = Field(default=None, description="Optional segment label/gloss")
    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Optional confidence score in [0, 1]",
    )
    tier: str = Field(default="default", min_length=1, description="ELAN tier name")
    annotation_id: str | None = Field(
        default=None,
        description="ELAN annotation ID (for round-trip editing)",
    )

    @field_validator("start")
    @classmethod
    def validate_start(cls, v: float) -> float:
        """Validate start time is finite and non-negative."""
        if not math.isfinite(v):
            raise ValueError("Start time must be a finite number")
        return v

    @field_validator("end")
    @classmethod
    def validate_end(cls, v: float) -> float:
        """Validate end time is not NaN (can be inf for unknown duration)."""
        if math.isnan(v):
            raise ValueError("End time must not be NaN")
        return v

    @field_validator("label")
    @classmethod
    def validate_label(cls, v: str | None) -> str | None:
        """Validate label is not empty or whitespace-only if provided."""
        if v is not None and len(v.strip()) == 0:
            raise ValueError("Label cannot be empty or whitespace-only")
        return v

    @model_validator(mode="after")
    def validate_timing(self) -> "SegmentData":
        """Validate that end > start."""
        if self.end <= self.start:
            raise ValueError(
                f"End time ({self.end}) must be greater than start time ({self.start})"
            )
        return self

    @property
    def duration(self) -> float:
        """Duration of the segment in seconds."""
        return self.end - self.start


class BoundaryUncertainty(BaseModel):
    """Boundary uncertainty information for a segment."""

    segment_start: float = Field(..., description="Start time of the segment in seconds")
    segment_end: float = Field(..., description="End time of the segment in seconds")
    start_uncertainty: float = Field(
        ..., ge=0, description="Uncertainty (std dev) at segment start boundary"
    )
    end_uncertainty: float = Field(
        ..., ge=0, description="Uncertainty (std dev) at segment end boundary"
    )
    mean_uncertainty: float = Field(
        ..., ge=0, description="Mean of start and end uncertainties"
    )


class SegmentationDetailedResponse(BaseModel):
    """Detailed segmentation response with confidence and uncertainty information."""

    segments: list[SegmentData]
    count: int
    boundary_uncertainties: list[BoundaryUncertainty] | None = Field(
        default=None,
        description="Boundary uncertainty estimates for each segment"
    )
    multi_threshold_results: dict[str, list[SegmentData]] | None = Field(
        default=None,
        description="Segmentation results at different probability thresholds"
    )


class SegmentationJobRequest(BaseModel):
    """Request to start a segmentation job."""

    angle_features_path: str
    hamer_features_path: str
    fps: float = 25.0
    min_segment_duration: float = 0.1
    merge_threshold: float = 0.15
    model_path: str | None = None
    output_path: str | None = None  # Optional path to save ELAN file
    video_path: str | None = None  # Optional video path for ELAN linking


class SegmentationJobResponse(BaseModel):
    """Response from segmentation job endpoints."""

    job_id: str
    status: Literal[
        "pending", "queued", "running", "cancelling", "cancelled", "completed", "failed"
    ]
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    progress_percent: float = 0.0
    current_step: str = ""
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)

    # Segmentation-specific fields
    total_frames: int = 0
    processed_frames: int = 0

    # Results (only on completion)
    segments: list[SegmentData] | None = None
    segment_count: int = 0
    output_path: str | None = None


class SegmentationJobListResponse(BaseModel):
    """Response for listing segmentation jobs."""

    jobs: list[SegmentationJobResponse]
    total: int


class ExportToElanRequest(BaseModel):
    """Request for exporting segments to ELAN format."""

    segments: list[SegmentData]
    output_path: str = Field(..., description="Path for the output .eaf file")
    source_elan_path: str | None = Field(
        default=None,
        description="If provided, adds segments as new tier to copy of this file",
    )
    tier_name: str = Field(
        default="AI_Segmentation",
        description="Name for the tier containing exported segments",
    )
    video_path: str | None = Field(
        default=None,
        description="Video path to link in the ELAN file (for new files only)",
    )


class ExportToElanResponse(BaseModel):
    """Response from ELAN export."""

    status: str
    path: str
    tier_name: str
    mode: Literal["new_file", "add_tier"]
    source_tiers: list[str] = Field(default_factory=list)
    segments_added: int


class ElanFileInfo(BaseModel):
    """Information about an ELAN file."""

    path: str
    tiers: list[str]
    author: str | None = None
    date: str | None = None
    media_files: list[dict[str, Any]] = Field(default_factory=list)


class ElanTierInfo(BaseModel):
    """Detailed information about a single ELAN tier."""

    tier_id: str
    linguistic_type: str | None = None
    annotation_count: int = 0
    parent_ref: str | None = None
    participant: str | None = None


class ElanTierListResponse(BaseModel):
    """Response containing list of tiers with details."""

    path: str
    tiers: list[ElanTierInfo]
    total_tiers: int
    total_annotations: int


class SafeAddTierRequest(BaseModel):
    """Request for safely adding a new tier to an ELAN file.

    This endpoint NEVER overwrites files - it always generates a new
    versioned output file (e.g., original_AI_v1.eaf, original_AI_v2.eaf).
    """

    source_path: str = Field(..., description="Path to existing .eaf file")
    segments: list[SegmentData] = Field(..., description="Segments to add to the new tier")
    tier_name: str | None = Field(
        default=None,
        description="Name for the new tier. If None, generates 'AI_Segmentation_[timestamp]'",
    )
    output_path: str | None = Field(
        default=None,
        description="Explicit output path. If None, auto-generates versioned filename.",
    )


class SafeAddTierResponse(BaseModel):
    """Response from safe tier addition."""

    status: str
    source_path: str
    output_path: str
    tier_name: str
    segments_added: int
    existing_tiers: list[str]
    all_tiers: list[str]


class MergeTiersRequest(BaseModel):
    """Request for merging segments into an ELAN file as a new tier."""

    source_path: str = Field(..., description="Path to existing .eaf file")
    segments: list[SegmentData] = Field(..., description="Segments to merge")
    tier_name: str | None = Field(
        default=None,
        description="Name for the merged tier. If None, generates default name.",
    )
    output_path: str | None = Field(
        default=None,
        description="Explicit output path. If None, auto-generates versioned filename.",
    )


class MergeTiersResponse(BaseModel):
    """Response from tier merge operation."""

    status: str
    source_path: str
    output_path: str
    tier_name: str
    segments_merged: int
    existing_tiers: list[str]


# ============================================================================
# Segment Editing Models (Merge, Split, Validation)
# ============================================================================


class SegmentMergeRequest(BaseModel):
    """
    Request to merge multiple segments into one.

    Segments should be adjacent (close in time) and typically on the same tier.
    """

    segments: list[SegmentData] = Field(
        ...,
        min_length=2,
        description="List of segments to merge (at least 2 required)",
    )
    gap_threshold: float = Field(
        default=0.5,
        ge=0,
        description="Maximum gap between segments in seconds",
    )
    merged_label: str | None = Field(
        default=None,
        description="Label for the merged segment (uses first segment's label if not provided)",
    )
    merged_tier: str | None = Field(
        default=None,
        description="Tier for the merged segment (uses first segment's tier if not provided)",
    )


class SegmentMergeResponse(BaseModel):
    """Response from segment merge operation."""

    success: bool
    merged_segment: SegmentData | None = None
    original_count: int
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class SegmentSplitRequest(BaseModel):
    """
    Request to split a segment at a specific time point.

    The split_time must be within the segment bounds (start < split_time < end).
    """

    segment: SegmentData
    split_time: float = Field(
        ...,
        ge=0,
        description="Time at which to split the segment (must be within segment bounds)",
    )
    min_duration: float = Field(
        default=0.01,
        ge=0,
        description="Minimum duration for resulting segments",
    )

    @model_validator(mode="after")
    def validate_split_within_bounds(self) -> "SegmentSplitRequest":
        """Validate that split_time is within segment bounds."""
        if self.split_time <= self.segment.start:
            raise ValueError(
                f"Split time ({self.split_time}) must be greater than segment start ({self.segment.start})"
            )
        if self.split_time >= self.segment.end:
            raise ValueError(
                f"Split time ({self.split_time}) must be less than segment end ({self.segment.end})"
            )
        # Check minimum duration
        left_duration = self.split_time - self.segment.start
        right_duration = self.segment.end - self.split_time
        if left_duration < self.min_duration:
            raise ValueError(
                f"Left segment would be too short ({left_duration:.3f}s < {self.min_duration}s)"
            )
        if right_duration < self.min_duration:
            raise ValueError(
                f"Right segment would be too short ({right_duration:.3f}s < {self.min_duration}s)"
            )
        return self


class SegmentSplitResponse(BaseModel):
    """Response from segment split operation."""

    success: bool
    left_segment: SegmentData | None = None
    right_segment: SegmentData | None = None
    original_duration: float
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class SegmentExportRequest(BaseModel):
    """
    Request to export segments to a file.

    Validates the output path and segments before export.
    """

    segments: list[SegmentData] = Field(
        ...,
        min_length=1,
        description="List of segments to export",
    )
    output_path: str = Field(
        ...,
        min_length=1,
        description="Path for the output file",
    )
    video_path: str | None = Field(
        default=None,
        description="Optional video path to link in the output file",
    )
    format: str = Field(
        default="eaf",
        description="Output format (eaf, json, csv)",
    )

    @field_validator("format")
    @classmethod
    def validate_format(cls, v: str) -> str:
        """Validate export format."""
        allowed = {"eaf", "json", "csv"}
        if v.lower() not in allowed:
            raise ValueError(f"Format must be one of {allowed}")
        return v.lower()


class SegmentValidationRequest(BaseModel):
    """Request to validate segments without performing an operation."""

    segments: list[SegmentData] = Field(
        ...,
        min_length=1,
        description="List of segments to validate",
    )
    check_overlaps: bool = Field(
        default=False,
        description="Check for overlapping segments on the same tier",
    )
    check_sorted: bool = Field(
        default=False,
        description="Check if segments are sorted by start time",
    )
    max_duration: float | None = Field(
        default=None,
        ge=0,
        description="Maximum allowed segment duration",
    )


class ValidationErrorDetail(BaseModel):
    """Details of a validation error."""

    field: str
    message: str
    code: str


class SegmentValidationResponse(BaseModel):
    """Response from segment validation."""

    valid: bool
    errors: list[ValidationErrorDetail] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    segment_count: int
    total_duration: float | None = None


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


# ============================================================================
# Batch Operation Models
# ============================================================================


class BatchSegmentUpdateRequest(BaseModel):
    """Request for batch segment update operation."""

    segments: list[SegmentData] = Field(
        ...,
        description="List of segments to update",
        max_length=10000,  # Limit to prevent memory issues
    )
    output_path: str = Field(..., description="Path for the output ELAN file")
    video_path: str | None = Field(
        default=None, description="Optional video path to link in ELAN file"
    )
    chunk_size: int = Field(
        default=100,
        ge=10,
        le=1000,
        description="Number of segments to process per chunk",
    )


class BatchSegmentUpdateResponse(BaseModel):
    """Response from batch segment update."""

    total: int
    successful: int
    failed: int
    errors: list[dict[str, str]] = Field(default_factory=list)
    duration_ms: float
    output_path: str


class SegmentFilePair(BaseModel):
    """A pair of prediction and reference files for metric computation."""

    predictions_path: str
    references_path: str


class BatchMetricsRequest(BaseModel):
    """Request for batch metric computation."""

    segment_pairs: list[SegmentFilePair] = Field(
        ...,
        description="List of prediction/reference file pairs",
        max_length=500,  # Limit for performance
    )
    metric_type: str = Field(
        default="segmentation",
        description="Type of metric to compute: 'segmentation' or 'translation'",
    )
    tolerance_sec: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Boundary tolerance in seconds (for segmentation metrics)",
    )
    use_cache: bool = Field(
        default=True, description="Whether to use cached results when available"
    )
    max_workers: int = Field(
        default=4,
        ge=1,
        le=16,
        description="Maximum parallel workers for computation",
    )


class BatchMetricResultItem(BaseModel):
    """Single result from batch metric computation."""

    predictions: str
    references: str
    metrics: dict[str, float] = Field(default_factory=dict)
    cached: bool = False
    error: str | None = None


class BatchMetricsResponse(BaseModel):
    """Response from batch metric computation."""

    total_pairs: int
    successful: int
    failed: int
    cache_hits: int
    results: list[BatchMetricResultItem] = Field(default_factory=list)
    errors: list[dict[str, str]] = Field(default_factory=list)
    duration_ms: float


class CacheStatsResponse(BaseModel):
    """Response with cache statistics."""

    segment_predictions: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None


class CacheClearResponse(BaseModel):
    """Response from cache clear operation."""

    cleared: dict[str, int] = Field(default_factory=dict)
    message: str = "Caches cleared successfully"


# ============================================================================
# Session-Based Segment Editing Models
# ============================================================================


class SegmentEditSession(BaseModel):
    """
    An editing session for in-progress segment modifications.

    Sessions allow users to make multiple edits before committing to ELAN export.
    """

    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique session identifier",
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="ISO timestamp of session creation",
    )
    modified_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="ISO timestamp of last modification",
    )
    segments: list[SegmentData] = Field(
        default_factory=list,
        description="List of segments in this session",
    )
    source_path: str | None = Field(
        default=None,
        description="Original ELAN file path if loaded from file",
    )
    video_path: str | None = Field(
        default=None,
        description="Associated video path for playback",
    )
    is_dirty: bool = Field(
        default=False,
        description="Whether the session has unsaved changes",
    )
    file_mtime: float | None = Field(
        default=None,
        description="mtime of source .eaf file when session was created",
    )
    tiers: list[str] = Field(
        default_factory=list,
        description="Tier names in the session",
    )


class CreateSessionRequest(BaseModel):
    """Request to create a new editing session."""

    source_path: str | None = Field(
        default=None,
        description="Optional ELAN file to load initial segments from",
    )
    video_path: str | None = Field(
        default=None,
        description="Optional video path to associate with session",
    )
    segments: list[SegmentData] | None = Field(
        default=None,
        description="Optional initial segments (alternative to loading from file)",
    )


class CreateSessionResponse(BaseModel):
    """Response from session creation."""

    session_id: str
    created_at: str
    segment_count: int
    source_path: str | None = None
    video_path: str | None = None


class SessionSegmentsResponse(BaseModel):
    """Response containing all segments in a session."""

    session_id: str
    segments: list[SegmentData]
    count: int
    is_dirty: bool
    modified_at: str


class UpdateSegmentRequest(BaseModel):
    """Request to update a single segment's properties."""

    start: float | None = Field(default=None, ge=0, description="New start time")
    end: float | None = Field(default=None, description="New end time")
    label: str | None = Field(default=None, description="New label")
    confidence: float | None = Field(default=None, ge=0, le=1, description="New confidence")
    tier: str | None = Field(default=None, min_length=1, description="New tier name")

    @model_validator(mode="after")
    def validate_at_least_one_field(self) -> "UpdateSegmentRequest":
        """Validate that at least one field is being updated."""
        if all(
            v is None
            for v in [self.start, self.end, self.label, self.confidence, self.tier]
        ):
            raise ValueError("At least one field must be provided for update")
        return self


class UpdateSegmentResponse(BaseModel):
    """Response from segment update."""

    success: bool
    segment: SegmentData | None = None
    error: str | None = None


class DeleteSegmentResponse(BaseModel):
    """Response from segment deletion."""

    success: bool
    deleted_id: str | None = None
    remaining_count: int
    error: str | None = None


class AddSegmentRequest(BaseModel):
    """Request to add a new segment to a session."""

    start: float = Field(..., ge=0, description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    label: str | None = Field(default=None, description="Optional segment label")
    confidence: float | None = Field(default=None, ge=0, le=1, description="Optional confidence")
    tier: str = Field(default="default", min_length=1, description="Tier name")

    @model_validator(mode="after")
    def validate_timing(self) -> "AddSegmentRequest":
        """Validate that end > start."""
        if self.end <= self.start:
            raise ValueError(
                f"End time ({self.end}) must be greater than start time ({self.start})"
            )
        return self


class AddSegmentResponse(BaseModel):
    """Response from adding a segment."""

    success: bool
    segment: SegmentData | None = None
    total_count: int
    error: str | None = None


class SessionListResponse(BaseModel):
    """Response listing all active sessions."""

    sessions: list[SegmentEditSession]
    total: int


class DeleteSessionResponse(BaseModel):
    """Response from session deletion."""

    success: bool
    session_id: str
    message: str


# ============================================================================
# Workspace Models
# ============================================================================


class WorkspaceScanRequest(BaseModel):
    """Request to scan a directory for videos and ELAN files."""

    path: str
    recursive: bool = True


class WorkspaceFileInfo(BaseModel):
    """Information about a discovered file."""

    path: str
    name: str
    stem: str
    extension: str
    size_mb: float
    type: Literal["video", "elan", "features"]
    feature_type: str | None = None  # "wilor", "smpl", "mediapipe", etc.
    fps: float | None = None
    duration_sec: float | None = None


class WorkspaceMatch(BaseModel):
    """A matched video-annotation pair."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    video: WorkspaceFileInfo
    elan: WorkspaceFileInfo | None = None
    features: list[WorkspaceFileInfo] = Field(default_factory=list)


class WorkspaceScanResponse(BaseModel):
    """Response from workspace scan."""

    workspace_name: str = ""
    path: str
    matches: list[WorkspaceMatch]
    unmatched_videos: list[WorkspaceFileInfo]
    unmatched_elan: list[WorkspaceFileInfo]
    features: list[WorkspaceFileInfo]
    counts: dict[str, int] = Field(default_factory=dict)
    annotator_id: str = ""


class WorkspaceManualMatchRequest(BaseModel):
    """Request to manually pair or unpair a video and ELAN file."""

    video_path: str
    elan_path: str | None = None


class WorkspaceFetchUrlRequest(BaseModel):
    """Request to download a file from URL into workspace."""

    url: str
    filename: str | None = None


# ============================================================================
# Multi-Workspace Models
# ============================================================================


class VideoRef(BaseModel):
    """Reference to a video file (by path, no copying)."""

    path: str
    detached: bool = False


class WorkspaceConfig(BaseModel):
    """Configuration for a single named workspace."""

    name: str
    folder_path: str
    created_at: str
    last_accessed: str
    annotator_id: str = ""
    video_refs: list[VideoRef] = Field(default_factory=list)
    manual_overrides: dict[str, str | None] = Field(default_factory=dict)
    scan_config: dict[str, Any] = Field(
        default_factory=lambda: {"recursive": True}
    )


class WorkspacesFile(BaseModel):
    """Top-level structure for ~/.vltk/workspaces.json."""

    version: int = 1
    active_workspace: str | None = None
    workspaces: dict[str, WorkspaceConfig] = Field(default_factory=dict)


class CreateWorkspaceRequest(BaseModel):
    """Request to create a new workspace."""

    name: str = Field(..., min_length=1, max_length=100)
    folder_path: str
    recursive: bool = True


class SwitchWorkspaceRequest(BaseModel):
    """Request to switch to a different workspace."""

    name: str


class DetachVideoRequest(BaseModel):
    """Request to detach (hide) a video from a workspace."""

    video_path: str


class AddVideoRefRequest(BaseModel):
    """Request to add a video reference to the workspace."""

    video_path: str


class RenameWorkspaceRequest(BaseModel):
    """Request to rename a workspace."""

    old_name: str
    new_name: str = Field(..., min_length=1, max_length=100)


class WorkspaceListItem(BaseModel):
    """Summary of a workspace for the list endpoint."""

    name: str
    folder_path: str
    video_count: int
    last_accessed: str


class WorkspaceListResponse(BaseModel):
    """Response listing all workspaces."""

    workspaces: list[WorkspaceListItem]
    active_workspace: str | None = None


# ============================================================================
# Visualization Overlay Models
# ============================================================================


class OverlayRequest(BaseModel):
    """Request to generate a skeleton overlay video."""

    video_path: str
    h5_path: str
    viz_type: Literal["mediapipe", "wilor", "nlf"]
    force: bool = False


class VizJob(BaseModel):
    """Status of a visualization overlay generation job."""

    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    current_frame: int = 0
    total_frames: int = 0
    output_path: str | None = None
    error: str | None = None


# ============================================================================
# Audio Waveform Models
# ============================================================================


class WaveformResponse(BaseModel):
    """Waveform peak data extracted from a video's audio track."""

    peaks: list[list[float]]
    duration: float
    sample_rate: int = 16000
    num_samples: int


# ============================================================================
# Session Batch / ELAN Round-Trip Models
# ============================================================================


class BatchOperation(BaseModel):
    """A single operation in a batch request."""

    op: Literal["create", "update", "delete"]
    segment_id: str | None = Field(
        default=None,
        description="Segment ID (required for update/delete)",
    )
    data: SegmentData | None = Field(
        default=None,
        description="Segment data (required for create)",
    )
    updates: dict | None = Field(
        default=None,
        description="Fields to update (for update op)",
    )


class BatchRequest(BaseModel):
    """Batch of segment operations to apply atomically."""

    operations: list[BatchOperation] = Field(
        ..., max_length=500, description="Operations to apply (max 500)"
    )


class BatchResponse(BaseModel):
    """Response from a batch operation."""

    success: bool
    applied: int = 0
    errors: list[str] = Field(default_factory=list)
    session_id: str
    segment_count: int


class SessionTierInfo(BaseModel):
    """Tier metadata within a session."""

    name: str
    linguistic_type: str = "default-lt"
    participant: str = ""
    annotator: str = ""
    segment_count: int = 0


class TierCreateRequest(BaseModel):
    """Request to create a new tier."""

    name: str = Field(..., min_length=1)
    linguistic_type: str = "default-lt"


class TierUpdateRequest(BaseModel):
    """Request to update a tier."""

    name: str | None = Field(
        default=None, description="New name for the tier"
    )


class SaveRequest(BaseModel):
    """Request to save session to a specific path."""

    path: str
    auto_version: bool = False


class SaveResponse(BaseModel):
    """Response from a save operation."""

    success: bool
    path: str
    was_versioned: bool = False
    error: str | None = None


class ConflictInfo(BaseModel):
    """Information about file conflicts."""

    has_conflict: bool
    file_mtime: float | None = None
    session_mtime: float | None = None
