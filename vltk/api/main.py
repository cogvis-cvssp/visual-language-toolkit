"""
FastAPI application for VLTK.

Provides REST endpoints for all toolkit functionality.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Generator
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

# Create FastAPI app
app = FastAPI(
    title="VLTK API",
    description="Visual Language Toolkit - Sign Language Processing API",
    version="0.1.0",
)

# CORS middleware for frontend
# Note: In production, remove wildcard and specify allowed origins
ALLOWED_ORIGINS = os.environ.get(
    "VLTK_CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security: Allowed root directories for file access
# Configure via environment variable or default to common paths
ALLOWED_ROOTS = [
    Path(p).resolve()
    for p in os.environ.get("VLTK_ALLOWED_PATHS", "/vol/research,/home").split(",")
    if p.strip()
]


def validate_path(path: str, must_exist: bool = True) -> Path:
    """
    Validate that a path is within allowed directories and optionally exists.

    Security: This function prevents path traversal attacks by:
    1. Checking for '..' components before resolution
    2. Verifying the resolved path is within ALLOWED_ROOTS

    Args:
        path: The path to validate
        must_exist: If True, check that the file exists

    Returns:
        Resolved Path object

    Raises:
        HTTPException: If path is invalid or outside allowed directories
    """
    # Block path traversal attempts BEFORE resolution
    # Check for '..' as a path component, not just substring
    path_obj = Path(path)
    if ".." in path_obj.parts:
        raise HTTPException(403, "Path traversal not allowed")

    try:
        resolved = path_obj.resolve()
    except (OSError, ValueError) as e:
        raise HTTPException(400, f"Invalid path: {e}")

    # Check if path is within allowed roots
    if ALLOWED_ROOTS:
        is_allowed = any(
            resolved == root or resolved.is_relative_to(root) for root in ALLOWED_ROOTS
        )
        if not is_allowed:
            raise HTTPException(403, "Access denied: Path is outside allowed directories")

    if must_exist and not resolved.exists():
        raise HTTPException(404, f"File not found: {path}")

    return resolved


# In-memory job storage (use Redis/DB in production)
jobs: dict[str, ExtractionJob] = {}

# In-memory log storage for extraction jobs
job_logs: dict[str, list[str]] = {}

# User settings directory
SETTINGS_DIR = Path.home() / ".vltk"
SETTINGS_FILE = SETTINGS_DIR / "settings.json"


# ============================================================================
# Pydantic Models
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

    # NLF options
    nlf_checkpoint: str | None = None
    nlf_smplx_path: str | None = None

    # Segmentation options
    segmentor_path: str | None = None  # Path to SignSegmentor repo
    segmentor_checkpoint: str | None = None  # Path to segmentation model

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


def add_job_log(job_id: str, message: str, level: str = "info"):
    """Add a log message for a job."""
    if job_id not in job_logs:
        job_logs[job_id] = []
    timestamp = datetime.now().strftime("%H:%M:%S")
    job_logs[job_id].append(f"[{timestamp}] [{level.upper()}] {message}")
    # Keep only last 1000 log entries
    if len(job_logs[job_id]) > 1000:
        job_logs[job_id] = job_logs[job_id][-1000:]


class PoseDataRequest(BaseModel):
    """Request for pose data."""

    h5_path: str
    start_frame: int = 0
    end_frame: int | None = None
    format: str = "json"  # json, binary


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
# Unified Annotation Models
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


class DatasetInfo(BaseModel):
    """Dataset information."""

    name: str
    root: str
    splits: list[str]
    total_samples: int
    languages: list[str]
    tasks: list[str]


class QualityMetricsRequest(BaseModel):
    """Request for extraction quality metrics."""

    h5_paths: list[str] = Field(..., description="List of H5 pose file paths to analyze")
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


# ============================================================================
# Video Discovery Endpoints
# ============================================================================


@app.post("/api/videos/discover", response_model=VideoDiscoveryResponse)
async def discover_videos(request: VideoDiscoveryRequest):
    """
    Discover all video files in a directory.

    Returns list of videos with metadata.
    """
    root = Path(request.root_path)
    if not root.exists():
        raise HTTPException(404, f"Path not found: {request.root_path}")
    if not root.is_dir():
        raise HTTPException(400, f"Not a directory: {request.root_path}")

    videos = []
    total_size = 0

    # Build set of extensions for quick lookup
    extensions_set = set(ext.lower() for ext in request.extensions)

    def scan_dir_safe(path: Path, recursive: bool) -> Generator[Path, None, None]:
        """Safely scan directory, handling permission errors gracefully."""
        if recursive:
            # Use os.walk with error handling for recursive scanning
            def handle_error(err: OSError):
                # Silently skip directories we can't access
                pass

            for dirpath, dirnames, filenames in os.walk(path, onerror=handle_error):
                dir_path = Path(dirpath)
                for filename in filenames:
                    if any(filename.lower().endswith(ext) for ext in extensions_set):
                        yield dir_path / filename
        else:
            # Non-recursive: just list the directory
            try:
                for item in path.iterdir():
                    if item.is_file() and any(
                        item.name.lower().endswith(ext) for ext in extensions_set
                    ):
                        yield item
            except PermissionError:
                pass

    for video_path in scan_dir_safe(root, request.recursive):
        try:
            stat = video_path.stat()
            size_mb = stat.st_size / (1024 * 1024)
            total_size += size_mb

            # Get video info (optional, can be slow)
            info = VideoInfo(
                path=str(video_path),
                name=video_path.name,
                size_mb=round(size_mb, 2),
            )

            # Try to get video metadata
            try:
                from vltk.extraction.base import get_video_info

                vinfo = get_video_info(video_path)
                info.fps = vinfo.get("fps")
                info.width = vinfo.get("width")
                info.height = vinfo.get("height")
                info.num_frames = vinfo.get("num_frames")
                if info.fps and info.num_frames:
                    info.duration_sec = info.num_frames / info.fps
            except Exception:
                pass  # Skip metadata extraction if it fails

            videos.append(info)
        except Exception:
            continue  # Skip files we can't access

    return VideoDiscoveryResponse(
        root_path=str(root),
        videos=videos,
        total_count=len(videos),
        total_size_mb=round(total_size, 2),
    )


@app.get("/api/videos/info")
async def get_video_info_endpoint(path: str):
    """Get detailed info about a single video."""
    video_path = validate_path(path, must_exist=True)

    from vltk.extraction.base import get_video_info

    try:
        info = get_video_info(video_path)
        stat = video_path.stat()
        return {
            "path": str(video_path),
            "name": video_path.name,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "fps": info.get("fps"),
            "width": info.get("width"),
            "height": info.get("height"),
            "num_frames": info.get("num_frames"),
            "duration_sec": (
                info["num_frames"] / info["fps"] if info.get("fps") and info["fps"] > 0 else None
            ),
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to get video info: {e}")


# ============================================================================
# Extraction Pipeline Endpoints
# ============================================================================


@app.post("/api/extraction/start", response_model=ExtractionJob)
async def start_extraction(request: ExtractionRequest, background_tasks: BackgroundTasks):
    """
    Start an extraction pipeline job.

    This runs in the background and can be monitored via /api/extraction/status/{job_id}.
    """
    input_path = Path(request.input_path)
    output_root = Path(request.output_root)

    if not input_path.exists():
        raise HTTPException(404, f"Input path not found: {request.input_path}")

    # Create output directory
    output_root.mkdir(parents=True, exist_ok=True)

    # Create job
    job_id = str(uuid.uuid4())[:8]
    job = ExtractionJob(
        job_id=job_id,
        status="pending",
        created_at=datetime.now().isoformat(),
        input_path=str(input_path),
        output_root=str(output_root),
        config=request.config,
    )
    jobs[job_id] = job

    # Start background extraction
    background_tasks.add_task(
        run_extraction_pipeline,
        job_id,
        input_path,
        output_root,
        request.config,
        request.recursive,
        request.video_paths,
    )

    return job


@app.get("/api/extraction/status/{job_id}", response_model=ExtractionJob)
async def get_extraction_status(job_id: str):
    """Get status of an extraction job."""
    if job_id not in jobs:
        raise HTTPException(404, f"Job not found: {job_id}")
    return jobs[job_id]


class ExtractionCancelled(Exception):
    """Exception raised when extraction is cancelled."""

    pass


def check_job_cancelled(job_id: str) -> bool:
    """Check if a job has been cancelled. Returns True if cancelled."""
    if job_id in jobs and jobs[job_id].status == "cancelled":
        return True
    return False


def raise_if_cancelled(job_id: str):
    """Raise ExtractionCancelled if the job has been cancelled."""
    if check_job_cancelled(job_id):
        raise ExtractionCancelled(f"Job {job_id} was cancelled by user")


@app.post("/api/extraction/cancel/{job_id}")
async def cancel_extraction(job_id: str):
    """Cancel an extraction job."""
    if job_id not in jobs:
        raise HTTPException(404, f"Job not found: {job_id}")

    job = jobs[job_id]
    if job.status == "running":
        job.status = "cancelled"
        add_job_log(job_id, "Cancellation requested - stopping at next checkpoint", "warning")

    return {"status": "cancelled", "job_id": job_id}


@app.get("/api/extraction/jobs", response_model=list[ExtractionJob])
async def list_extraction_jobs():
    """List all extraction jobs."""
    return list(jobs.values())


@app.get("/api/extraction/logs/{job_id}")
async def get_extraction_logs(job_id: str, offset: int = 0, limit: int = 100):
    """Get logs for an extraction job."""
    if job_id not in jobs:
        raise HTTPException(404, f"Job not found: {job_id}")

    logs = job_logs.get(job_id, [])
    total = len(logs)

    return {
        "job_id": job_id,
        "logs": logs[offset : offset + limit],
        "total": total,
        "offset": offset,
        "has_more": offset + limit < total,
    }


async def run_extraction_pipeline(
    job_id: str,
    input_path: Path,
    output_root: Path,
    config: ExtractionConfig,
    recursive: bool,
    video_paths: list[str] | None = None,
):
    """
    Run the full extraction pipeline.

    This is executed as a background task.
    """
    job = jobs[job_id]
    job.status = "running"
    job.started_at = datetime.now().isoformat()

    add_job_log(job_id, "Starting extraction pipeline", "info")
    add_job_log(job_id, f"Input path: {input_path}", "info")
    add_job_log(job_id, f"Output root: {output_root}", "info")
    config_msg = (
        f"Config: mediapipe={config.enable_mediapipe}, "
        f"wilor={config.enable_wilor}, nlf={config.enable_nlf}"
    )
    add_job_log(job_id, config_msg, "info")

    try:
        # Use specific video paths if provided, otherwise discover
        if video_paths:
            video_files = [Path(p) for p in video_paths]
            add_job_log(job_id, f"Using {len(video_files)} specified video paths", "info")
        elif input_path.is_file():
            video_files = [input_path]
            add_job_log(job_id, "Processing single video file", "info")
        else:
            extensions = {".mp4", ".mov", ".avi", ".mkv"}
            video_files = []

            add_job_log(job_id, "Scanning directory for videos...", "info")

            def handle_error(err: OSError):
                add_job_log(job_id, f"Permission denied: {err.filename}", "warning")

            if recursive:
                for dirpath, dirnames, filenames in os.walk(input_path, onerror=handle_error):
                    dir_path = Path(dirpath)
                    for filename in filenames:
                        if any(filename.lower().endswith(ext) for ext in extensions):
                            video_files.append(dir_path / filename)
            else:
                try:
                    for item in input_path.iterdir():
                        if item.is_file() and any(
                            item.name.lower().endswith(ext) for ext in extensions
                        ):
                            video_files.append(item)
                except PermissionError:
                    add_job_log(job_id, f"Permission denied accessing {input_path}", "error")

        job.total_videos = len(video_files)
        add_job_log(job_id, f"Found {len(video_files)} videos to process", "info")

        # Create output subdirectories
        poses_dir = output_root / "poses"
        features_dir = output_root / "features"
        segments_dir = output_root / "segments"

        poses_dir.mkdir(exist_ok=True)
        features_dir.mkdir(exist_ok=True)
        segments_dir.mkdir(exist_ok=True)

        add_job_log(job_id, "Output directories created", "info")

        # Process each video
        for i, video_path in enumerate(video_files):
            if job.status == "cancelled":
                add_job_log(job_id, "Job cancelled by user", "warning")
                break

            job.current_video = video_path.name
            job.processed_videos = i

            add_job_log(job_id, f"Processing [{i+1}/{len(video_files)}]: {video_path.name}", "info")

            try:
                await process_single_video(
                    video_path,
                    output_root,
                    config,
                    job,
                    job_id,
                )
                job.successful.append(str(video_path))
                add_job_log(job_id, f"✓ Completed: {video_path.name}", "info")
            except ExtractionCancelled:
                add_job_log(job_id, f"⚠ Cancelled during: {video_path.name}", "warning")
                break
            except Exception as e:
                job.failed.append(
                    {
                        "path": str(video_path),
                        "error": str(e),
                    }
                )
                add_job_log(job_id, f"✗ Failed: {video_path.name} - {str(e)}", "error")

        job.processed_videos = len(job.successful) + len(job.failed)
        job.status = "completed" if job.status != "cancelled" else "cancelled"
        job.completed_at = datetime.now().isoformat()

        if job.status == "cancelled":
            add_job_log(
                job_id,
                f"Pipeline cancelled: {len(job.successful)} completed, {len(job.failed)} failed",
                "warning",
            )
        else:
            add_job_log(
                job_id,
                f"Pipeline finished: {len(job.successful)} successful, {len(job.failed)} failed",
                "info",
            )

    except ExtractionCancelled:
        job.status = "cancelled"
        job.completed_at = datetime.now().isoformat()
        add_job_log(job_id, "Pipeline cancelled by user", "warning")
    except Exception as e:
        job.status = "failed"
        job.failed.append({"path": "pipeline", "error": str(e)})
        job.completed_at = datetime.now().isoformat()
        add_job_log(job_id, f"Pipeline error: {str(e)}", "error")


async def process_single_video(
    video_path: Path,
    output_root: Path,
    config: ExtractionConfig,
    job: ExtractionJob,
    job_id: str = "",
):
    """Process a single video through the extraction pipeline."""
    video_stem = video_path.stem

    poses_dir = output_root / "poses"
    features_dir = output_root / "features"
    segments_dir = output_root / "segments"

    # Check for cancellation before starting
    raise_if_cancelled(job_id)

    # Get video info for progress tracking
    job.video_start_time = datetime.now().isoformat()
    job.current_frame = 0
    job.total_frames = 0
    job.stage_errors = {}

    # Determine which stages will run
    active_stages = []
    if config.enable_mediapipe:
        active_stages.append("mediapipe")
    if config.enable_wilor:
        active_stages.append("wilor")
    active_stages.append("features")  # Always run if prerequisites exist
    if config.enable_segmentation:
        active_stages.append("segmentation")

    job.stages = active_stages
    job.stage_index = 0

    # Initialize stage statuses
    job.stage_statuses = {
        stage: StageStatus(name=stage, status="pending") for stage in active_stages
    }

    try:
        from vltk.extraction.base import get_video_info as get_vid_info

        video_info = get_vid_info(video_path)
        job.total_frames = video_info.get("num_frames", 0)
        add_job_log(
            job_id,
            f"  → Video info: {job.total_frames} frames at {video_info.get('fps', 25):.1f} fps",
            "info",
        )
    except Exception as e:
        add_job_log(job_id, f"  → Could not get video info: {e}", "warning")

    # Stage 1: MediaPipe extraction
    if config.enable_mediapipe:
        stage_name = "mediapipe"
        job.current_stage = "MediaPipe extraction"
        job.stage_index = job.stages.index(stage_name) if stage_name in job.stages else 0

        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].status = "running"
            job.stage_statuses[stage_name].start_time = datetime.now().isoformat()

        mediapipe_path = poses_dir / f"{video_stem}_mediapipe.h5"

        if not config.skip_existing or not mediapipe_path.exists():
            add_job_log(job_id, "  → Running MediaPipe extraction...", "info")
            try:
                from vltk.extraction.mediapipe import MediaPipeConfig, MediaPipeExtractor

                mp_config = MediaPipeConfig(
                    device=config.device,
                    enable_hands=config.mediapipe_hands,
                    enable_face=config.mediapipe_face,
                    compress=config.compress,
                )
                extractor = MediaPipeExtractor(mp_config)
                try:
                    extractor.extract_from_video(video_path, mediapipe_path)
                    add_job_log(job_id, f"  → MediaPipe output: {mediapipe_path}", "info")
                    if stage_name in job.stage_statuses:
                        job.stage_statuses[stage_name].status = "completed"
                finally:
                    extractor.close()
            except Exception as e:
                job.stage_errors[stage_name] = str(e)
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "failed"
                    job.stage_statuses[stage_name].error = str(e)
                add_job_log(job_id, f"  → MediaPipe error: {e}", "error")
        else:
            add_job_log(job_id, f"  → Skipping MediaPipe (exists): {mediapipe_path.name}", "info")
            if stage_name in job.stage_statuses:
                job.stage_statuses[stage_name].status = "skipped"

        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].end_time = datetime.now().isoformat()

    # Check for cancellation between stages
    raise_if_cancelled(job_id)

    # Stage 2: WiLoR extraction
    if config.enable_wilor:
        stage_name = "wilor"
        job.current_stage = "WiLoR extraction"
        job.stage_index = job.stages.index(stage_name) if stage_name in job.stages else 1

        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].status = "running"
            job.stage_statuses[stage_name].start_time = datetime.now().isoformat()

        wilor_path = poses_dir / f"{video_stem}_wilor.h5"

        if not config.skip_existing or not wilor_path.exists():
            add_job_log(job_id, "  → Running WiLoR extraction...", "info")
            try:
                from vltk.extraction.wilor import WiLoRConfig, WiLoRExtractor

                wilor_config = WiLoRConfig(
                    device=config.device,
                    checkpoint_path=config.wilor_checkpoint,
                    detector_path=config.wilor_detector,
                    compress=config.compress,
                )
                extractor = WiLoRExtractor(wilor_config)
                extractor.extract_from_video(video_path, wilor_path)
                add_job_log(job_id, f"  → WiLoR output: {wilor_path}", "info")
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "completed"
            except ImportError as e:
                job.stage_errors[stage_name] = f"Not available: {e}"
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "failed"
                    job.stage_statuses[stage_name].error = str(e)
                add_job_log(job_id, f"  → WiLoR not available: {e}", "warning")
            except Exception as e:
                job.stage_errors[stage_name] = str(e)
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "failed"
                    job.stage_statuses[stage_name].error = str(e)
                add_job_log(job_id, f"  → WiLoR error: {e}", "error")
        else:
            add_job_log(job_id, f"  → Skipping WiLoR (exists): {wilor_path.name}", "info")
            if stage_name in job.stage_statuses:
                job.stage_statuses[stage_name].status = "skipped"

        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].end_time = datetime.now().isoformat()

    # Check for cancellation between stages
    raise_if_cancelled(job_id)

    # Stage 3: Feature computation (angles, HaMeR)
    stage_name = "features"
    job.current_stage = "Feature computation"
    job.stage_index = job.stages.index(stage_name) if stage_name in job.stages else 2

    if stage_name in job.stage_statuses:
        job.stage_statuses[stage_name].status = "running"
        job.stage_statuses[stage_name].start_time = datetime.now().isoformat()

    angles_dir = features_dir / "angles"
    hamer_dir = features_dir / "hamer"
    angles_dir.mkdir(exist_ok=True)
    hamer_dir.mkdir(exist_ok=True)

    angles_path = angles_dir / f"{video_stem}.pt"
    hamer_path = hamer_dir / f"{video_stem}.lzma"

    # Check if we have both MediaPipe and WiLoR outputs
    mediapipe_path = poses_dir / f"{video_stem}_mediapipe.h5"
    wilor_path = poses_dir / f"{video_stem}_wilor.h5"

    features_computed = False
    if mediapipe_path.exists() and wilor_path.exists():
        if not config.skip_existing or not (angles_path.exists() and hamer_path.exists()):
            add_job_log(job_id, "  → Computing angle and HaMeR features...", "info")
            try:
                from vltk.processing.features import load_features_from_h5, save_features

                angle_features, hamer_features = load_features_from_h5(
                    mediapipe_path=mediapipe_path,
                    wilor_path=wilor_path,
                )

                save_features(
                    angle_features=angle_features,
                    hamer_features=hamer_features,
                    angles_path=angles_path,
                    hamer_path=hamer_path,
                )

                feature_msg = (
                    f"  → Features: angles={angle_features.shape}, "
                    f"hamer={hamer_features.shape}"
                )
                add_job_log(job_id, feature_msg, "info")
                features_computed = True
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "completed"
            except Exception as e:
                job.stage_errors[stage_name] = str(e)
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "failed"
                    job.stage_statuses[stage_name].error = str(e)
                add_job_log(job_id, f"  → Feature computation error: {e}", "warning")
        else:
            add_job_log(
                job_id,
                f"  → Skipping features (exist): {angles_path.name}, {hamer_path.name}",
                "info",
            )
            features_computed = True
            if stage_name in job.stage_statuses:
                job.stage_statuses[stage_name].status = "skipped"
    else:
        missing = []
        if not mediapipe_path.exists():
            missing.append("MediaPipe")
        if not wilor_path.exists():
            missing.append("WiLoR")
        job.stage_errors[stage_name] = f"Missing prerequisites: {', '.join(missing)}"
        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].status = "skipped"
            job.stage_statuses[stage_name].error = f"Missing: {', '.join(missing)}"
        add_job_log(job_id, f"  → Skipping features (missing: {', '.join(missing)})", "warning")

    if stage_name in job.stage_statuses:
        job.stage_statuses[stage_name].end_time = datetime.now().isoformat()

    # Check for cancellation between stages
    raise_if_cancelled(job_id)

    # Stage 4: Segmentation
    if config.enable_segmentation:
        stage_name = "segmentation"
        job.current_stage = "Segmentation"
        job.stage_index = job.stages.index(stage_name) if stage_name in job.stages else 3

        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].status = "running"
            job.stage_statuses[stage_name].start_time = datetime.now().isoformat()

        segment_path = segments_dir / f"{video_stem}.eaf"

        if features_computed and angles_path.exists() and hamer_path.exists():
            if not config.skip_existing or not segment_path.exists():
                add_job_log(job_id, "  → Running sign segmentation...", "info")
                try:
                    from vltk.segmentation import SignSegmenter, postprocess_segments
                    from vltk.segmentation.segmenter import _find_segmentor_path

                    # Initialize segmenter with configurable path
                    segmentor_path = config.segmentor_path
                    segmenter = SignSegmenter(
                        device=config.device,
                        segmentor_path=segmentor_path,
                    )

                    # Find model checkpoint
                    model_path = None

                    # Check user-specified checkpoint first
                    if config.segmentor_checkpoint:
                        checkpoint_path = Path(config.segmentor_checkpoint)
                        if checkpoint_path.exists():
                            model_path = checkpoint_path
                        else:
                            ckpt_msg = f"  → Checkpoint not found: {config.segmentor_checkpoint}"
                            add_job_log(job_id, ckpt_msg, "warning")

                    # Try to find checkpoint in known locations
                    if model_path is None:
                        resolved_path = _find_segmentor_path(segmentor_path)
                        checkpoint_dirs = []

                        if resolved_path:
                            checkpoint_dirs.append(resolved_path / "checkpoints")

                        # Also check common locations
                        checkpoint_dirs.extend(
                            [
                                Path("/vol/research/extol/SignSegmentor/checkpoints"),
                                Path.home() / "Projects" / "SignSegmentor" / "checkpoints",
                            ]
                        )

                        for ckpt_dir in checkpoint_dirs:
                            if ckpt_dir.exists():
                                ckpt_files = list(ckpt_dir.glob("**/*.ckpt"))
                                if ckpt_files:
                                    model_path = ckpt_files[0]
                                    add_job_log(
                                        job_id, f"  → Found checkpoint: {model_path}", "info"
                                    )
                                    break

                    if model_path:
                        segmenter.load_model(model_path)

                        # Run segmentation
                        segments = segmenter.segment_from_files(
                            angle_path=angles_path,
                            hamer_path=hamer_path,
                            fps=25.0,
                            min_segment_duration=0.1,
                        )

                        # Post-process segments
                        segments = postprocess_segments(segments, merge_threshold=0.15)

                        # Save as ELAN file
                        segments.to_elan(segment_path, video_path=video_path)

                        seg_msg = f"  → Segmented: {len(segments)} segments → {segment_path.name}"
                        add_job_log(job_id, seg_msg, "info")
                        if stage_name in job.stage_statuses:
                            job.stage_statuses[stage_name].status = "completed"
                    else:
                        error_msg = (
                            "No model checkpoint found. "
                            "Set VLTK_SEGMENTOR_PATH or configure segmentor_checkpoint."
                        )
                        job.stage_errors[stage_name] = error_msg
                        if stage_name in job.stage_statuses:
                            job.stage_statuses[stage_name].status = "skipped"
                            job.stage_statuses[stage_name].error = error_msg
                        add_job_log(job_id, f"  → Segmentation skipped: {error_msg}", "warning")
                except ImportError as e:
                    job.stage_errors[stage_name] = f"Not available: {e}"
                    if stage_name in job.stage_statuses:
                        job.stage_statuses[stage_name].status = "failed"
                        job.stage_statuses[stage_name].error = str(e)
                    add_job_log(job_id, f"  → Segmentation not available: {e}", "warning")
                except RuntimeError as e:
                    # Specific error from SignSegmenter about missing path
                    job.stage_errors[stage_name] = str(e)
                    if stage_name in job.stage_statuses:
                        job.stage_statuses[stage_name].status = "failed"
                        job.stage_statuses[stage_name].error = str(e)
                    add_job_log(job_id, f"  → Segmentation error: {e}", "error")
                except Exception as e:
                    job.stage_errors[stage_name] = str(e)
                    if stage_name in job.stage_statuses:
                        job.stage_statuses[stage_name].status = "failed"
                        job.stage_statuses[stage_name].error = str(e)
                    add_job_log(job_id, f"  → Segmentation error: {e}", "error")
            else:
                add_job_log(
                    job_id, f"  → Skipping segmentation (exists): {segment_path.name}", "info"
                )
                if stage_name in job.stage_statuses:
                    job.stage_statuses[stage_name].status = "skipped"
        else:
            error_msg = "Features not available"
            job.stage_errors[stage_name] = error_msg
            if stage_name in job.stage_statuses:
                job.stage_statuses[stage_name].status = "skipped"
                job.stage_statuses[stage_name].error = error_msg
            add_job_log(job_id, "  → Segmentation skipped: features not available", "warning")

        if stage_name in job.stage_statuses:
            job.stage_statuses[stage_name].end_time = datetime.now().isoformat()


# ============================================================================
# Pose Data Endpoints
# ============================================================================


@app.get("/api/poses/load")
async def load_poses(
    path: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    subsample: int = 1,
):
    """
    Load pose data from H5 file.

    Returns pose keypoints as JSON for visualization.
    """
    h5_path = validate_path(path, must_exist=True)

    from vltk.io.h5 import get_h5_metadata, load_poses_h5

    try:
        metadata = get_h5_metadata(h5_path)
        poses = load_poses_h5(h5_path)

        # Slice if requested
        if end_frame is not None:
            poses = poses[start_frame:end_frame]
        else:
            poses = poses[start_frame:]

        # Subsample if requested
        if subsample > 1:
            poses = poses[::subsample]

        return {
            "metadata": metadata,
            "num_frames": poses.num_frames,
            "num_keypoints": poses.num_keypoints,
            "fps": poses.fps,
            "format": poses.format,
            "data": poses.data.tolist(),
            "confidence": poses.confidence.tolist() if poses.confidence is not None else None,
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to load poses: {e}")


@app.get("/api/poses/metadata")
async def get_poses_metadata(path: str):
    """Get metadata from an H5 pose file."""
    h5_path = validate_path(path, must_exist=True)

    from vltk.io.h5 import get_h5_metadata

    try:
        return get_h5_metadata(h5_path)
    except Exception as e:
        raise HTTPException(500, f"Failed to get metadata: {e}")


@app.get("/api/poses/frame")
async def get_pose_frame(
    path: str,
    frame: int,
):
    """Get pose data for a single frame."""
    h5_path = validate_path(path, must_exist=True)

    from vltk.io.h5 import load_poses_h5

    try:
        poses = load_poses_h5(h5_path)

        if frame < 0 or frame >= poses.num_frames:
            raise HTTPException(400, f"Frame {frame} out of range [0, {poses.num_frames})")

        return {
            "frame": frame,
            "time": frame / poses.fps if poses.fps > 0 else 0.0,
            "data": poses.data[frame].tolist(),
            "confidence": (
                poses.confidence[frame].tolist() if poses.confidence is not None else None
            ),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to get frame: {e}")


# ============================================================================
# Segmentation Endpoints
# ============================================================================


@app.post("/api/segments/detect")
async def detect_segments(request: SegmentationRequest):
    """
    Run automatic segmentation on pre-extracted features.
    """
    from vltk.segmentation import segment_video

    try:
        segments = segment_video(
            angle_path=request.angle_features_path,
            hamer_path=request.hamer_features_path,
            model_path=request.model_path,
            fps=request.fps,
            min_segment_duration=request.min_segment_duration,
        )

        return {
            "segments": [
                SegmentData(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in segments
            ],
            "count": len(segments),
        }
    except Exception as e:
        raise HTTPException(500, f"Segmentation failed: {e}")


@app.post("/api/segments/evaluate")
async def evaluate_segments(request: SegmentationEvalRequest):
    """
    Evaluate segmentation predictions against ground truth.
    """
    from vltk.io.elan import read_eaf
    from vltk.metrics.segmentation import segmentation_metrics

    try:
        predictions = read_eaf(request.predictions_path)
        references = read_eaf(request.references_path)

        metrics = segmentation_metrics(
            predictions,
            references,
            tolerance_sec=request.tolerance_sec,
        )

        return metrics
    except Exception as e:
        raise HTTPException(500, f"Evaluation failed: {e}")


@app.get("/api/segments/load")
async def load_segments(path: str):
    """Load segments from ELAN file."""
    eaf_path = validate_path(path, must_exist=True)

    from vltk.io.elan import get_eaf_metadata, read_eaf

    try:
        metadata = get_eaf_metadata(eaf_path)
        segments = read_eaf(eaf_path)

        return {
            "metadata": metadata,
            "tiers": segments.tiers,
            "segments": [
                SegmentData(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in segments
            ],
            "count": len(segments),
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to load segments: {e}")


@app.post("/api/segments/export")
async def export_segments(
    segments: list[SegmentData],
    output_path: str,
    video_path: str | None = None,
):
    """Export segments to ELAN format."""
    from vltk.data.core import Segment, SegmentList

    try:
        segment_list = SegmentList(
            [
                Segment(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in segments
            ]
        )

        segment_list.to_elan(output_path, video_path=video_path)

        return {"status": "success", "path": output_path}
    except Exception as e:
        raise HTTPException(500, f"Export failed: {e}")


# ============================================================================
# Dataset Endpoints
# ============================================================================

# User-connected datasets are stored in ~/.vltk/connections.json
CONNECTIONS_FILE = SETTINGS_DIR / "connections.json"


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


def _load_connections() -> dict[str, DatasetConnection]:
    """Load user dataset connections from disk."""
    try:
        if CONNECTIONS_FILE.exists():
            with open(CONNECTIONS_FILE) as f:
                data = json.load(f)
                return {k: DatasetConnection(**v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_connections(connections: dict[str, DatasetConnection]) -> None:
    """Save user dataset connections to disk."""
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONNECTIONS_FILE, "w") as f:
        json.dump({k: v.model_dump() for k, v in connections.items()}, f, indent=2)


def _scan_directory_counts(
    video_root: str,
    annotation_root: str | None,
    feature_root: str | None,
) -> tuple[int, int, int]:
    """Scan directories and return file counts."""
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    annotation_exts = {".eaf", ".json", ".csv", ".txt"}
    feature_exts = {".h5", ".hdf5", ".pt", ".npy", ".npz"}

    video_count = 0
    annotation_count = 0
    feature_count = 0

    # Count videos
    video_path = Path(video_root)
    if video_path.exists():
        for ext in video_exts:
            video_count += len(list(video_path.rglob(f"*{ext}")))

    # Count annotations
    if annotation_root:
        ann_path = Path(annotation_root)
        if ann_path.exists():
            for ext in annotation_exts:
                annotation_count += len(list(ann_path.rglob(f"*{ext}")))

    # Count features
    if feature_root:
        feat_path = Path(feature_root)
        if feat_path.exists():
            for ext in feature_exts:
                feature_count += len(list(feat_path.rglob(f"*{ext}")))

    return video_count, annotation_count, feature_count


@app.post("/api/datasets/connect", response_model=ConnectDatasetResponse)
async def connect_dataset(request: ConnectDatasetRequest):
    """
    Connect a new dataset by specifying its root directories.

    Scans the directories to discover available files and saves
    the connection for future use.
    """
    # Validate video root exists
    video_path = Path(request.video_root)
    if not video_path.exists():
        raise HTTPException(404, f"Video root not found: {request.video_root}")
    if not video_path.is_dir():
        raise HTTPException(400, f"Video root is not a directory: {request.video_root}")

    # Scan directories
    video_count, annotation_count, feature_count = _scan_directory_counts(
        request.video_root,
        request.annotation_root,
        request.feature_root,
    )

    if video_count == 0:
        raise HTTPException(400, f"No video files found in: {request.video_root}")

    # Save connection
    connections = _load_connections()
    connections[request.name] = DatasetConnection(
        name=request.name,
        language=request.language,
        video_root=request.video_root,
        annotation_root=request.annotation_root,
        feature_root=request.feature_root,
        video_count=video_count,
        annotation_count=annotation_count,
        feature_count=feature_count,
    )
    _save_connections(connections)

    add_server_log(
        "INFO",
        f"Connected dataset '{request.name}' with {video_count} videos",
        "datasets",
    )

    return ConnectDatasetResponse(
        name=request.name,
        status="connected",
        video_count=video_count,
        annotation_count=annotation_count,
        feature_count=feature_count,
    )


@app.get("/api/datasets/connections")
async def list_dataset_connections() -> dict[str, DatasetConnection]:
    """List all user-connected datasets."""
    return _load_connections()


@app.delete("/api/datasets/connections/{name}")
async def delete_dataset_connection(name: str) -> dict[str, str]:
    """Remove a dataset connection."""
    connections = _load_connections()
    if name not in connections:
        raise HTTPException(404, f"Connection not found: {name}")

    del connections[name]
    _save_connections(connections)

    add_server_log("INFO", f"Removed dataset connection: {name}", "datasets")
    return {"status": "deleted", "name": name}


@app.get("/api/datasets/connections/{name}/videos")
async def get_connected_dataset_videos(
    name: str,
    limit: int = Query(1000, ge=1, le=10000),
):
    """
    Get video files from a user-connected dataset.

    Returns video paths for extraction.
    """
    connections = _load_connections()
    if name not in connections:
        raise HTTPException(404, f"Connection not found: {name}")

    conn = connections[name]
    video_path = Path(conn.video_root)
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    videos = []
    for ext in video_exts:
        for vp in video_path.rglob(f"*{ext}"):
            if len(videos) >= limit:
                break
            try:
                stat = vp.stat()
                videos.append({
                    "path": str(vp),
                    "name": vp.name,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                })
            except (OSError, PermissionError):
                continue

    return {
        "dataset": name,
        "videos": videos[:limit],
        "total_count": conn.video_count,
    }


@app.get("/api/datasets/list", response_model=list[DatasetInfo])
async def list_datasets():
    """List available datasets (both built-in and user-connected)."""
    from vltk.data.datasets import DATASETS

    result = []

    # Built-in datasets
    for name, cls in DATASETS.items():
        result.append(
            DatasetInfo(
                name=name,
                root=str(cls.DEFAULT_VIDEO_ROOT or ""),
                splits=["train", "val", "test"],
                total_samples=0,  # Would need to scan
                languages=cls.LANGUAGES,
                tasks=cls.TASKS,
            )
        )

    # User-connected datasets
    connections = _load_connections()
    for conn in connections.values():
        result.append(
            DatasetInfo(
                name=f"user:{conn.name}",  # Prefix to distinguish
                root=conn.video_root,
                splits=["all"],
                total_samples=conn.video_count,
                languages=[conn.language] if conn.language != "unknown" else [],
                tasks=["exploration"],
            )
        )

    return result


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


@app.get("/api/datasets/{name}/videos")
async def get_dataset_videos(name: str, limit: int = Query(1000, ge=1, le=10000)):
    """
    Get video paths from a dataset for extraction.

    Returns a list of videos that can be used for feature extraction.
    """
    from vltk.data.datasets import DATASETS

    add_server_log("INFO", f"Loading videos from dataset: {name}", "datasets")

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    try:
        dataset_cls = DATASETS[name]

        try:
            dataset = dataset_cls(split="all")
        except Exception as e:
            # Dataset root not available - return empty list
            add_server_log("WARNING", f"Dataset {name} not available: {e}", "datasets")
            return {
                "dataset": name,
                "videos": [],
                "error": f"Dataset not available: {e}",
            }

        videos = []
        seen_paths = set()

        # Iterate through samples to collect unique video paths
        for sample_id in dataset._index[:limit]:
            try:
                sample = dataset._load_sample(sample_id)
                if sample.video_path and sample.video_path.exists():
                    path_str = str(sample.video_path)
                    if path_str not in seen_paths:
                        seen_paths.add(path_str)
                        size_mb = sample.video_path.stat().st_size / (1024 * 1024)
                        videos.append(
                            {
                                "path": path_str,
                                "name": sample.video_path.name,
                                "size_mb": round(size_mb, 2),
                            }
                        )
            except Exception:
                continue

        add_server_log("INFO", f"Found {len(videos)} videos in dataset {name}", "datasets")

        return {
            "dataset": name,
            "videos": videos,
            "total": len(videos),
        }

    except Exception as e:
        add_server_log("ERROR", f"Failed to load dataset videos: {e}", "datasets")
        raise HTTPException(500, f"Failed to load dataset: {e}")


@app.get("/api/datasets/{name}/samples")
async def get_dataset_samples(
    name: str,
    split: str = "all",
    limit: int = 50,
    offset: int = 0,
):
    """Get samples from a dataset."""
    from vltk.data.datasets import DATASETS

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    try:
        dataset_cls = DATASETS[name]

        # Try to instantiate the dataset
        try:
            dataset = dataset_cls(split=split)
        except Exception as e:
            # Dataset root not available
            return {
                "dataset": name,
                "split": split,
                "samples": [],
                "total": 0,
                "error": f"Dataset not available: {e}",
            }

        # Get sample IDs
        total = len(dataset)
        sample_ids = dataset._index[offset : offset + limit]

        samples = []
        for sample_id in sample_ids:
            try:
                sample = dataset._load_sample(sample_id)
                samples.append(
                    SampleInfo(
                        id=sample.id,
                        video_path=str(sample.video_path) if sample.video_path else None,
                        has_video=(
                            sample.video_path is not None and sample.video_path.exists()
                            if sample.video_path
                            else False
                        ),
                        has_poses=sample.poses is not None,
                        num_segments=len(sample.segments) if sample.segments else 0,
                        num_glosses=len(sample.glosses) if sample.glosses else 0,
                        signer_id=sample.signer_id,
                        metadata=sample.metadata or {},
                    )
                )
            except Exception as e:
                # Skip samples that fail to load
                samples.append(
                    SampleInfo(
                        id=sample_id,
                        metadata={"error": str(e)},
                    )
                )

        return {
            "dataset": name,
            "split": split,
            "samples": samples,
            "total": total,
            "offset": offset,
            "limit": limit,
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to load dataset: {e}")


@app.get("/api/datasets/{name}/sample/{sample_id}")
async def get_dataset_sample(name: str, sample_id: str):
    """Get detailed information about a single sample."""
    from vltk.data.datasets import DATASETS

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    try:
        dataset_cls = DATASETS[name]
        dataset = dataset_cls()

        if sample_id not in dataset._index:
            raise HTTPException(404, f"Sample not found: {sample_id}")

        sample = dataset._load_sample(sample_id)

        return {
            "id": sample.id,
            "dataset": name,
            "video_path": str(sample.video_path) if sample.video_path else None,
            "has_video": (
                sample.video_path is not None and sample.video_path.exists()
                if sample.video_path
                else False
            ),
            "signer_id": sample.signer_id,
            "glosses": sample.glosses[:100] if sample.glosses else [],  # Limit glosses
            "segments": [
                SegmentData(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in (sample.segments[:200] if sample.segments else [])  # Limit segments
            ],
            "num_total_segments": len(sample.segments) if sample.segments else 0,
            "num_total_glosses": len(sample.glosses) if sample.glosses else 0,
            "metadata": sample.metadata or {},
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Failed to load sample: {e}")


@app.get("/api/datasets/{name}/vocabulary")
async def get_dataset_vocabulary(
    name: str,
    limit: int = 100,
):
    """Get vocabulary statistics for a dataset."""
    from collections import Counter

    from vltk.data.datasets import DATASETS

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    try:
        dataset_cls = DATASETS[name]
        dataset = dataset_cls()

        # Collect all glosses
        all_glosses = []
        for i, sample_id in enumerate(dataset._index[:500]):  # Limit to first 500 samples
            try:
                sample = dataset._load_sample(sample_id)
                if sample.glosses:
                    all_glosses.extend(sample.glosses)
            except Exception:
                continue

        counter = Counter(all_glosses)

        return {
            "dataset": name,
            "total_tokens": len(all_glosses),
            "vocabulary_size": len(counter),
            "frequencies": dict(counter.most_common(limit)),
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to get vocabulary: {e}")


class GlossExample(BaseModel):
    """Example of a gloss occurrence."""

    sample_id: str
    video_path: str | None = None
    start: float
    end: float
    label: str
    tier: str
    context: list[str] = Field(default_factory=list)  # Surrounding glosses


@app.get("/api/datasets/{name}/gloss/{gloss}/examples")
async def get_gloss_examples(
    name: str,
    gloss: str,
    limit: int = 20,
):
    """Find examples of a specific gloss in the dataset."""
    from vltk.data.datasets import DATASETS

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    try:
        dataset_cls = DATASETS[name]
        dataset = dataset_cls()

        examples = []
        gloss_lower = gloss.lower()

        for sample_id in dataset._index:
            if len(examples) >= limit:
                break

            try:
                sample = dataset._load_sample(sample_id)
                if not sample.segments:
                    continue

                # Find matching segments
                for i, seg in enumerate(sample.segments):
                    if seg.label and seg.label.lower() == gloss_lower:
                        # Get context (surrounding glosses)
                        context = []
                        for j in range(max(0, i - 2), min(len(sample.segments), i + 3)):
                            if j != i and sample.segments[j].label:
                                context.append(sample.segments[j].label)

                        examples.append(
                            GlossExample(
                                sample_id=sample.id,
                                video_path=str(sample.video_path) if sample.video_path else None,
                                start=seg.start,
                                end=seg.end,
                                label=seg.label,
                                tier=seg.tier,
                                context=context[:4],  # Limit context
                            )
                        )

                        if len(examples) >= limit:
                            break
            except Exception:
                continue

        return {
            "dataset": name,
            "gloss": gloss,
            "count": len(examples),
            "examples": examples,
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to find examples: {e}")


# ============================================================================
# Dataset-based Linguistic Analysis Endpoints
# ============================================================================
# These endpoints provide convenient access to linguistic analysis functions
# using dataset names instead of file paths.


def _load_dataset_segments(
    name: str, max_samples: int = 500
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """
    Load segments from a dataset for linguistic analysis.

    Returns:
        Tuple of (segments_by_file, signer_ids)
    """
    from vltk.data.datasets import DATASETS

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    try:
        dataset_cls = DATASETS[name]
        dataset = dataset_cls()
    except Exception as e:
        raise HTTPException(500, f"Dataset not available: {e}")

    segments_by_file = {}
    signer_ids = {}

    for i, sample_id in enumerate(dataset._index[:max_samples]):
        try:
            sample = dataset._load_sample(sample_id)
            if sample.segments:
                segments_by_file[sample.id] = sample.segments
                if sample.signer_id:
                    signer_ids[sample.id] = sample.signer_id
        except Exception:
            continue

    if not segments_by_file:
        raise HTTPException(400, f"No segments found in dataset: {name}")

    return segments_by_file, signer_ids


@app.get("/api/datasets/{name}/analysis/concordance")
async def get_dataset_concordance(
    name: str,
    gloss: str = Query(..., description="Target gloss to search for"),
    context_window: int = Query(5, ge=1, le=20, description="Context window size"),
    max_samples: int = Query(500, ge=1, le=2000, description="Max samples to analyze"),
):
    """
    Build a concordance (KWIC) view for a target gloss in a dataset.

    Shows each occurrence with surrounding context for linguistic analysis.
    """
    from vltk.analysis.linguistic import build_concordance

    segments_by_file, signer_ids = _load_dataset_segments(name, max_samples)

    concordance_lines = build_concordance(
        segments_by_file=segments_by_file,
        target_gloss=gloss,
        context_window=context_window,
        case_sensitive=False,
        signer_ids=signer_ids,
    )

    return {
        "dataset": name,
        "gloss": gloss,
        "context_window": context_window,
        "total_occurrences": len(concordance_lines),
        "entries": [
            {
                "sample_id": line.file_id,
                "left_context": line.left_context,
                "target": line.gloss,
                "right_context": line.right_context,
                "start_time": line.start_time,
                "end_time": line.end_time,
                "duration": line.duration,
                "tier": line.tier,
                "signer_id": line.signer_id,
            }
            for line in concordance_lines[:200]  # Limit results
        ],
    }


@app.get("/api/datasets/{name}/analysis/ngrams")
async def get_dataset_ngrams(
    name: str,
    n: int = Query(2, ge=2, le=6, description="N-gram size"),
    min_freq: int = Query(2, ge=1, description="Minimum frequency"),
    max_ngrams: int = Query(100, ge=1, le=500, description="Max n-grams to return"),
    max_samples: int = Query(500, ge=1, le=2000, description="Max samples to analyze"),
):
    """
    Extract frequent n-grams (sign sequences) from a dataset.

    Useful for identifying common sign combinations and phrases.
    """
    from vltk.analysis.linguistic import extract_ngrams

    segments_by_file, _ = _load_dataset_segments(name, max_samples)

    ngrams = extract_ngrams(
        segments_by_file=segments_by_file,
        n=n,
        min_frequency=min_freq,
        max_ngrams=max_ngrams,
        include_examples=True,
    )

    # Count total n-grams before filtering
    total_ngrams = sum(ng.count for ng in ngrams)

    return {
        "dataset": name,
        "n": n,
        "min_freq": min_freq,
        "total_ngrams": total_ngrams,
        "ngrams": [
            {
                "ngram": list(ng.glosses),
                "frequency": ng.count,
                "examples": ng.examples[:3],  # Limit examples
            }
            for ng in ngrams
        ],
    }


@app.get("/api/datasets/{name}/analysis/cooccurrence")
async def get_dataset_cooccurrence(
    name: str,
    gloss: str = Query(..., description="Target gloss to analyze"),
    window_size: int = Query(3, ge=1, le=10, description="Context window size"),
    min_freq: int = Query(2, ge=1, description="Minimum co-occurrence frequency"),
    max_samples: int = Query(500, ge=1, le=2000, description="Max samples to analyze"),
):
    """
    Analyze co-occurrence patterns for a target gloss in a dataset.

    Returns glosses that frequently appear near the target.
    """
    from collections import Counter

    from vltk.analysis.linguistic import analyze_cooccurrence

    segments_by_file, _ = _load_dataset_segments(name, max_samples)

    result = analyze_cooccurrence(
        segments_by_file=segments_by_file,
        target_gloss=gloss,
        window_size=window_size,
        case_sensitive=False,
    )

    # Filter by min frequency and sort
    cooccurrences = [
        {"gloss1": gloss, "gloss2": collocate, "count": count}
        for collocate, count in result.top_collocates(100)
        if count >= min_freq
    ]

    return {
        "dataset": name,
        "target_gloss": gloss,
        "window_size": window_size,
        "min_freq": min_freq,
        "total_occurrences": result.total_occurrences,
        "total_pairs": len(cooccurrences),
        "cooccurrences": cooccurrences,
        "left_collocates": dict(Counter(result.left_collocates).most_common(20)),
        "right_collocates": dict(Counter(result.right_collocates).most_common(20)),
    }


@app.get("/api/datasets/{name}/analysis/duration")
async def get_dataset_duration_analysis(
    name: str,
    gloss: str | None = Query(None, description="Specific gloss (None = all)"),
    min_occurrences: int = Query(5, ge=1, description="Min occurrences for analysis"),
    max_samples: int = Query(500, ge=1, le=2000, description="Max samples to analyze"),
):
    """
    Analyze sign duration patterns in a dataset.

    Returns statistics about how long signs are held.
    """
    from vltk.analysis.linguistic import analyze_duration_patterns

    segments_by_file, signer_ids = _load_dataset_segments(name, max_samples)

    results = analyze_duration_patterns(
        segments_by_file=segments_by_file,
        gloss=gloss,
        min_occurrences=min_occurrences,
        signer_ids=signer_ids,
    )

    stats = [
        {
            "gloss": analysis.gloss,
            "count": analysis.count,
            "mean_duration": round(analysis.mean_duration, 4),
            "std_duration": round(analysis.std_duration, 4),
            "min_duration": round(analysis.min_duration, 4),
            "max_duration": round(analysis.max_duration, 4),
            "median_duration": round(analysis.median_duration, 4),
            "by_signer": analysis.by_signer,
        }
        for analysis in results.values()
    ]

    # Sort by count
    stats.sort(key=lambda x: -x["count"])

    return {
        "dataset": name,
        "gloss_filter": gloss,
        "total_glosses": len(stats),
        "stats": stats[:100],  # Limit to top 100
    }


@app.get("/api/datasets/{name}/analysis/minimal-pairs")
async def get_dataset_minimal_pairs(
    name: str,
    similarity_threshold: float = Query(0.7, ge=0.5, le=1.0, description="Min similarity"),
    max_pairs: int = Query(50, ge=1, le=200, description="Max pairs to return"),
    max_samples: int = Query(500, ge=1, le=2000, description="Max samples for vocabulary"),
):
    """
    Find potential minimal pairs (signs with similar glosses) in a dataset.

    Uses string similarity as a proxy for phonological similarity.
    """
    from collections import Counter

    from vltk.analysis.linguistic import find_minimal_pairs

    segments_by_file, _ = _load_dataset_segments(name, max_samples)

    # Build vocabulary
    vocab = []
    for segments in segments_by_file.values():
        for seg in segments:
            label = getattr(seg, "label", None) or (
                seg.get("label") if isinstance(seg, dict) else None
            )
            if label:
                vocab.append(label)

    # Get unique glosses that appear at least twice
    gloss_counts = Counter(vocab)
    frequent_glosses = [g for g, c in gloss_counts.items() if c >= 2]

    pairs = find_minimal_pairs(
        vocabulary=frequent_glosses,
        similarity_threshold=similarity_threshold,
        max_pairs=max_pairs,
    )

    return {
        "dataset": name,
        "similarity_threshold": similarity_threshold,
        "vocabulary_size": len(frequent_glosses),
        "total_pairs": len(pairs),
        "pairs": [
            {
                "gloss1": p[0],
                "gloss2": p[1],
                "similarity": round(p[2], 3),
                "distance": round(1 - p[2], 3),
                "difference_type": "edit_distance",
            }
            for p in pairs
        ],
    }


@app.get("/api/datasets/{name}/analysis/cooccurrence-matrix")
async def get_dataset_cooccurrence_matrix(
    name: str,
    top_n: int = Query(30, ge=5, le=100, description="Number of top glosses"),
    window_size: int = Query(2, ge=1, le=5, description="Context window"),
    max_samples: int = Query(500, ge=1, le=2000, description="Max samples to analyze"),
):
    """
    Compute co-occurrence matrix for top glosses in a dataset.

    Returns a matrix showing which signs commonly appear together.
    """
    from vltk.analysis.linguistic import compute_cooccurrence_matrix

    segments_by_file, _ = _load_dataset_segments(name, max_samples)

    result = compute_cooccurrence_matrix(
        segments_by_file=segments_by_file,
        top_n_glosses=top_n,
        window_size=window_size,
    )

    return {
        "dataset": name,
        "top_n": top_n,
        "window_size": window_size,
        "glosses": result["glosses"],
        "matrix": result["matrix"],
        "frequencies": result["frequencies"],
    }


# ============================================================================
# Analysis Endpoints
# ============================================================================


@app.post("/api/analysis/quality", response_model=QualityMetricsResponse)
async def get_quality_metrics(request: QualityMetricsRequest):
    """
    Get extraction quality metrics for processed videos.

    Analyzes H5 pose files to compute detection rates, confidence scores,
    temporal gaps, and per-keypoint quality metrics.
    """
    from vltk.io.h5 import get_h5_metadata, load_poses_h5

    metrics_list = []
    num_successful = 0
    num_failed = 0

    # Aggregated stats for summary
    all_detection_rates = []
    all_confidences = []
    all_gaps = []

    confidence_threshold = 0.5  # Frames below this are "low confidence"

    for h5_path_str in request.h5_paths:
        try:
            h5_path = validate_path(h5_path_str, must_exist=True)

            # Load pose data
            get_h5_metadata(h5_path)
            poses = load_poses_h5(h5_path)

            metrics = VideoQualityMetrics(
                path=str(h5_path),
                format=poses.format,
                num_frames=poses.num_frames,
                fps=poses.fps,
                duration_sec=(
                    poses.duration
                    if hasattr(poses, "duration")
                    else (poses.num_frames / poses.fps if poses.fps else None)
                ),
            )

            # Detection coverage
            if request.check_coverage:
                # Frame has detection if any keypoint is non-zero
                data = poses.data  # Shape: (num_frames, num_keypoints, dims)
                valid_mask = np.any(data != 0, axis=(1, 2))
                metrics.frames_with_detection = int(valid_mask.sum())
                metrics.detection_rate = round(
                    metrics.frames_with_detection / max(poses.num_frames, 1) * 100, 2
                )
                all_detection_rates.append(metrics.detection_rate)

                # Find gaps in detection
                if request.check_temporal:
                    gap_starts = []
                    gap_ends = []
                    in_gap = False
                    gap_start = 0

                    for i, is_valid in enumerate(valid_mask):
                        if not is_valid and not in_gap:
                            in_gap = True
                            gap_start = i
                        elif is_valid and in_gap:
                            in_gap = False
                            gap_ends.append(i - 1)
                            gap_starts.append(gap_start)

                    if in_gap:
                        gap_starts.append(gap_start)
                        gap_ends.append(len(valid_mask) - 1)

                    metrics.num_gaps = len(gap_starts)
                    if gap_starts:
                        gap_lengths = [e - s + 1 for s, e in zip(gap_starts, gap_ends)]
                        metrics.max_gap_frames = max(gap_lengths)
                        # Only store first 10 gaps
                        metrics.gap_locations = list(zip(gap_starts[:10], gap_ends[:10]))
                        all_gaps.extend(gap_lengths)

            # Confidence scores
            if request.check_confidence and poses.confidence is not None:
                conf = poses.confidence
                # Filter out zero/invalid confidence values
                valid_conf = conf[conf > 0]
                if len(valid_conf) > 0:
                    metrics.mean_confidence = round(float(valid_conf.mean()), 4)
                    metrics.min_confidence = round(float(valid_conf.min()), 4)
                    metrics.max_confidence = round(float(valid_conf.max()), 4)
                    all_confidences.append(metrics.mean_confidence)

                    # Count low confidence frames
                    frame_mean_conf = conf.mean(axis=1)
                    metrics.low_confidence_frames = int(
                        (frame_mean_conf < confidence_threshold).sum()
                    )

            # Per-keypoint detection rates
            if request.check_coverage and poses.num_keypoints > 0:
                data = poses.data
                keypoint_rates = {}
                for kp_idx in range(min(poses.num_keypoints, 50)):  # Limit to first 50 keypoints
                    kp_valid = np.any(data[:, kp_idx, :] != 0, axis=1)
                    rate = round(kp_valid.sum() / max(poses.num_frames, 1) * 100, 2)
                    keypoint_rates[f"kp_{kp_idx}"] = rate
                metrics.keypoint_detection_rates = keypoint_rates

            metrics_list.append(metrics)
            num_successful += 1

        except HTTPException as e:
            metrics_list.append(
                VideoQualityMetrics(
                    path=h5_path_str,
                    error=str(e.detail),
                )
            )
            num_failed += 1
        except Exception as e:
            metrics_list.append(
                VideoQualityMetrics(
                    path=h5_path_str,
                    error=str(e),
                )
            )
            num_failed += 1

    # Compute summary statistics
    summary = {
        "files_analyzed": num_successful,
        "files_failed": num_failed,
    }

    if all_detection_rates:
        summary["mean_detection_rate"] = round(np.mean(all_detection_rates), 2)
        summary["min_detection_rate"] = round(min(all_detection_rates), 2)
        summary["max_detection_rate"] = round(max(all_detection_rates), 2)

    if all_confidences:
        summary["mean_confidence"] = round(np.mean(all_confidences), 4)

    if all_gaps:
        summary["total_gaps"] = len(all_gaps)
        summary["mean_gap_length"] = round(np.mean(all_gaps), 1)
        summary["max_gap_length"] = max(all_gaps)

    return QualityMetricsResponse(
        num_files=len(request.h5_paths),
        num_successful=num_successful,
        num_failed=num_failed,
        metrics=metrics_list,
        summary=summary,
    )


@app.get("/api/analysis/vocabulary")
async def get_vocabulary_stats(elan_paths: list[str] = Query(default=[])):
    """Get vocabulary statistics from ELAN files."""
    from collections import Counter

    from vltk.io.elan import read_eaf

    all_labels = []
    for path in elan_paths:
        try:
            segments = read_eaf(path)
            all_labels.extend([s.label for s in segments if s.label])
        except Exception:
            continue

    counter = Counter(all_labels)

    return {
        "total_tokens": len(all_labels),
        "vocabulary_size": len(counter),
        "frequencies": dict(counter.most_common(100)),
    }


# ============================================================================
# Video Streaming Endpoints
# ============================================================================


def get_video_media_type(suffix: str) -> str:
    """Get media type for video file extension."""
    media_types = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }
    return media_types.get(suffix.lower(), "video/mp4")


@app.get("/api/video/stream")
async def stream_video(
    path: str = Query(..., description="Path to the video file"),
    range: str | None = Header(None, alias="Range"),
):
    """
    Stream video file with range request support for seeking.

    Supports HTTP Range requests for efficient video seeking in browsers.
    Returns partial content (206) for range requests, full content (200) otherwise.
    """
    video_path = validate_path(path, must_exist=True)

    valid_extensions = [".mp4", ".mov", ".avi", ".mkv", ".webm"]
    if video_path.suffix.lower() not in valid_extensions:
        raise HTTPException(400, f"Not a video file. Supported: {valid_extensions}")

    file_size = video_path.stat().st_size
    media_type = get_video_media_type(video_path.suffix)

    # Handle range request for video seeking
    if range:
        # Parse range header: "bytes=start-end" or "bytes=start-"
        try:
            range_str = range.replace("bytes=", "")
            range_parts = range_str.split("-")
            start = int(range_parts[0]) if range_parts[0] else 0
            end = int(range_parts[1]) if range_parts[1] else file_size - 1
        except (ValueError, IndexError):
            raise HTTPException(400, "Invalid Range header format")

        # Validate range
        if start >= file_size:
            raise HTTPException(416, "Range not satisfiable")
        end = min(end, file_size - 1)
        chunk_size = end - start + 1

        def iterfile():
            with open(video_path, "rb") as f:
                f.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    read_size = min(remaining, 1024 * 1024)  # 1MB chunks
                    data = f.read(read_size)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_size),
        }

        return StreamingResponse(
            iterfile(),
            status_code=206,
            media_type=media_type,
            headers=headers,
        )

    # No range request - return full file
    return FileResponse(
        video_path,
        media_type=media_type,
        filename=video_path.name,
        headers={"Accept-Ranges": "bytes"},
    )


# ============================================================================
# Feature Detection Endpoints
# ============================================================================

FEATURE_POOLS = [
    "/vol/research/SignFeaturePool/features2",
    "/vol/research/SignFeaturePool/features",
]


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


@app.post("/api/features/detect")
async def detect_features(video_paths: list[str], feature_root: str | None = None):
    """
    Auto-detect extracted features for given videos.

    Looks in standard feature pools or specified root for matching features.
    """
    search_roots = [Path(feature_root)] if feature_root else [Path(p) for p in FEATURE_POOLS]

    results = []

    for video_path in video_paths:
        video_path = Path(video_path)
        video_stem = video_path.stem
        video_name = video_path.name

        detected = DetectedFeatures(
            video_name=video_name,
            video_path=str(video_path),
        )

        # Search each feature root for matching features
        for root in search_roots:
            if not root.exists():
                continue

            # Common naming patterns to search
            patterns = [
                # Direct match by video stem
                (root / f"{video_stem}_mediapipe.h5", "mediapipe"),
                (root / f"{video_stem}_wilor.h5", "wilor"),
                (root / f"{video_stem}_nlf.h5", "nlf"),
                (root / f"{video_stem}_smpl.h5", "smpl"),
                (root / f"{video_stem}.eaf", "segments"),
                # Subdirectory patterns
                (root / "poses" / f"{video_stem}_mediapipe.h5", "mediapipe"),
                (root / "poses" / f"{video_stem}_wilor.h5", "wilor"),
                (root / "poses" / f"{video_stem}_nlf.h5", "nlf"),
                (root / "poses" / f"{video_stem}_smpl.h5", "smpl"),
                (root / "segments" / f"{video_stem}.eaf", "segments"),
                (root / "features" / "angles" / f"{video_stem}.npy", "angles"),
                (root / "features" / "hamer" / f"{video_stem}.npy", "hamer"),
                # BSLCP-style paths with video stem as directory
                (root / video_stem / "mediapipe.h5", "mediapipe"),
                (root / video_stem / "wilor.h5", "wilor"),
                (root / video_stem / "nlf.h5", "nlf"),
                (root / video_stem / "smpl.h5", "smpl"),
                (root / video_stem / "segments.eaf", "segments"),
            ]

            for path, feature_type in patterns:
                if path.exists():
                    setattr(detected, feature_type, str(path))

        results.append(detected)

    return {
        "videos_checked": len(video_paths),
        "features": results,
    }


@app.get("/api/features/scan")
async def scan_feature_directory(root: str):
    """
    Scan a directory for extracted features.

    Returns a mapping of video names to their feature files.
    """
    root_path = Path(root)
    if not root_path.exists():
        raise HTTPException(404, f"Path not found: {root}")

    features_by_video: dict[str, dict[str, str]] = {}

    # Feature file patterns
    patterns = {
        "_mediapipe.h5": "mediapipe",
        "_wilor.h5": "wilor",
        "_nlf.h5": "nlf",
        "_smpl.h5": "smpl",
        ".eaf": "segments",
    }

    def handle_error(err: OSError):
        pass  # Skip directories we can't access

    for dirpath, dirnames, filenames in os.walk(root_path, onerror=handle_error):
        for filename in filenames:
            filepath = Path(dirpath) / filename

            for suffix, feature_type in patterns.items():
                if filename.lower().endswith(suffix):
                    # Extract video stem
                    video_stem = filename[: -len(suffix)] if suffix != ".eaf" else filename[:-4]

                    if video_stem not in features_by_video:
                        features_by_video[video_stem] = {}

                    features_by_video[video_stem][feature_type] = str(filepath)
                    break

    return {
        "root": str(root_path),
        "video_count": len(features_by_video),
        "features": features_by_video,
    }


# ============================================================================
# Utility Endpoints
# ============================================================================


class BatchExportRequest(BaseModel):
    """Request for batch export."""

    elan_paths: list[str]
    output_format: Literal["csv", "json", "parquet"] = "csv"
    output_path: str
    include_metadata: bool = True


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


# ============================================================================
# Batch Processing Endpoints
# ============================================================================


@app.post("/api/batch/export")
async def batch_export_segments(request: BatchExportRequest):
    """
    Export multiple ELAN files to a unified format.

    Useful for creating training datasets or analysis spreadsheets.
    """
    from vltk.io.elan import read_eaf

    all_data = []
    errors = []

    for elan_path in request.elan_paths:
        try:
            path = Path(elan_path)
            if not path.exists():
                errors.append({"path": elan_path, "error": "File not found"})
                continue

            segments = read_eaf(path)

            for seg in segments:
                row = {
                    "file": path.stem,
                    "start": seg.start,
                    "end": seg.end,
                    "duration": seg.duration,
                    "label": seg.label,
                    "tier": seg.tier,
                }
                if request.include_metadata and seg.metadata:
                    row.update(seg.metadata)
                all_data.append(row)

        except Exception as e:
            errors.append({"path": elan_path, "error": str(e)})

    if not all_data:
        raise HTTPException(400, "No data to export")

    output_path = Path(request.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if request.output_format == "csv":
            import csv

            with open(output_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=all_data[0].keys())
                writer.writeheader()
                writer.writerows(all_data)

        elif request.output_format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(all_data, f, indent=2, ensure_ascii=False)

        elif request.output_format == "parquet":
            try:
                import pandas as pd

                df = pd.DataFrame(all_data)
                df.to_parquet(output_path, index=False)
            except ImportError:
                raise HTTPException(400, "pandas required for parquet export")

        return {
            "status": "success",
            "output_path": str(output_path),
            "total_segments": len(all_data),
            "files_processed": len(request.elan_paths) - len(errors),
            "errors": errors,
        }

    except Exception as e:
        raise HTTPException(500, f"Export failed: {e}")


@app.post("/api/batch/statistics", response_model=DatasetStatistics)
async def compute_batch_statistics(elan_paths: list[str]):
    """
    Compute statistics across multiple ELAN files.

    Useful for dataset analysis and quality assessment.
    """
    from collections import Counter

    from vltk.io.elan import read_eaf

    total_segments = 0
    total_duration = 0.0
    all_glosses = []
    tier_counts = Counter()
    num_samples = 0

    for elan_path in elan_paths:
        try:
            segments = read_eaf(elan_path)
            num_samples += 1
            total_segments += len(segments)

            for seg in segments:
                total_duration += seg.duration
                if seg.label:
                    all_glosses.append(seg.label)
                tier_counts[seg.tier] += 1

        except Exception:
            continue

    if num_samples == 0:
        raise HTTPException(400, "No valid files processed")

    gloss_counts = Counter(all_glosses)

    return DatasetStatistics(
        num_samples=num_samples,
        total_segments=total_segments,
        total_duration_sec=round(total_duration, 2),
        vocabulary_size=len(gloss_counts),
        avg_segments_per_sample=round(total_segments / num_samples, 2),
        avg_segment_duration_sec=round(total_duration / max(total_segments, 1), 3),
        tier_counts=dict(tier_counts),
        top_glosses=dict(gloss_counts.most_common(50)),
    )


@app.get("/api/poses/statistics")
async def get_pose_statistics(path: str):
    """
    Get detailed statistics about a pose file.
    """
    h5_path = validate_path(path, must_exist=True)

    from vltk.io.h5 import load_poses_h5

    try:
        poses = load_poses_h5(h5_path)

        # Compute statistics
        data = poses.data
        valid_mask = np.any(data != 0, axis=(1, 2))
        valid_frames = valid_mask.sum()

        velocity = np.diff(data, axis=0)
        velocity_mag = np.linalg.norm(velocity, axis=(1, 2))

        return {
            "path": str(h5_path),
            "format": poses.format,
            "fps": poses.fps,
            "duration_sec": poses.duration,
            "total_frames": poses.num_frames,
            "valid_frames": int(valid_frames),
            "coverage_pct": round(valid_frames / max(poses.num_frames, 1) * 100, 1),
            "num_keypoints": poses.num_keypoints,
            "position_range": {
                "min": data[valid_mask].min().item() if valid_frames > 0 else 0,
                "max": data[valid_mask].max().item() if valid_frames > 0 else 0,
            },
            "velocity": {
                "mean": float(velocity_mag.mean()),
                "max": float(velocity_mag.max()),
                "std": float(velocity_mag.std()),
            },
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to compute statistics: {e}")


# ============================================================================
# Unified Annotations Endpoints
# ============================================================================

# Cache for manifests (5 minute TTL)
import time

_manifest_cache: dict[str, tuple[dict, float]] = {}
MANIFEST_CACHE_TTL = 300  # 5 minutes


def _get_cached_manifest(dataset: str) -> dict | None:
    """Get manifest from cache if fresh, else load and cache."""
    from vltk.config import get_config

    if dataset in _manifest_cache:
        manifest, cached_at = _manifest_cache[dataset]
        if time.time() - cached_at < MANIFEST_CACHE_TTL:
            return manifest

    config = get_config()
    annotation_dir = config.annotation_root / dataset

    if not annotation_dir.exists():
        return None

    manifest_path = annotation_dir / "manifest.json"
    if not manifest_path.exists():
        return None

    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        _manifest_cache[dataset] = (manifest, time.time())
        return manifest
    except Exception:
        return None


@app.get("/api/annotations/datasets", response_model=UnifiedAnnotationsResponse)
async def list_annotation_datasets():
    """
    List all datasets with unified annotations available.

    Returns dataset names, statistics, and available splits.
    """
    from vltk.config import get_config

    config = get_config()
    annotation_root = config.annotation_root

    datasets = []
    if annotation_root.exists():
        for dataset_dir in sorted(annotation_root.iterdir()):
            if dataset_dir.is_dir():
                manifest = _get_cached_manifest(dataset_dir.name)
                if manifest:
                    stats = manifest.get("statistics", {})
                    datasets.append(
                        UnifiedDatasetInfo(
                            name=manifest.get("dataset", dataset_dir.name),
                            total_samples=stats.get("total_samples", 0),
                            unique_glosses=stats.get("unique_glosses", 0),
                            unique_signers=stats.get("unique_signers", 0),
                            tiers=stats.get("tiers", []),
                            samples_by_split=stats.get("samples_by_split", {}),
                            source_format=manifest.get("source_format", "unknown"),
                            version=manifest.get("version", "1.0.0"),
                        )
                    )

    return UnifiedAnnotationsResponse(
        datasets=datasets,
        annotation_root=str(annotation_root),
        total_datasets=len(datasets),
    )


@app.get("/api/annotations/{dataset}/samples")
async def list_annotation_samples(
    dataset: str,
    split: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """
    List samples from a dataset's unified annotations.

    Args:
        dataset: Dataset name
        split: Optional filter by split (train/val/test)
        limit: Maximum samples to return
        offset: Pagination offset
    """
    manifest = _get_cached_manifest(dataset)

    if not manifest:
        raise HTTPException(404, f"No annotations found for dataset: {dataset}")

    samples = manifest.get("samples", [])

    # Filter by split if specified
    if split:
        samples = [s for s in samples if s.get("split") == split]

    total = len(samples)
    samples = samples[offset : offset + limit]

    return {
        "dataset": dataset,
        "split": split,
        "samples": [
            AnnotationSampleSummary(
                sample_id=s["sample_id"],
                split=s.get("split"),
                num_segments=s.get("num_segments", 0),
                duration_sec=s.get("duration_sec"),
                signer_id=s.get("signer_id"),
            )
            for s in samples
        ],
        "total": total,
        "offset": offset,
        "limit": limit,
    }


@app.get(
    "/api/annotations/{dataset}/sample/{sample_id}",
    response_model=UnifiedAnnotationResponse,
)
async def get_annotation_sample(dataset: str, sample_id: str):
    """
    Get full annotation for a specific sample.

    Returns segments in the format expected by the frontend Timeline.
    """
    from vltk.config import get_config
    from vltk.io.annotations import read_unified_annotation

    config = get_config()
    annotation_dir = config.annotation_root / dataset
    annotation_path = annotation_dir / f"{sample_id}.json"

    if not annotation_path.exists():
        raise HTTPException(404, f"Sample not found: {dataset}/{sample_id}")

    try:
        sample = read_unified_annotation(annotation_path)

        # Build segments in frontend-compatible format
        segments = []
        tiers = set()
        if sample.segments:
            for seg in sample.segments:
                segments.append(
                    SegmentData(
                        start=seg.start,
                        end=seg.end,
                        label=seg.label,
                        confidence=seg.confidence,
                        tier=seg.tier,
                    )
                )
                tiers.add(seg.tier)

        return UnifiedAnnotationResponse(
            sample_id=sample.id,
            dataset=sample.dataset or dataset,
            schema_version="1.0.0",
            split=sample.split,
            signer_id=sample.signer_id,
            duration_sec=sample.metadata.get("duration_sec") if sample.metadata else None,
            fps=sample.metadata.get("fps") if sample.metadata else None,
            video_relative_path=(
                sample.metadata.get("video_relative_path") if sample.metadata else None
            ),
            glosses=sample.glosses,
            text=sample.text,
            segments=segments,
            tiers=sorted(list(tiers)),
            metadata=sample.metadata or {},
        )
    except Exception as e:
        raise HTTPException(500, f"Failed to load annotation: {e}")


@app.get("/api/annotations/{dataset}/sample/{sample_id}/segments")
async def get_sample_segments(
    dataset: str,
    sample_id: str,
    tier: str | None = None,
):
    """
    Get just the segments for a sample (lightweight endpoint for Timeline).

    Args:
        dataset: Dataset name
        sample_id: Sample identifier
        tier: Optional filter by tier name
    """
    from vltk.config import get_config
    from vltk.io.annotations import read_unified_annotation

    config = get_config()
    annotation_path = config.annotation_root / dataset / f"{sample_id}.json"

    if not annotation_path.exists():
        raise HTTPException(404, f"Sample not found: {dataset}/{sample_id}")

    try:
        sample = read_unified_annotation(annotation_path)

        segments = []
        tiers_found = set()
        if sample.segments:
            for seg in sample.segments:
                if tier is None or seg.tier == tier:
                    segments.append(
                        SegmentData(
                            start=seg.start,
                            end=seg.end,
                            label=seg.label,
                            confidence=seg.confidence,
                            tier=seg.tier,
                        )
                    )
                tiers_found.add(seg.tier)

        return {
            "sample_id": sample_id,
            "dataset": dataset,
            "segments": segments,
            "tiers": sorted(list(tiers_found)),
            "count": len(segments),
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to load segments: {e}")


@app.post("/api/annotations/cache/clear")
async def clear_annotation_cache():
    """Clear the annotation manifest cache."""
    _manifest_cache.clear()
    return {"status": "cleared", "message": "Annotation cache cleared"}


# ============================================================================
# Research Utilities Endpoints
# ============================================================================


class VocabularyMappingRequest(BaseModel):
    """Request for vocabulary mapping creation."""

    elan_paths: list[str]
    min_frequency: int = 1
    special_tokens: list[str] | None = Field(
        default_factory=lambda: ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    )


@app.post("/api/research/vocabulary-mapping")
async def create_vocabulary_mapping(request: VocabularyMappingRequest):
    """
    Create vocabulary mapping from ELAN files for ML training.

    Returns gloss-to-id and id-to-gloss mappings suitable for
    sequence-to-sequence models.
    """
    from vltk.utils.research import create_vocabulary_mapping

    try:
        mapping = create_vocabulary_mapping(
            elan_files=request.elan_paths,
            min_frequency=request.min_frequency,
            special_tokens=request.special_tokens,
        )
        return mapping
    except Exception as e:
        raise HTTPException(500, f"Failed to create vocabulary mapping: {e}")


class DatasetComparisonRequest(BaseModel):
    """Request for dataset comparison."""

    dataset1_paths: list[str]
    dataset2_paths: list[str]
    dataset1_name: str = "Dataset 1"
    dataset2_name: str = "Dataset 2"


@app.post("/api/research/compare-datasets")
async def compare_datasets_endpoint(request: DatasetComparisonRequest):
    """
    Compare two datasets by vocabulary overlap and statistics.

    Useful for understanding domain differences and transfer learning potential.
    """
    from vltk.utils.research import compare_vocabularies, compute_dataset_statistics

    try:
        stats1 = compute_dataset_statistics(
            request.dataset1_paths,
            name=request.dataset1_name,
        )
        stats2 = compute_dataset_statistics(
            request.dataset2_paths,
            name=request.dataset2_name,
        )

        comparison = compare_vocabularies(stats1, stats2)

        return {
            "dataset1_stats": stats1.to_dict(),
            "dataset2_stats": stats2.to_dict(),
            "comparison": comparison,
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to compare datasets: {e}")


@app.get("/api/research/pose-coverage")
async def get_pose_coverage(path: str):
    """
    Analyze pose coverage in a pose file.

    Returns statistics about detection rate, gaps, and quality.
    """
    from vltk.utils.research import compute_pose_coverage

    pose_path = validate_path(path, must_exist=True)

    try:
        coverage = compute_pose_coverage(pose_path)
        return coverage
    except Exception as e:
        raise HTTPException(500, f"Failed to compute coverage: {e}")


class GlossSearchRequest(BaseModel):
    """Request for gloss search."""

    gloss: str
    elan_paths: list[str]
    max_examples: int = 20
    context_window: int = 2


@app.post("/api/research/find-gloss-examples")
async def find_gloss_examples_endpoint(request: GlossSearchRequest):
    """
    Find examples of a specific gloss across multiple ELAN files.

    Returns timing information and surrounding context for each occurrence.
    """
    from vltk.utils.research import find_gloss_examples

    try:
        examples = find_gloss_examples(
            gloss=request.gloss,
            elan_files=request.elan_paths,
            max_examples=request.max_examples,
            context_window=request.context_window,
        )

        return {
            "gloss": request.gloss,
            "num_examples": len(examples),
            "examples": examples,
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to find examples: {e}")


class ExportTrainingDataRequest(BaseModel):
    """Request for training data export."""

    elan_paths: list[str]
    output_path: str
    format: Literal["csv", "json", "jsonl"] = "csv"
    include_context: bool = True
    context_window: int = 2


@app.post("/api/research/export-training-data")
async def export_training_data(request: ExportTrainingDataRequest):
    """
    Export segments for ML training.

    Creates a dataset file with all segments, labels, and optional context.
    """
    from vltk.utils.research import export_segments_for_training

    try:
        output = export_segments_for_training(
            elan_files=request.elan_paths,
            output_path=request.output_path,
            format=request.format,
            include_context=request.include_context,
            context_window=request.context_window,
        )

        return {
            "status": "success",
            "output_path": str(output),
            "num_files_processed": len(request.elan_paths),
        }
    except Exception as e:
        raise HTTPException(500, f"Export failed: {e}")


@app.get("/api/research/dataset-statistics")
async def get_dataset_statistics(elan_paths: list[str] = Query(default=[])):
    """
    Compute comprehensive statistics for a dataset.
    """
    from vltk.utils.research import compute_dataset_statistics

    if not elan_paths:
        raise HTTPException(400, "No ELAN paths provided")

    try:
        stats = compute_dataset_statistics(elan_paths)
        return stats.to_dict()
    except Exception as e:
        raise HTTPException(500, f"Failed to compute statistics: {e}")


# ============================================================================
# Linguistic Analysis Endpoints
# ============================================================================


class ConcordanceRequest(BaseModel):
    """Request for concordance (KWIC) view."""

    elan_paths: list[str]
    target_gloss: str
    context_window: int = 5
    case_sensitive: bool = False


@app.post("/api/linguistic/concordance")
async def get_concordance(request: ConcordanceRequest):
    """
    Build a concordance (KWIC - Key Word In Context) view for a target gloss.

    Shows each occurrence with surrounding context, useful for linguistic analysis.
    """
    from vltk.analysis.linguistic import build_concordance
    from vltk.io.elan import read_eaf

    # Load segments from ELAN files
    segments_by_file = {}
    for path in request.elan_paths:
        try:
            segments = read_eaf(path)
            segments_by_file[Path(path).stem] = list(segments)
        except Exception:
            continue

    if not segments_by_file:
        raise HTTPException(400, "No valid ELAN files found")

    concordance = build_concordance(
        segments_by_file=segments_by_file,
        target_gloss=request.target_gloss,
        context_window=request.context_window,
        case_sensitive=request.case_sensitive,
    )

    return {
        "target_gloss": request.target_gloss,
        "total_occurrences": len(concordance),
        "lines": [
            {
                "file_id": line.file_id,
                "left_context": line.left_context,
                "gloss": line.gloss,
                "right_context": line.right_context,
                "start_time": line.start_time,
                "end_time": line.end_time,
                "duration": line.duration,
                "kwic_string": line.to_kwic_string(),
            }
            for line in concordance
        ],
    }


class CooccurrenceRequest(BaseModel):
    """Request for co-occurrence analysis."""

    elan_paths: list[str]
    target_gloss: str
    window_size: int = 3


@app.post("/api/linguistic/cooccurrence")
async def analyze_cooccurrence_endpoint(request: CooccurrenceRequest):
    """
    Analyze co-occurrence patterns (collocations) for a target gloss.

    Returns glosses that frequently appear near the target.
    """
    from vltk.analysis.linguistic import analyze_cooccurrence
    from vltk.io.elan import read_eaf

    segments_by_file = {}
    for path in request.elan_paths:
        try:
            segments = read_eaf(path)
            segments_by_file[Path(path).stem] = list(segments)
        except Exception:
            continue

    if not segments_by_file:
        raise HTTPException(400, "No valid ELAN files found")

    result = analyze_cooccurrence(
        segments_by_file=segments_by_file,
        target_gloss=request.target_gloss,
        window_size=request.window_size,
    )

    return {
        "target_gloss": result.target_gloss,
        "total_occurrences": result.total_occurrences,
        "window_size": result.window_size,
        "top_collocates": result.top_collocates(30),
        "left_collocates": sorted(result.left_collocates.items(), key=lambda x: -x[1])[:20],
        "right_collocates": sorted(result.right_collocates.items(), key=lambda x: -x[1])[:20],
    }


class NGramRequest(BaseModel):
    """Request for n-gram extraction."""

    elan_paths: list[str]
    n: int = 2
    min_frequency: int = 2
    max_ngrams: int = 50


@app.post("/api/linguistic/ngrams")
async def extract_ngrams_endpoint(request: NGramRequest):
    """
    Extract frequent n-grams (sign sequences) from corpus.

    Useful for identifying common sign combinations and phrases.
    """
    from vltk.analysis.linguistic import extract_ngrams
    from vltk.io.elan import read_eaf

    segments_by_file = {}
    for path in request.elan_paths:
        try:
            segments = read_eaf(path)
            segments_by_file[Path(path).stem] = list(segments)
        except Exception:
            continue

    if not segments_by_file:
        raise HTTPException(400, "No valid ELAN files found")

    ngrams = extract_ngrams(
        segments_by_file=segments_by_file,
        n=request.n,
        min_frequency=request.min_frequency,
        max_ngrams=request.max_ngrams,
    )

    return {
        "n": request.n,
        "total_ngrams": len(ngrams),
        "ngrams": [
            {
                "sequence": list(ng.glosses),
                "sequence_str": str(ng),
                "count": ng.count,
                "examples": ng.examples[:3],
            }
            for ng in ngrams
        ],
    }


class DurationAnalysisRequest(BaseModel):
    """Request for duration pattern analysis."""

    elan_paths: list[str]
    gloss: str | None = None
    min_occurrences: int = 5


@app.post("/api/linguistic/duration-analysis")
async def analyze_duration_endpoint(request: DurationAnalysisRequest):
    """
    Analyze sign duration patterns across the corpus.

    Returns statistics about how long signs are held, with per-signer breakdowns.
    """
    from vltk.analysis.linguistic import analyze_duration_patterns
    from vltk.io.elan import read_eaf

    segments_by_file = {}
    for path in request.elan_paths:
        try:
            segments = read_eaf(path)
            segments_by_file[Path(path).stem] = list(segments)
        except Exception:
            continue

    if not segments_by_file:
        raise HTTPException(400, "No valid ELAN files found")

    results = analyze_duration_patterns(
        segments_by_file=segments_by_file,
        gloss=request.gloss,
        min_occurrences=request.min_occurrences,
    )

    # Format results
    formatted = {}
    for gloss, analysis in results.items():
        formatted[gloss] = {
            "count": analysis.count,
            "mean_duration": round(analysis.mean_duration, 3),
            "std_duration": round(analysis.std_duration, 3),
            "min_duration": round(analysis.min_duration, 3),
            "max_duration": round(analysis.max_duration, 3),
            "median_duration": round(analysis.median_duration, 3),
            "quartiles": [round(q, 3) for q in analysis.quartiles],
        }

    return {
        "analyzed_glosses": len(formatted),
        "results": formatted,
    }


class MinimalPairsRequest(BaseModel):
    """Request for minimal pairs detection."""

    elan_paths: list[str]
    similarity_threshold: float = 0.7
    max_pairs: int = 50


@app.post("/api/linguistic/minimal-pairs")
async def find_minimal_pairs_endpoint(request: MinimalPairsRequest):
    """
    Find potential minimal pairs (signs with similar glosses).

    Uses string similarity as a proxy for phonological similarity.
    """
    from collections import Counter

    from vltk.analysis.linguistic import find_minimal_pairs
    from vltk.io.elan import read_eaf

    # Collect vocabulary
    gloss_counter = Counter()
    for path in request.elan_paths:
        try:
            segments = read_eaf(path)
            for seg in segments:
                if seg.label:
                    gloss_counter[seg.label] += 1
        except Exception:
            continue

    if not gloss_counter:
        raise HTTPException(400, "No glosses found")

    vocabulary = list(gloss_counter.keys())
    pairs = find_minimal_pairs(
        vocabulary=vocabulary,
        similarity_threshold=request.similarity_threshold,
        max_pairs=request.max_pairs,
    )

    return {
        "vocabulary_size": len(vocabulary),
        "pairs_found": len(pairs),
        "pairs": [
            {
                "gloss1": g1,
                "gloss2": g2,
                "similarity": round(sim, 3),
                "freq1": gloss_counter[g1],
                "freq2": gloss_counter[g2],
            }
            for g1, g2, sim in pairs
        ],
    }


class CooccurrenceMatrixRequest(BaseModel):
    """Request for co-occurrence matrix."""

    elan_paths: list[str]
    top_n_glosses: int = 30
    window_size: int = 2


@app.post("/api/linguistic/cooccurrence-matrix")
async def compute_cooccurrence_matrix_endpoint(request: CooccurrenceMatrixRequest):
    """
    Compute co-occurrence matrix for top glosses.

    Returns a matrix showing which signs commonly appear together.
    """
    from vltk.analysis.linguistic import compute_cooccurrence_matrix
    from vltk.io.elan import read_eaf

    segments_by_file = {}
    for path in request.elan_paths:
        try:
            segments = read_eaf(path)
            segments_by_file[Path(path).stem] = list(segments)
        except Exception:
            continue

    if not segments_by_file:
        raise HTTPException(400, "No valid ELAN files found")

    result = compute_cooccurrence_matrix(
        segments_by_file=segments_by_file,
        top_n_glosses=request.top_n_glosses,
        window_size=request.window_size,
    )

    return result


# ============================================================================
# Cross-Dataset Similarity Search Endpoints
# ============================================================================

# Global similarity search instance (lazy loaded)
_similarity_search = None
_embedding_store_path = Path("/vol/research/SignFeaturePool/embeddings/vltk_embeddings.h5")


def get_similarity_search():
    """Get or create similarity search instance."""
    global _similarity_search
    if _similarity_search is None:
        try:
            from vltk.embedding import EmbeddingStore, SignRepEmbedder, SimilaritySearch

            embedder = SignRepEmbedder(lazy_load=True)
            store = EmbeddingStore(
                _embedding_store_path if _embedding_store_path.exists() else None
            )
            _similarity_search = SimilaritySearch(embedder, store=store)
        except ImportError as e:
            raise HTTPException(
                503, f"Similarity search not available: {e}. " "Make sure SignRep is installed."
            )
    return _similarity_search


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


@app.post("/api/similarity/search")
async def similarity_search(request: SimilaritySearchRequest):
    """
    Find videos similar to a query video across datasets.

    Returns the top K most similar videos from the embedding store,
    optionally filtered by target datasets.
    """
    search = get_similarity_search()

    video_path = validate_path(request.video_path, must_exist=True)

    try:
        matches = search.find_similar(
            query=video_path,
            top_k=request.top_k,
            datasets=request.target_datasets,
            exclude_self=request.exclude_source,
        )

        return {
            "query": str(video_path),
            "num_results": len(matches),
            "matches": [m.to_dict() for m in matches],
        }
    except Exception as e:
        raise HTTPException(500, f"Similarity search failed: {e}")


@app.post("/api/similarity/cross-dataset")
async def cross_dataset_similarity(
    video_path: str,
    source_dataset: str,
    target_datasets: list[str] = Query(default=[]),
    top_k: int = 10,
):
    """
    Find similar videos across multiple datasets.

    Given a video from one dataset, find the most similar videos
    in each of the target datasets.
    """
    search = get_similarity_search()

    video_path_validated = validate_path(video_path, must_exist=True)

    if not target_datasets:
        target_datasets = search.store.get_datasets()

    try:
        results = search.cross_dataset_search(
            query=video_path_validated,
            source_dataset=source_dataset,
            target_datasets=target_datasets,
            top_k=top_k,
        )

        return {
            "query": str(video_path_validated),
            "source_dataset": source_dataset,
            "results": {ds: [m.to_dict() for m in matches] for ds, matches in results.items()},
        }
    except Exception as e:
        raise HTTPException(500, f"Cross-dataset search failed: {e}")


@app.post("/api/similarity/index-video")
async def index_video_for_similarity(request: IndexVideoRequest):
    """
    Index a single video for similarity search.

    Computes the video embedding and adds it to the store.
    """
    search = get_similarity_search()

    video_path = validate_path(request.video_path, must_exist=True)

    try:
        video_id = search.index_video(
            video_path=video_path,
            video_id=request.video_id,
            dataset=request.dataset,
            gloss=request.gloss,
        )

        return {
            "status": "indexed",
            "video_id": video_id,
            "video_path": str(video_path),
            "dataset": request.dataset,
        }
    except Exception as e:
        raise HTTPException(500, f"Indexing failed: {e}")


@app.post("/api/similarity/index-dataset")
async def index_dataset_for_similarity(
    request: IndexDatasetRequest,
    background_tasks: BackgroundTasks,
):
    """
    Index an entire dataset for similarity search (background task).

    This can take a while for large datasets, so it runs in the background.
    """
    from vltk.data.datasets import get_dataset

    dataset_root = validate_path(request.dataset_root, must_exist=True)

    job_id = str(uuid.uuid4())[:8]

    def index_task():
        try:
            search = get_similarity_search()
            dataset = get_dataset(request.dataset_name, root=dataset_root)
            count = search.index_dataset(dataset, max_samples=request.max_samples)
            search.save()
            add_job_log(job_id, f"Indexed {count} videos from {request.dataset_name}")
        except Exception as e:
            add_job_log(job_id, f"Indexing failed: {e}")

    background_tasks.add_task(index_task)

    return {
        "status": "started",
        "job_id": job_id,
        "dataset": request.dataset_name,
        "message": "Indexing started in background. Check /api/extraction/logs for progress.",
    }


@app.get("/api/similarity/stats")
async def get_similarity_stats():
    """Get statistics about the similarity search index."""
    search = get_similarity_search()
    return search.get_statistics()


@app.get("/api/similarity/datasets")
async def get_indexed_datasets():
    """Get list of datasets in the similarity index."""
    search = get_similarity_search()
    datasets = search.store.get_datasets()
    stats = search.store.get_statistics()

    return {
        "datasets": datasets,
        "videos_per_dataset": stats.get("datasets", {}),
        "total_videos": stats.get("total_videos", 0),
    }


@app.post("/api/similarity/save")
async def save_similarity_index(path: str | None = None):
    """Save the similarity index to disk."""
    search = get_similarity_search()

    save_path = validate_path(path, must_exist=False) if path else _embedding_store_path

    try:
        search.save(save_path)
        return {
            "status": "saved",
            "path": str(save_path),
            "num_embeddings": len(search.store),
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to save index: {e}")


# ============================================================================
# Server Logs Endpoint
# ============================================================================

# In-memory server logs storage
_server_logs: list[dict[str, Any]] = []
_max_server_logs = 500


def add_server_log(level: str, message: str, source: str = "api"):
    """Add a log entry to the server logs."""
    global _server_logs
    entry = {
        "timestamp": datetime.now().isoformat(),
        "level": level.upper(),
        "message": message,
        "source": source,
    }
    _server_logs.append(entry)
    # Trim if too many logs
    if len(_server_logs) > _max_server_logs:
        _server_logs = _server_logs[-_max_server_logs:]


@app.get("/api/logs")
async def get_server_logs(limit: int = Query(100, ge=1, le=500)):
    """Get recent server logs."""
    logs = _server_logs[-limit:] if limit < len(_server_logs) else _server_logs
    return {
        "logs": logs,
        "total": len(_server_logs),
    }


# ============================================================================
# File Upload Endpoint
# ============================================================================

import shutil

from fastapi import File as FastAPIFile
from fastapi import UploadFile

# Upload directory - configurable via environment variable
UPLOAD_DIR = Path(os.environ.get("VLTK_UPLOAD_DIR", "/tmp/vltk_uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.post("/api/upload")
async def upload_file(file: UploadFile = FastAPIFile(...)):
    """
    Upload a video or ELAN file.

    Returns the server path where the file is saved.
    """
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    # Validate file extension
    ext = Path(file.filename).suffix.lower()
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    elan_exts = {".eaf", ".pfsx"}

    if ext not in video_exts and ext not in elan_exts:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {video_exts | elan_exts}")

    file_type = "video" if ext in video_exts else "elan"

    # Generate unique filename to avoid collisions
    unique_id = str(uuid.uuid4())[:8]
    safe_filename = f"{unique_id}_{Path(file.filename).name}"
    save_path = UPLOAD_DIR / safe_filename

    # Save the file
    try:
        with save_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        add_server_log("INFO", f"File uploaded: {safe_filename} ({file_type})", "upload")

        return {
            "path": str(save_path),
            "filename": safe_filename,
            "original_name": file.filename,
            "size": save_path.stat().st_size,
            "type": file_type,
        }
    except Exception as e:
        add_server_log("ERROR", f"Upload failed: {e}", "upload")
        raise HTTPException(500, f"Failed to save file: {e}")


@app.get("/api/uploads")
async def list_uploads():
    """List all uploaded files."""
    uploads = []
    for f in UPLOAD_DIR.iterdir():
        if f.is_file():
            ext = f.suffix.lower()
            video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
            elan_exts = {".eaf", ".pfsx"}
            file_type = "video" if ext in video_exts else "elan" if ext in elan_exts else "other"
            uploads.append(
                {
                    "path": str(f),
                    "filename": f.name,
                    "size": f.stat().st_size,
                    "type": file_type,
                    "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                }
            )
    return {
        "uploads": sorted(uploads, key=lambda x: x["modified"], reverse=True),
        "total": len(uploads),
        "upload_dir": str(UPLOAD_DIR),
    }


@app.delete("/api/uploads/{filename}")
async def delete_upload(filename: str):
    """Delete an uploaded file."""
    # Security: only allow deleting from upload dir
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(404, "File not found")
    if not file_path.is_relative_to(UPLOAD_DIR):
        raise HTTPException(403, "Access denied")

    try:
        file_path.unlink()
        add_server_log("INFO", f"File deleted: {filename}", "upload")
        return {"status": "deleted", "filename": filename}
    except Exception as e:
        raise HTTPException(500, f"Failed to delete file: {e}")


# ============================================================================
# System Endpoints
# ============================================================================


class WeightStatus(BaseModel):
    """Status of a model weight file."""

    path: str
    exists: bool
    size_mb: float
    source: str  # 'bundled', 'env', or 'missing'
    description: str


@app.get("/api/system/weights")
async def get_weights_status() -> dict[str, WeightStatus]:
    """
    Get status of all bundled model weights.

    Returns status for each known weight file including path,
    existence, size, and source (bundled vs environment override).
    """
    from vltk.extraction.weights import get_all_weights_status

    return get_all_weights_status()


# ============================================================================
# Settings Persistence Endpoints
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


@app.get("/api/settings")
async def get_user_settings() -> UserSettings:
    """Get user settings from ~/.vltk/settings.json."""
    try:
        if SETTINGS_FILE.exists():
            with open(SETTINGS_FILE) as f:
                data = json.load(f)
                return UserSettings(**data)
    except Exception as e:
        add_server_log("WARNING", f"Failed to load settings: {e}", "settings")

    return UserSettings()


@app.post("/api/settings")
async def save_user_settings(settings: UserSettings) -> dict[str, str]:
    """Save user settings to ~/.vltk/settings.json."""
    try:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings.model_dump(), f, indent=2)
        add_server_log("INFO", "Settings saved successfully", "settings")
        return {"status": "saved", "path": str(SETTINGS_FILE)}
    except Exception as e:
        add_server_log("ERROR", f"Failed to save settings: {e}", "settings")
        raise HTTPException(500, f"Failed to save settings: {e}")


# ============================================================================
# Health and Info Endpoints
# ============================================================================


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    add_server_log("DEBUG", "Health check", "health")
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/api/info")
async def get_api_info():
    """Get API information."""
    import vltk

    # Check CUDA availability
    cuda_available = False
    cuda_device = None
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            cuda_device = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return {
        "name": "VLTK API",
        "version": "0.1.0",
        "vltk_version": getattr(vltk, "__version__", "unknown"),
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
        "endpoints": {
            "video_discovery": "/api/videos/discover",
            "extraction": "/api/extraction/start",
            "poses": "/api/poses/load",
            "segments": "/api/segments/load",
            "datasets": "/api/datasets/list",
        },
    }


def create_app():
    """Factory function for creating the app."""
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
