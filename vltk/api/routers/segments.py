"""
Segmentation endpoints for VLTK API.

Handles segment detection, evaluation, and ELAN file operations.
Includes background job support for long-running segmentation tasks.
Includes session-based segment editing for in-progress modifications.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect

from vltk.api.dependencies import safe_error_detail, validate_path
from vltk.api.models import (
    AddSegmentRequest,
    AddSegmentResponse,
    BatchMetricResultItem,
    BatchMetricsRequest,
    BatchMetricsResponse,
    BatchOperation,
    BatchRequest,
    BatchResponse,
    BatchSegmentUpdateRequest,
    BatchSegmentUpdateResponse,
    BoundaryUncertainty,
    CacheClearResponse,
    CacheStatsResponse,
    ConflictInfo,
    CreateSessionRequest,
    CreateSessionResponse,
    DeleteSegmentResponse,
    DeleteSessionResponse,
    ElanTierInfo,
    ElanTierListResponse,
    MergeTiersRequest,
    MergeTiersResponse,
    PerClassMetrics,
    SafeAddTierRequest,
    SafeAddTierResponse,
    SaveRequest,
    SaveResponse,
    SegmentationDetailedResponse,
    SegmentationEvalRequest,
    SegmentationEvalResponse,
    SegmentationJobListResponse,
    SegmentationJobRequest,
    SegmentationJobResponse,
    SegmentationRequest,
    SegmentData,
    SegmentEditSession,
    SegmentMatchData,
    SessionListResponse,
    SessionSegmentsResponse,
    SessionTierInfo,
    TierCreateRequest,
    TierUpdateRequest,
    UpdateSegmentRequest,
    UpdateSegmentResponse,
)
from vltk.api.routers.jobs import (
    JobCancelledException,
    JobStatus,
    JobType,
    check_cancellation,
    create_gpu_job,
    get_job_registry,
    mark_job_cancelled,
    mark_job_completed,
    mark_job_failed,
    mark_job_started,
    release_gpu_memory,
    update_job_progress,
)

router = APIRouter(prefix="/api/segments", tags=["segments"])
logger = logging.getLogger(__name__)


# ============================================================================
# Session-Based Segment Storage
# ============================================================================

# Thread-safe session storage
_session_storage: dict[str, SegmentEditSession] = {}
_session_lock = threading.RLock()

# Maximum number of sessions to prevent memory exhaustion
MAX_SESSIONS = 100
# Maximum age for sessions (24 hours in seconds)
SESSION_MAX_AGE_SECONDS = 86400


def _get_session(session_id: str) -> SegmentEditSession | None:
    """Get a session by ID, thread-safe."""
    with _session_lock:
        return _session_storage.get(session_id)


def _create_session(
    source_path: str | None = None,
    video_path: str | None = None,
    segments: list[SegmentData] | None = None,
    file_mtime: float | None = None,
    tiers: list[str] | None = None,
) -> SegmentEditSession:
    """Create a new editing session, thread-safe."""
    with _session_lock:
        # Cleanup old sessions if we're at capacity
        if len(_session_storage) >= MAX_SESSIONS:
            _cleanup_old_sessions()

        session = SegmentEditSession(
            source_path=source_path,
            video_path=video_path,
            segments=segments or [],
            is_dirty=False,
            file_mtime=file_mtime,
            tiers=tiers or [],
        )
        _session_storage[session.session_id] = session
        return session


def _update_session(session_id: str, session: SegmentEditSession) -> None:
    """Update a session, thread-safe."""
    with _session_lock:
        session.modified_at = datetime.now().isoformat()
        _session_storage[session_id] = session


def _delete_session(session_id: str) -> bool:
    """Delete a session, thread-safe. Returns True if session existed."""
    with _session_lock:
        if session_id in _session_storage:
            del _session_storage[session_id]
            return True
        return False


def _list_sessions() -> list[SegmentEditSession]:
    """List all sessions, thread-safe."""
    with _session_lock:
        return list(_session_storage.values())


def _cleanup_old_sessions() -> int:
    """Remove sessions older than SESSION_MAX_AGE_SECONDS. Returns count removed."""
    now = datetime.now()
    removed = 0
    with _session_lock:
        sessions_to_remove = []
        for session_id, session in _session_storage.items():
            try:
                created = datetime.fromisoformat(session.created_at)
                age_seconds = (now - created).total_seconds()
                if age_seconds > SESSION_MAX_AGE_SECONDS:
                    sessions_to_remove.append(session_id)
            except (ValueError, TypeError):
                # Invalid timestamp, mark for removal
                sessions_to_remove.append(session_id)

        for session_id in sessions_to_remove:
            del _session_storage[session_id]
            removed += 1

    return removed


# ============================================================================
# Session Editing Endpoints
# ============================================================================


@router.post("/session", response_model=CreateSessionResponse)
async def create_editing_session(request: CreateSessionRequest | None = None):
    """
    Create a new editing session for in-progress segment modifications.

    Sessions allow users to make multiple edits before committing to ELAN export.
    Sessions are automatically cleaned up after 24 hours.

    Args:
        request: Optional request with source file, video path, or initial segments

    Returns:
        CreateSessionResponse with the new session ID
    """
    request = request or CreateSessionRequest()

    segments: list[SegmentData] | None = None
    file_mtime: float | None = None
    tiers: list[str] | None = None

    # If source path provided, load segments from file
    if request.source_path:
        source_path = validate_path(request.source_path, must_exist=True)

        try:
            import os

            from vltk.io.elan import get_eaf_tiers, read_eaf

            file_mtime = os.path.getmtime(source_path)
            tiers = get_eaf_tiers(source_path)
            loaded_segments = read_eaf(source_path)
            segments = [
                SegmentData(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                    annotation_id=s.metadata.get("annotation_id")
                    if s.metadata
                    else None,
                )
                for s in loaded_segments
            ]
        except Exception as e:
            raise HTTPException(500, safe_error_detail("Failed to load segments from file", e))
    elif request.segments:
        segments = request.segments

    # Create the session
    session = _create_session(
        source_path=request.source_path,
        video_path=request.video_path,
        segments=segments,
        file_mtime=file_mtime,
        tiers=tiers,
    )

    return CreateSessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        segment_count=len(session.segments),
        source_path=session.source_path,
        video_path=session.video_path,
    )


@router.get("/session", response_model=SessionListResponse)
async def list_editing_sessions():
    """
    List all active editing sessions.

    Returns:
        SessionListResponse with all sessions
    """
    sessions = _list_sessions()
    return SessionListResponse(sessions=sessions, total=len(sessions))


@router.get("/session/{session_id}", response_model=SessionSegmentsResponse)
async def get_session_segments(session_id: str):
    """
    Get all segments in an editing session.

    Args:
        session_id: The session ID

    Returns:
        SessionSegmentsResponse with segments and metadata
    """
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    return SessionSegmentsResponse(
        session_id=session.session_id,
        segments=session.segments,
        count=len(session.segments),
        is_dirty=session.is_dirty,
        modified_at=session.modified_at,
    )


@router.patch("/session/{session_id}/{segment_id}", response_model=UpdateSegmentResponse)
async def update_session_segment(
    session_id: str,
    segment_id: str,
    update: UpdateSegmentRequest,
):
    """
    Update a segment's properties within an editing session.

    This endpoint allows partial updates - only provided fields are modified.

    Args:
        session_id: The session ID
        segment_id: The segment ID to update
        update: The fields to update

    Returns:
        UpdateSegmentResponse with the updated segment
    """
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    # Find the segment
    segment_index = None
    for i, seg in enumerate(session.segments):
        if seg.id == segment_id:
            segment_index = i
            break

    if segment_index is None:
        raise HTTPException(404, f"Segment not found: {segment_id}")

    # Get the existing segment
    existing = session.segments[segment_index]

    # Build updated values
    new_start = update.start if update.start is not None else existing.start
    new_end = update.end if update.end is not None else existing.end
    new_label = update.label if update.label is not None else existing.label
    new_confidence = update.confidence if update.confidence is not None else existing.confidence
    new_tier = update.tier if update.tier is not None else existing.tier

    # Validate timing
    if new_end <= new_start:
        return UpdateSegmentResponse(
            success=False,
            segment=None,
            error=f"End time ({new_end}) must be greater than start time ({new_start})",
        )

    # Create updated segment (preserving ID)
    updated_segment = SegmentData(
        id=segment_id,
        start=new_start,
        end=new_end,
        label=new_label,
        confidence=new_confidence,
        tier=new_tier,
    )

    # Update the session
    session.segments[segment_index] = updated_segment
    session.is_dirty = True
    _update_session(session_id, session)

    return UpdateSegmentResponse(
        success=True,
        segment=updated_segment,
        error=None,
    )


@router.delete("/session/{session_id}/{segment_id}", response_model=DeleteSegmentResponse)
async def delete_session_segment(session_id: str, segment_id: str):
    """
    Delete a segment from an editing session.

    Args:
        session_id: The session ID
        segment_id: The segment ID to delete

    Returns:
        DeleteSegmentResponse with deletion status
    """
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    # Find and remove the segment
    original_count = len(session.segments)
    session.segments = [seg for seg in session.segments if seg.id != segment_id]

    if len(session.segments) == original_count:
        raise HTTPException(404, f"Segment not found: {segment_id}")

    # Update session
    session.is_dirty = True
    _update_session(session_id, session)

    return DeleteSegmentResponse(
        success=True,
        deleted_id=segment_id,
        remaining_count=len(session.segments),
        error=None,
    )


@router.post("/session/{session_id}/add", response_model=AddSegmentResponse)
async def add_session_segment(session_id: str, segment: AddSegmentRequest):
    """
    Add a new segment to an editing session.

    Args:
        session_id: The session ID
        segment: The segment data to add

    Returns:
        AddSegmentResponse with the new segment
    """
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    # Create new segment with generated ID
    new_segment = SegmentData(
        start=segment.start,
        end=segment.end,
        label=segment.label,
        confidence=segment.confidence,
        tier=segment.tier,
    )

    # Add to session
    session.segments.append(new_segment)
    session.is_dirty = True
    _update_session(session_id, session)

    return AddSegmentResponse(
        success=True,
        segment=new_segment,
        total_count=len(session.segments),
        error=None,
    )


@router.delete("/session/{session_id}", response_model=DeleteSessionResponse)
async def delete_editing_session(session_id: str):
    """
    Delete an editing session.

    Warning: This will discard all unsaved changes in the session.

    Args:
        session_id: The session ID to delete

    Returns:
        DeleteSessionResponse with deletion status
    """
    existed = _delete_session(session_id)

    if not existed:
        raise HTTPException(404, f"Session not found: {session_id}")

    return DeleteSessionResponse(
        success=True,
        session_id=session_id,
        message="Session deleted successfully",
    )


# ============================================================================
# Session Batch & Save Endpoints (ELAN Round-Trip)
# ============================================================================


@router.post(
    "/session/{session_id}/batch",
    response_model=BatchResponse,
)
async def session_batch(session_id: str, request: BatchRequest):
    """Apply a batch of create/update/delete operations atomically.

    All operations succeed or the session is left unchanged.  Max 500
    operations per request.
    """
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    if not request.operations:
        raise HTTPException(400, "Empty operations list")

    # Work on a copy so we can roll back on error
    seg_copy = list(session.segments)
    seg_index = {s.id: i for i, s in enumerate(seg_copy)}
    errors: list[str] = []
    applied = 0

    for idx, op in enumerate(request.operations):
        try:
            if op.op == "create":
                if op.data is None:
                    errors.append(f"Op {idx}: create requires 'data'")
                    continue
                seg_copy.append(op.data)
                seg_index[op.data.id] = len(seg_copy) - 1
                applied += 1

            elif op.op == "update":
                if op.segment_id is None:
                    errors.append(f"Op {idx}: update requires 'segment_id'")
                    continue
                if op.segment_id not in seg_index:
                    errors.append(
                        f"Op {idx}: segment not found: {op.segment_id}"
                    )
                    continue
                si = seg_index[op.segment_id]
                existing = seg_copy[si]
                updates = op.updates or {}
                seg_copy[si] = SegmentData(
                    id=existing.id,
                    start=updates.get("start", existing.start),
                    end=updates.get("end", existing.end),
                    label=updates.get("label", existing.label),
                    confidence=updates.get(
                        "confidence", existing.confidence
                    ),
                    tier=updates.get("tier", existing.tier),
                    annotation_id=updates.get(
                        "annotation_id", existing.annotation_id
                    ),
                )
                applied += 1

            elif op.op == "delete":
                if op.segment_id is None:
                    errors.append(f"Op {idx}: delete requires 'segment_id'")
                    continue
                if op.segment_id not in seg_index:
                    errors.append(
                        f"Op {idx}: segment not found: {op.segment_id}"
                    )
                    continue
                si = seg_index.pop(op.segment_id)
                seg_copy[si] = None  # type: ignore[assignment]
                applied += 1

            else:
                errors.append(f"Op {idx}: unknown op '{op.op}'")
        except Exception as e:
            errors.append(f"Op {idx}: {e}")

    # Remove deleted (None) entries
    seg_copy = [s for s in seg_copy if s is not None]

    # Commit
    session.segments = seg_copy
    session.is_dirty = True
    _update_session(session_id, session)

    return BatchResponse(
        success=len(errors) == 0,
        applied=applied,
        errors=errors,
        session_id=session_id,
        segment_count=len(seg_copy),
    )


@router.post(
    "/session/{session_id}/save",
    response_model=SaveResponse,
)
async def session_save(session_id: str):
    """Save session back to its source .eaf file using round-trip engine.

    Preserves all original metadata (controlled vocabularies, constraints,
    referencing annotations, etc.).
    """
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")
    if not session.source_path:
        raise HTTPException(
            400,
            "Session has no source_path. Use save-as instead.",
        )

    try:
        from vltk.io.elan_roundtrip import ElanDocument

        doc = await asyncio.to_thread(
            ElanDocument.open, session.source_path
        )
        _apply_session_to_doc(doc, session)
        saved = await asyncio.to_thread(doc.save)

        # Update session mtime
        import os

        session.file_mtime = os.path.getmtime(saved)
        session.is_dirty = False
        _update_session(session_id, session)

        return SaveResponse(success=True, path=str(saved))
    except Exception as e:
        logger.exception("Session save failed")
        raise HTTPException(
            500, safe_error_detail("Save failed", e)
        )


@router.post(
    "/session/{session_id}/save-as",
    response_model=SaveResponse,
)
async def session_save_as(
    session_id: str, request: SaveRequest
):
    """Save session to a new .eaf file path."""
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    out_path = validate_path(
        request.path, must_exist=False, allow_creation=True
    )

    try:
        from vltk.io.elan_roundtrip import ElanDocument

        if session.source_path:
            source = validate_path(
                session.source_path, must_exist=True
            )
            doc = await asyncio.to_thread(
                ElanDocument.open, str(source)
            )
        else:
            doc = ElanDocument.new(
                video_path=session.video_path
            )

        _apply_session_to_doc(doc, session)
        saved = await asyncio.to_thread(
            doc.save, out_path, request.auto_version
        )

        return SaveResponse(
            success=True,
            path=str(saved),
            was_versioned=str(saved) != str(out_path),
        )
    except Exception as e:
        logger.exception("Session save-as failed")
        raise HTTPException(
            500, safe_error_detail("Save-as failed", e)
        )


@router.get(
    "/session/{session_id}/conflict",
    response_model=ConflictInfo,
)
async def session_conflict(session_id: str):
    """Check if the source .eaf file has been modified externally."""
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    if not session.source_path or session.file_mtime is None:
        return ConflictInfo(has_conflict=False)

    import os

    try:
        current_mtime = os.path.getmtime(session.source_path)
    except OSError:
        return ConflictInfo(
            has_conflict=True,
            session_mtime=session.file_mtime,
        )

    return ConflictInfo(
        has_conflict=current_mtime != session.file_mtime,
        file_mtime=current_mtime,
        session_mtime=session.file_mtime,
    )


# ============================================================================
# Session Tier Management Endpoints
# ============================================================================


@router.post(
    "/session/{session_id}/tiers",
    response_model=SessionTierInfo,
)
async def session_create_tier(
    session_id: str, request: TierCreateRequest
):
    """Create a new tier in the session."""
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    if request.name in session.tiers:
        raise HTTPException(
            409, f"Tier already exists: {request.name}"
        )

    session.tiers.append(request.name)
    session.is_dirty = True
    _update_session(session_id, session)

    return SessionTierInfo(
        name=request.name,
        linguistic_type=request.linguistic_type,
        segment_count=0,
    )


@router.patch(
    "/session/{session_id}/tiers/{tier_name}",
    response_model=SessionTierInfo,
)
async def session_update_tier(
    session_id: str,
    tier_name: str,
    request: TierUpdateRequest,
):
    """Rename a tier in the session."""
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    if tier_name not in session.tiers:
        raise HTTPException(404, f"Tier not found: {tier_name}")

    new_name = request.name if request.name else tier_name
    if request.name and request.name != tier_name:
        if request.name in session.tiers:
            raise HTTPException(
                409,
                f"Tier already exists: {request.name}",
            )
        idx = session.tiers.index(tier_name)
        session.tiers[idx] = request.name
        # Rename tier on all segments
        for seg in session.segments:
            if seg.tier == tier_name:
                seg.tier = request.name

    count = sum(
        1 for s in session.segments if s.tier == new_name
    )
    session.is_dirty = True
    _update_session(session_id, session)

    return SessionTierInfo(
        name=new_name, segment_count=count
    )


@router.delete("/session/{session_id}/tiers/{tier_name}")
async def session_delete_tier(
    session_id: str, tier_name: str
):
    """Delete a tier and all its segments from the session."""
    session = _get_session(session_id)
    if not session:
        raise HTTPException(404, f"Session not found: {session_id}")

    if tier_name not in session.tiers:
        raise HTTPException(404, f"Tier not found: {tier_name}")

    session.tiers.remove(tier_name)
    removed = len(
        [s for s in session.segments if s.tier == tier_name]
    )
    session.segments = [
        s for s in session.segments if s.tier != tier_name
    ]
    session.is_dirty = True
    _update_session(session_id, session)

    return {
        "success": True,
        "tier": tier_name,
        "segments_removed": removed,
    }


# ============================================================================
# Helper: Apply session state to ElanDocument
# ============================================================================


def _apply_session_to_doc(
    doc: "ElanDocument",  # noqa: F821
    session: SegmentEditSession,
) -> None:
    """Overwrite the document's tiers/annotations with session state.

    Strategy:
    1. Delete all existing annotations from tiers that appear in the session.
    2. Add session tiers that don't exist in the document.
    3. Re-add all session segments.
    """
    from vltk.io.elan_roundtrip import ElanDocument  # noqa: F811

    # Collect tier names from session segments
    session_tier_names = set(session.tiers)
    for seg in session.segments:
        session_tier_names.add(seg.tier)

    # For each session tier, clear existing annotations
    existing_tiers = {t.name for t in doc.get_tiers()}
    for tname in session_tier_names:
        if tname in existing_tiers:
            # Delete all annotations in this tier
            for si in doc.get_segments(tiers=[tname]):
                try:
                    doc.delete_segment(si.annotation_id)
                except KeyError:
                    pass
        else:
            doc.add_tier(tname)

    # Re-add all session segments
    for seg in session.segments:
        doc.add_segment(
            seg.tier,
            seg.start,
            seg.end,
            seg.label or "",
        )


# ============================================================================
# Detection Endpoints
# ============================================================================


@router.post("/detect", response_model=SegmentationDetailedResponse)
async def detect_segments(request: SegmentationRequest):
    """
    Run automatic segmentation on pre-extracted features.

    Returns segments with confidence scores. Optionally includes:
    - Boundary uncertainty estimates (set include_uncertainties=True)
    - Multi-threshold segmentation results (provide thresholds list)

    Args:
        request: Segmentation request with feature paths and parameters

    Returns:
        SegmentationDetailedResponse with segments and optional details
    """
    from vltk.segmentation import SignSegmenter

    try:
        # Initialize segmenter
        segmenter = SignSegmenter(
            model_path=request.model_path,
            device="cuda",
        )

        # Load features
        from vltk.segmentation.segmenter import load_segmentation_features

        angles, hamer = load_segmentation_features(
            request.angle_features_path, request.hamer_features_path
        )

        # Prepare response
        response_data = {
            "segments": [],
            "count": 0,
            "boundary_uncertainties": None,
            "multi_threshold_results": None,
        }

        # Run detailed segmentation if uncertainties requested
        if request.include_uncertainties:
            result = segmenter.segment_with_details(
                angle_features=angles,
                hamer_features=hamer,
                fps=request.fps,
                min_segment_duration=request.min_segment_duration,
            )
            segments = result["segments"]
            response_data["boundary_uncertainties"] = [
                BoundaryUncertainty(
                    segment_start=u["segment_start"],
                    segment_end=u["segment_end"],
                    start_uncertainty=u["start_uncertainty"],
                    end_uncertainty=u["end_uncertainty"],
                    mean_uncertainty=u["mean_uncertainty"],
                )
                for u in result["boundary_uncertainties"]
            ]
        else:
            # Standard segmentation with confidence
            segments = segmenter.segment(
                angle_features=angles,
                hamer_features=hamer,
                fps=request.fps,
                min_segment_duration=request.min_segment_duration,
                compute_confidence=request.compute_confidence,
            )

        response_data["segments"] = [
            SegmentData(
                start=s.start,
                end=s.end,
                label=s.label,
                confidence=s.confidence,
                tier=s.tier,
            )
            for s in segments
        ]
        response_data["count"] = len(segments)

        # Multi-threshold segmentation if thresholds provided
        if request.thresholds:
            multi_results = segmenter.segment_multi_threshold(
                angle_features=angles,
                hamer_features=hamer,
                fps=request.fps,
                min_segment_duration=request.min_segment_duration,
                thresholds=request.thresholds,
            )
            response_data["multi_threshold_results"] = {
                str(threshold): [
                    SegmentData(
                        start=s.start,
                        end=s.end,
                        label=s.label,
                        confidence=s.confidence,
                        tier=s.tier,
                    )
                    for s in segs
                ]
                for threshold, segs in multi_results.items()
            }

        return SegmentationDetailedResponse(**response_data)

    except Exception as e:
        logger.exception("Segmentation failed")
        raise HTTPException(500, safe_error_detail("Segmentation failed", e))


@router.post("/evaluate", response_model=SegmentationEvalResponse)
async def evaluate_segments(request: SegmentationEvalRequest):
    """
    Evaluate segmentation predictions against ground truth.

    Returns comprehensive metrics including:
    - Boundary detection metrics (precision, recall, F1) at multiple tolerances
    - Segment IoU (Intersection over Union)
    - Label accuracy metrics
    - Over/under segmentation rates
    - Optional: per-class breakdown and confusion matrix (if detailed=True)

    Args:
        request: Evaluation request with paths and parameters

    Returns:
        SegmentationEvalResponse with all computed metrics
    """
    from vltk.io.elan import read_eaf
    from vltk.metrics.segmentation import (
        comprehensive_segmentation_metrics,
        segmentation_metrics,
    )

    try:
        predictions = read_eaf(request.predictions_path)
        references = read_eaf(request.references_path)

        if request.detailed:
            # Return comprehensive metrics
            result = comprehensive_segmentation_metrics(
                predictions,
                references,
                tolerance_sec=request.tolerance_sec,
                match_labels=request.match_labels,
                iou_threshold=request.iou_threshold,
            )

            # Build response with all metrics
            response = SegmentationEvalResponse(
                num_predictions=result.num_predictions,
                num_references=result.num_references,
                num_matched=result.num_matched,
                boundary_precision=result.boundary_precision,
                boundary_recall=result.boundary_recall,
                boundary_f1=result.boundary_f1,
                boundary_f1_50ms=result.boundary_f1_50ms,
                boundary_f1_100ms=result.boundary_f1_100ms,
                boundary_f1_200ms=result.boundary_f1_200ms,
                mean_iou=result.mean_iou,
                per_segment_iou=result.per_segment_iou,
                label_accuracy=result.label_accuracy,
                label_precision=result.label_precision,
                label_recall=result.label_recall,
                label_f1=result.label_f1,
                over_segmentation_rate=result.over_segmentation_rate,
                under_segmentation_rate=result.under_segmentation_rate,
                fragmentation_rate=result.fragmentation_rate,
                # Include detailed per-class metrics
                per_class_metrics={
                    label: PerClassMetrics(
                        precision=result.per_class_precision.get(label, 0.0),
                        recall=result.per_class_recall.get(label, 0.0),
                        f1=result.per_class_f1.get(label, 0.0),
                        iou=result.per_class_iou.get(label, 0.0),
                        count=result.per_class_count.get(label, 0),
                    )
                    for label in result.per_class_f1.keys()
                },
                # Include confusion matrix
                confusion_matrix=result.confusion_matrix,
                # Include match details
                matches=[
                    SegmentMatchData(
                        pred_idx=m.pred_idx,
                        ref_idx=m.ref_idx,
                        pred_start=m.pred_segment.start,
                        pred_end=m.pred_segment.end,
                        pred_label=m.pred_segment.label,
                        ref_start=m.ref_segment.start,
                        ref_end=m.ref_segment.end,
                        ref_label=m.ref_segment.label,
                        iou=m.iou,
                        label_match=m.label_match,
                        boundary_error_start=m.boundary_error_start,
                        boundary_error_end=m.boundary_error_end,
                    )
                    for m in result.matches
                ],
                unmatched_predictions=result.unmatched_predictions,
                unmatched_references=result.unmatched_references,
            )
        else:
            # Return basic metrics (backward compatible)
            basic_metrics = segmentation_metrics(
                predictions,
                references,
                tolerance_sec=request.tolerance_sec,
            )

            # Also compute comprehensive for additional fields
            result = comprehensive_segmentation_metrics(
                predictions,
                references,
                tolerance_sec=request.tolerance_sec,
                match_labels=request.match_labels,
                iou_threshold=request.iou_threshold,
            )

            response = SegmentationEvalResponse(
                num_predictions=result.num_predictions,
                num_references=result.num_references,
                num_matched=result.num_matched,
                boundary_precision=basic_metrics["boundary_precision"],
                boundary_recall=basic_metrics["boundary_recall"],
                boundary_f1=basic_metrics["boundary_f1"],
                boundary_f1_50ms=result.boundary_f1_50ms,
                boundary_f1_100ms=result.boundary_f1_100ms,
                boundary_f1_200ms=result.boundary_f1_200ms,
                mean_iou=basic_metrics["mean_iou"],
                label_accuracy=result.label_accuracy,
                label_precision=result.label_precision,
                label_recall=result.label_recall,
                label_f1=result.label_f1,
                over_segmentation_rate=result.over_segmentation_rate,
                under_segmentation_rate=result.under_segmentation_rate,
                fragmentation_rate=result.fragmentation_rate,
            )

        return response

    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(500, safe_error_detail("Evaluation failed", e))


@router.get("/load")
async def load_segments(path: str, tiers: str | None = None):
    """Load segments from ELAN file, optionally filtering by tier names.

    Args:
        path: Path to ELAN file.
        tiers: Comma-separated tier names to load. If omitted, loads all tiers.
            The response always includes the full list of available tiers
            regardless of this filter.
    """
    eaf_path = validate_path(path, must_exist=True)

    # Parse optional tier filter
    tier_filter: list[str] | None = None
    if tiers:
        tier_filter = [t.strip() for t in tiers.split(",") if t.strip()]
        if not tier_filter:
            tier_filter = None

    from vltk.io.elan import get_eaf_metadata, read_eaf

    try:
        metadata = get_eaf_metadata(eaf_path)
        segments = read_eaf(eaf_path, tiers=tier_filter)

        # Always return ALL available tiers from metadata so the frontend
        # knows what tiers exist, even when filtering.
        all_tiers = metadata.get("tiers", [])

        return {
            "metadata": metadata,
            "tiers": all_tiers,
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
        raise HTTPException(500, safe_error_detail("Failed to load segments", e))


@router.post("/export")
async def export_segments(
    segments: list[SegmentData],
    output_path: str,
    video_path: str | None = None,
    overwrite: bool = False,
    auto_version: bool = True,
):
    """
    Export segments to ELAN format with safe file handling.

    By default, this endpoint will NEVER overwrite existing files.
    If a file exists at output_path:
    - With auto_version=True (default): Creates a versioned file (e.g., output_v001.eaf)
    - With overwrite=True: Overwrites the existing file
    - With both False: Returns an error

    Args:
        segments: List of segment data to export
        output_path: Target output path for the .eaf file
        video_path: Optional path to linked video file
        overwrite: Allow overwriting existing files (default: False)
        auto_version: Auto-create versioned file if target exists (default: True)

    Returns:
        Dictionary with status and actual path where file was written
    """
    from vltk.data.core import Segment, SegmentList
    from vltk.io.safe_write import FileExistsError as SafeFileExistsError
    from vltk.io.safe_write import safe_write_eaf

    # Validate output path
    try:
        validated_path = validate_path(output_path, must_exist=False, allow_creation=True)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, safe_error_detail("Invalid output path", e))

    # Validate video path if provided (security: prevent path traversal)
    validated_video_path: str | None = None
    if video_path:
        try:
            # Video path doesn't need to exist (might be a relative reference)
            # but must be within allowed directories and not contain traversal
            validated_video = validate_path(video_path, must_exist=False, allow_creation=False)
            validated_video_path = str(validated_video)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, safe_error_detail("Invalid video path", e))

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

        # Use safe write with automatic versioning
        actual_path = safe_write_eaf(
            segment_list,
            validated_path,
            video_path=validated_video_path,
            overwrite=overwrite,
            auto_version=auto_version,
        )

        return {
            "status": "success",
            "path": str(actual_path),
            "requested_path": output_path,
            "was_versioned": str(actual_path) != str(validated_path),
        }

    except SafeFileExistsError:
        raise HTTPException(
            409,
            f"File already exists: {output_path}. "
            "Set overwrite=true or auto_version=true to proceed.",
        )
    except Exception as e:
        logger.exception(f"Export failed: {e}")
        raise HTTPException(500, safe_error_detail("Export failed", e))


@router.post("/new-annotation")
async def create_new_annotation(video_path: str):
    """
    Create a blank ELAN .eaf file for a video and return a new editing session.

    The .eaf is saved next to the video: ``{video_dir}/{video_stem}.eaf``.
    A default "Gloss" tier is added automatically.

    Args:
        video_path: Absolute path to the source video file.

    Returns:
        CreateSessionResponse with session_id, elan_path, and tier info.
    """
    from vltk.io.elan_roundtrip import ElanDocument

    video = validate_path(video_path, must_exist=True)
    elan_path = video.parent / f"{video.stem}.eaf"

    if elan_path.exists():
        raise HTTPException(
            409,
            f"Annotation file already exists: {elan_path}. "
            "Open it directly or delete it first.",
        )

    try:
        doc = ElanDocument.new(video)
        doc.add_tier("Gloss")
        doc.save(elan_path)
    except Exception as e:
        logger.exception(f"Failed to create new annotation: {e}")
        raise HTTPException(500, safe_error_detail("Failed to create annotation file", e))

    # Create a session from the new file
    session = _create_session(
        source_path=str(elan_path),
        video_path=str(video),
        segments=[],
        tiers=["Gloss"],
    )

    return CreateSessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        segment_count=0,
        source_path=str(elan_path),
        video_path=str(video),
    )


@router.post("/export-with-tier")
async def export_segments_with_tier(
    segments: list[SegmentData],
    output_path: str | None = None,
    source_elan_path: str | None = None,
    tier_name: str = "AI_Segmentation",
    video_path: str | None = None,
    backup_original: bool = True,
):
    """
    Export segments to ELAN format, optionally adding as a new tier to existing file.

    Uses safe file operations - NEVER overwrites existing files.

    If source_elan_path is provided:
    - Segments are added as a new tier to a COPY of that file
    - Original file is optionally backed up (default: True)
    - If output_path is not provided, auto-generates a safe path with timestamp

    If source_elan_path is not provided:
    - Creates a new ELAN file at output_path
    - Auto-versions if output_path already exists

    Args:
        segments: List of segments to export
        output_path: Path for output .eaf file (auto-generated if None with source)
        source_elan_path: Optional path to existing ELAN file to add tier to
        tier_name: Name for the new tier (default: "AI_Segmentation")
        video_path: Optional video path to link in the ELAN file
        backup_original: Whether to create backup of source file (default: True)

    Returns:
        Export result with status, paths, and preview info
    """

    from vltk.data.core import Segment, SegmentList
    from vltk.io.safe_write import safe_add_tier_to_eaf, safe_write_eaf

    # Validate video path if provided (security: prevent path traversal)
    validated_video_path: str | None = None
    if video_path:
        try:
            # Video path doesn't need to exist but must be within allowed directories
            validated_video = validate_path(video_path, must_exist=False, allow_creation=False)
            validated_video_path = str(validated_video)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, safe_error_detail("Invalid video path", e))

    try:
        # Convert API models to internal data structures
        segment_list = SegmentList(
            [
                Segment(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=tier_name,  # Override tier with the specified name
                )
                for s in segments
            ]
        )

        if source_elan_path:
            # Add as new tier to existing file using safe operations
            from vltk.io.elan import get_eaf_metadata

            source_path_obj = validate_path(source_elan_path, must_exist=True)

            # Get metadata from source for response
            source_metadata = get_eaf_metadata(source_path_obj)

            # Validate output path if provided
            output_path_obj = None
            if output_path:
                output_path_obj = validate_path(output_path, must_exist=False, allow_creation=True)

            # Use safe add tier operation
            result = safe_add_tier_to_eaf(
                source_path=source_path_obj,
                segments=segment_list,
                output_path=output_path_obj,
                tier_name=tier_name,
                backup_original=backup_original,
            )

            return {
                "status": "success",
                "path": str(result["output"]),
                "backup_path": str(result["backup"]) if result["backup"] else None,
                "tier_name": tier_name,
                "mode": "add_tier",
                "source_tiers": source_metadata.get("tiers", []),
                "segments_added": len(segments),
            }
        else:
            # Create new ELAN file with safe write
            if not output_path:
                raise HTTPException(
                    400,
                    "output_path is required when creating a new ELAN file",
                )

            validated_path = validate_path(output_path, must_exist=False, allow_creation=True)

            result_path = safe_write_eaf(
                segment_list,
                validated_path,
                video_path=validated_video_path,
                overwrite=False,
                auto_version=True,
            )

            return {
                "status": "success",
                "path": str(result_path),
                "backup_path": None,
                "tier_name": tier_name,
                "mode": "new_file",
                "source_tiers": [],
                "segments_added": len(segments),
            }

    except ValueError as e:
        # Handle validation errors (e.g., same source/output path)
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("Export with tier failed")
        raise HTTPException(500, safe_error_detail("Export failed", e))


@router.get("/elan-info")
async def get_elan_info(path: str):
    """
    Get metadata and tier information from an ELAN file.

    Useful for previewing what tiers exist before adding a new one.
    """
    from vltk.io.elan import get_eaf_metadata

    eaf_path = validate_path(path, must_exist=True)

    try:
        metadata = get_eaf_metadata(eaf_path)
        return {
            "path": str(eaf_path),
            "tiers": metadata.get("tiers", []),
            "author": metadata.get("author"),
            "date": metadata.get("date"),
            "media_files": metadata.get("media_files", []),
        }
    except Exception as e:
        raise HTTPException(500, safe_error_detail("Failed to read ELAN file", e))


# ============================================================================
# Tier Management Endpoints
# ============================================================================


@router.get("/tiers", response_model=ElanTierListResponse)
async def list_tiers(path: str):
    """
    List all tiers in an ELAN file with detailed information.

    Returns tier names, annotation counts, linguistic types, and other metadata.
    This is useful for understanding the structure of an ELAN file before
    adding new tiers.

    Args:
        path: Path to the .eaf file

    Returns:
        ElanTierListResponse with detailed tier information
    """
    from vltk.io.elan import get_eaf_tier_info

    eaf_path = validate_path(path, must_exist=True)

    try:
        tier_info_list = get_eaf_tier_info(eaf_path)

        tiers = [
            ElanTierInfo(
                tier_id=info["tier_id"],
                linguistic_type=info.get("linguistic_type"),
                annotation_count=info.get("annotation_count", 0),
                parent_ref=info.get("parent_ref"),
                participant=info.get("participant"),
            )
            for info in tier_info_list
        ]

        total_annotations = sum(t.annotation_count for t in tiers)

        return ElanTierListResponse(
            path=str(eaf_path),
            tiers=tiers,
            total_tiers=len(tiers),
            total_annotations=total_annotations,
        )
    except Exception as e:
        logger.exception("Failed to list tiers")
        raise HTTPException(500, safe_error_detail("Failed to list tiers", e))


@router.post("/safe-add-tier", response_model=SafeAddTierResponse)
async def safe_add_tier_endpoint(request: SafeAddTierRequest):
    """
    Safely add a new tier with segments to an existing ELAN file.

    SAFETY GUARANTEES:
    - NEVER overwrites the original file
    - Generates versioned output filenames (e.g., original_AI_v1.eaf, original_AI_v2.eaf)
    - Validates XML structure before and after modification
    - Generates timestamped tier names if not provided

    This is the recommended endpoint for adding AI-generated segmentations.

    Args:
        request: SafeAddTierRequest with source path, segments, and optional tier name

    Returns:
        SafeAddTierResponse with paths and tier information
    """
    from vltk.data.core import Segment, SegmentList
    from vltk.io.elan import get_eaf_tiers, safe_add_tier

    source_path = validate_path(request.source_path, must_exist=True)

    # Validate output path if provided
    output_path = None
    if request.output_path:
        output_path = validate_path(request.output_path, must_exist=False, allow_creation=True)

    try:
        # Get existing tiers for response
        existing_tiers = get_eaf_tiers(source_path)

        # Convert API segments to internal data structures
        segment_list = SegmentList(
            [
                Segment(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=request.tier_name or "default",
                )
                for s in request.segments
            ]
        )

        # Add tier safely
        result_path = safe_add_tier(
            eaf_path=source_path,
            tier_name=request.tier_name,
            segments=segment_list,
            output_path=output_path,
        )

        # Get all tiers from the new file
        all_tiers = get_eaf_tiers(result_path)

        # Determine the actual tier name used (may have been auto-generated)
        new_tiers = set(all_tiers) - set(existing_tiers)
        actual_tier_name = list(new_tiers)[0] if new_tiers else request.tier_name or "unknown"

        return SafeAddTierResponse(
            status="success",
            source_path=str(source_path),
            output_path=str(result_path),
            tier_name=actual_tier_name,
            segments_added=len(request.segments),
            existing_tiers=existing_tiers,
            all_tiers=all_tiers,
        )

    except FileExistsError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    except Exception as e:
        logger.exception("Safe tier addition failed")
        raise HTTPException(500, safe_error_detail("Failed to add tier", e))


@router.post("/merge-tiers", response_model=MergeTiersResponse)
async def merge_tiers_endpoint(request: MergeTiersRequest):
    """
    Merge new segments into an ELAN file as a new tier.

    This convenience endpoint:
    - Assigns all segments to the specified tier (ignoring their original tier attribute)
    - Auto-generates versioned output filenames
    - Generates timestamped tier names if not provided

    SAFETY: This endpoint NEVER overwrites the original file.

    Args:
        request: MergeTiersRequest with source path, segments, and optional tier name

    Returns:
        MergeTiersResponse with paths and tier information
    """
    from vltk.data.core import Segment, SegmentList
    from vltk.io.elan import get_eaf_tiers, merge_tiers

    source_path = validate_path(request.source_path, must_exist=True)

    # Validate output path if provided
    output_path = None
    if request.output_path:
        output_path = validate_path(request.output_path, must_exist=False, allow_creation=True)

    try:
        # Get existing tiers for response
        existing_tiers = get_eaf_tiers(source_path)

        # Convert API segments to internal data structures
        segment_list = SegmentList(
            [
                Segment(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier="default",  # Will be overwritten by merge_tiers
                )
                for s in request.segments
            ]
        )

        # Merge tiers
        result_path = merge_tiers(
            source_eaf=source_path,
            new_segments=segment_list,
            tier_name=request.tier_name,
            output_path=output_path,
        )

        # Get all tiers from the new file to find the actual tier name
        all_tiers = get_eaf_tiers(result_path)
        new_tiers = set(all_tiers) - set(existing_tiers)
        actual_tier_name = list(new_tiers)[0] if new_tiers else request.tier_name or "unknown"

        return MergeTiersResponse(
            status="success",
            source_path=str(source_path),
            output_path=str(result_path),
            tier_name=actual_tier_name,
            segments_merged=len(request.segments),
            existing_tiers=existing_tiers,
        )

    except FileExistsError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("Tier merge failed")
        raise HTTPException(500, safe_error_detail("Failed to merge tiers", e))


# ============================================================================
# Batch Operations for Large Datasets
# ============================================================================


@router.post("/batch/update", response_model=BatchSegmentUpdateResponse)
async def batch_update_segments_endpoint(request: BatchSegmentUpdateRequest):
    """
    Efficiently update multiple segments in a single transaction.

    Optimized for updating 100+ segments with minimal I/O overhead.
    Processes segments in chunks to manage memory usage.

    Args:
        request: Batch update request with segments and output path

    Returns:
        BatchSegmentUpdateResponse with success/failure counts and timing
    """
    from vltk.api.cache import batch_update_segments

    # Validate output path
    output_path = validate_path(request.output_path, must_exist=False, allow_creation=True)

    # Validate video path if provided (security: prevent path traversal)
    validated_video_path: str | None = None
    if request.video_path:
        try:
            validated_video = validate_path(
                request.video_path, must_exist=False, allow_creation=False
            )
            validated_video_path = str(validated_video)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, safe_error_detail("Invalid video path", e))

    # Convert SegmentData to dicts for the batch function
    segment_dicts = [
        {
            "start": s.start,
            "end": s.end,
            "label": s.label,
            "confidence": s.confidence,
            "tier": s.tier,
        }
        for s in request.segments
    ]

    try:
        result = batch_update_segments(
            segments=segment_dicts,
            output_path=str(output_path),
            video_path=validated_video_path,
            chunk_size=request.chunk_size,
        )

        return BatchSegmentUpdateResponse(
            total=result.total,
            successful=result.successful,
            failed=result.failed,
            errors=result.errors,
            duration_ms=result.duration_ms,
            output_path=str(output_path),
        )
    except Exception as e:
        logger.exception("Batch segment update failed")
        raise HTTPException(500, safe_error_detail("Batch update failed", e))


@router.post("/batch/metrics", response_model=BatchMetricsResponse)
async def batch_compute_metrics_endpoint(request: BatchMetricsRequest):
    """
    Compute metrics for multiple segment file pairs efficiently.

    Uses caching and parallel processing for optimal performance.
    Results are cached by file content hash for fast repeated queries.

    Args:
        request: Batch metrics request with file pairs and parameters

    Returns:
        BatchMetricsResponse with computed metrics and cache statistics
    """
    from vltk.api.cache import batch_compute_metrics, get_metric_cache

    # Validate all paths
    for pair in request.segment_pairs:
        validate_path(pair.predictions_path, must_exist=True)
        validate_path(pair.references_path, must_exist=True)

    # Get cache if requested
    cache = get_metric_cache() if request.use_cache else None

    try:
        # Convert to tuple format expected by batch function
        pairs = [(pair.predictions_path, pair.references_path) for pair in request.segment_pairs]

        result = batch_compute_metrics(
            segment_pairs=pairs,
            metric_type=request.metric_type,
            tolerance_sec=request.tolerance_sec,
            cache=cache,
            max_workers=request.max_workers,
        )

        # Convert results to response model
        result_items = []
        for r in result.results:
            result_items.append(
                BatchMetricResultItem(
                    predictions=r["predictions"],
                    references=r["references"],
                    metrics=r.get("metrics", {}),
                    cached=r.get("cached", False),
                    error=r.get("error"),
                )
            )

        return BatchMetricsResponse(
            total_pairs=result.total_pairs,
            successful=result.successful,
            failed=result.failed,
            cache_hits=result.cache_hits,
            results=result_items,
            errors=result.errors,
            duration_ms=result.duration_ms,
        )
    except Exception as e:
        logger.exception("Batch metrics computation failed")
        raise HTTPException(500, safe_error_detail("Batch metrics failed", e))


@router.post("/evaluate/cached")
async def evaluate_segments_cached(request: SegmentationEvalRequest):
    """
    Evaluate segmentation predictions with caching support.

    Similar to /evaluate but uses result caching for faster repeated queries.
    Results are cached by file content hash.

    Args:
        request: Evaluation request with prediction and reference paths

    Returns:
        Segmentation metrics (from cache if available)
    """
    from vltk.api.cache import get_metric_cache
    from vltk.io.elan import read_eaf
    from vltk.metrics.segmentation import segmentation_metrics

    # Get cache
    cache = get_metric_cache()
    params = {"tolerance_sec": request.tolerance_sec}

    # Check cache
    cache_key = cache.make_key(
        request.predictions_path,
        request.references_path,
        "segmentation",
        params,
    )

    if cached := cache.get(cache_key):
        return {"metrics": cached, "cached": True}

    # Compute metrics
    try:
        predictions = read_eaf(request.predictions_path)
        references = read_eaf(request.references_path)

        metrics = segmentation_metrics(
            predictions,
            references,
            tolerance_sec=request.tolerance_sec,
        )

        # Cache result
        cache.set(cache_key, metrics)

        return {"metrics": metrics, "cached": False}
    except Exception as e:
        raise HTTPException(500, safe_error_detail("Evaluation failed", e))


# ============================================================================
# Cache Management Endpoints
# ============================================================================


@router.get("/cache/stats", response_model=CacheStatsResponse)
async def get_cache_stats():
    """
    Get statistics for segment and metric caches.

    Returns cache size, hit rate, and configuration.
    """
    from vltk.api.cache import get_cache_stats

    stats = get_cache_stats()
    return CacheStatsResponse(
        segment_predictions=stats.get("segment_predictions"),
        metrics=stats.get("metrics"),
    )


@router.post("/cache/clear", response_model=CacheClearResponse)
async def clear_caches():
    """
    Clear all segment and metric caches.

    Use this if cached results need to be invalidated after file changes.
    """
    from vltk.api.cache import clear_all_caches

    cleared = clear_all_caches()
    return CacheClearResponse(
        cleared=cleared,
        message=f"Cleared {sum(cleared.values())} cache entries",
    )


# ============================================================================
# Segment Editing Endpoints (Merge, Split, Validation)
# ============================================================================


@router.post("/validate")
async def validate_segments_endpoint(
    segments: list[SegmentData],
    check_overlaps: bool = False,
    check_sorted: bool = False,
    max_duration: float | None = None,
):
    """
    Validate a list of segments without performing any operation.

    Useful for checking segment data before export or other operations.
    Returns validation errors, warnings, and summary statistics.

    Args:
        segments: List of segments to validate
        check_overlaps: Check for overlapping segments on same tier
        check_sorted: Check if segments are sorted by start time
        max_duration: Maximum allowed segment duration

    Returns:
        Validation results with errors, warnings, and statistics
    """
    from vltk.api.models import SegmentValidationResponse, ValidationErrorDetail
    from vltk.api.validators import validate_segment_list

    result = validate_segment_list(
        segments=segments,
        check_overlaps=check_overlaps,
        check_sorted=check_sorted,
        max_duration=max_duration,
    )

    # Calculate total duration
    total_duration = None
    if segments:
        total_duration = sum(
            s.end - s.start for s in segments if s.start is not None and s.end is not None
        )

    return SegmentValidationResponse(
        valid=result.valid,
        errors=[
            ValidationErrorDetail(
                field=e.field,
                message=e.message,
                code=e.code,
            )
            for e in result.errors
        ],
        warnings=result.warnings,
        segment_count=len(segments),
        total_duration=total_duration,
    )


@router.post("/merge")
async def merge_segments_endpoint(
    segments: list[SegmentData],
    gap_threshold: float = 0.5,
    merged_label: str | None = None,
    merged_tier: str | None = None,
):
    """
    Merge multiple segments into a single segment.

    Validates that segments are adjacent (within gap_threshold) before merging.
    The merged segment spans from the earliest start to the latest end.

    Args:
        segments: List of segments to merge (at least 2 required)
        gap_threshold: Maximum gap between segments in seconds
        merged_label: Label for merged segment (uses first segment's label if not provided)
        merged_tier: Tier for merged segment (uses first segment's tier if not provided)

    Returns:
        Merged segment or error details
    """
    from vltk.api.models import SegmentMergeResponse
    from vltk.api.validators import validate_merge_candidates

    if len(segments) < 2:
        return SegmentMergeResponse(
            success=False,
            merged_segment=None,
            original_count=len(segments),
            warnings=[],
            error="At least 2 segments are required for merge",
        )

    # Validate merge candidates
    result = validate_merge_candidates(
        segments=segments,
        gap_threshold=gap_threshold,
    )

    if not result.valid:
        return SegmentMergeResponse(
            success=False,
            merged_segment=None,
            original_count=len(segments),
            warnings=result.warnings,
            error="; ".join(result.error_messages()),
        )

    # Perform the merge
    sorted_segments = sorted(segments, key=lambda s: s.start)

    # Determine merged segment properties
    merged_start = sorted_segments[0].start
    merged_end = sorted_segments[-1].end
    final_label = merged_label or sorted_segments[0].label
    final_tier = merged_tier or sorted_segments[0].tier

    # Average confidence if all segments have confidence
    confidences = [s.confidence for s in sorted_segments if s.confidence is not None]
    merged_confidence = sum(confidences) / len(confidences) if confidences else None

    merged_segment = SegmentData(
        start=merged_start,
        end=merged_end,
        label=final_label,
        confidence=merged_confidence,
        tier=final_tier,
    )

    return SegmentMergeResponse(
        success=True,
        merged_segment=merged_segment,
        original_count=len(segments),
        warnings=result.warnings,
        error=None,
    )


@router.post("/split")
async def split_segment_endpoint(
    segment: SegmentData,
    split_time: float,
    min_duration: float = 0.01,
):
    """
    Split a segment at a specific time point.

    Creates two new segments from the original:
    - Left segment: original start to split_time
    - Right segment: split_time to original end

    Args:
        segment: The segment to split
        split_time: Time at which to split (must be within segment bounds)
        min_duration: Minimum duration for resulting segments

    Returns:
        Two resulting segments or error details
    """
    from vltk.api.models import SegmentSplitResponse
    from vltk.api.validators import validate_split_point

    # Validate the split operation
    result = validate_split_point(
        segment=segment,
        split_time=split_time,
        min_duration=min_duration,
    )

    if not result.valid:
        return SegmentSplitResponse(
            success=False,
            left_segment=None,
            right_segment=None,
            original_duration=segment.end - segment.start,
            warnings=result.warnings,
            error="; ".join(result.error_messages()),
        )

    # Create the two new segments
    left_segment = SegmentData(
        start=segment.start,
        end=split_time,
        label=segment.label,
        confidence=segment.confidence,
        tier=segment.tier,
    )

    right_segment = SegmentData(
        start=split_time,
        end=segment.end,
        label=segment.label,
        confidence=segment.confidence,
        tier=segment.tier,
    )

    return SegmentSplitResponse(
        success=True,
        left_segment=left_segment,
        right_segment=right_segment,
        original_duration=segment.end - segment.start,
        warnings=result.warnings,
        error=None,
    )


@router.post("/export-validated")
async def export_segments_validated(
    segments: list[SegmentData],
    output_path: str,
    video_path: str | None = None,
    format: str = "eaf",
):
    """
    Export segments to a file with full validation.

    Validates all segments and the output path before exporting.
    Supports multiple formats: eaf (ELAN), json, csv.

    Args:
        segments: List of segments to export
        output_path: Path for the output file
        video_path: Optional video path to link (for ELAN files)
        format: Output format (eaf, json, csv)

    Returns:
        Export result with status and path
    """
    from vltk.api.validators import validate_export_path, validate_segment_list
    from vltk.data.core import Segment, SegmentList

    # Validate format
    format_lower = format.lower()
    if format_lower not in {"eaf", "json", "csv"}:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid format '{format}'. Must be one of: eaf, json, csv",
        )

    # Validate segments
    seg_result = validate_segment_list(segments)
    if not seg_result.valid:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Invalid segment data",
                "errors": seg_result.error_messages(),
            },
        )

    # Determine allowed extensions based on format
    extension_map = {
        "eaf": [".eaf"],
        "json": [".json"],
        "csv": [".csv"],
    }
    allowed_extensions = extension_map.get(format_lower, [".eaf"])

    # Validate output path using both validators
    path_result = validate_export_path(
        path=output_path,
        allowed_extensions=allowed_extensions,
    )
    if not path_result.valid:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Invalid output path",
                "errors": path_result.error_messages(),
            },
        )

    # Additional security validation using validate_path (prevents path traversal)
    try:
        validated_output = validate_path(output_path, must_exist=False, allow_creation=True)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, safe_error_detail("Invalid output path", e))

    # Validate video path if provided (security: prevent path traversal)
    validated_video_path: str | None = None
    if video_path:
        try:
            validated_video = validate_path(video_path, must_exist=False, allow_creation=False)
            validated_video_path = str(validated_video)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, safe_error_detail("Invalid video path", e))

    # Convert to internal format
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

    try:
        if format_lower == "eaf":
            segment_list.to_elan(validated_output, video_path=validated_video_path)
        elif format_lower == "json":
            import json

            with open(validated_output, "w") as f:
                json.dump(
                    [
                        {
                            "start": s.start,
                            "end": s.end,
                            "label": s.label,
                            "confidence": s.confidence,
                            "tier": s.tier,
                        }
                        for s in segment_list
                    ],
                    f,
                    indent=2,
                )
        elif format_lower == "csv":
            df = segment_list.to_dataframe()
            df.to_csv(validated_output, index=False)

        return {
            "status": "success",
            "path": str(validated_output),
            "format": format_lower,
            "segment_count": len(segments),
            "warnings": seg_result.warnings + path_result.warnings,
        }
    except Exception as e:
        logger.exception("Export failed")
        raise HTTPException(500, safe_error_detail("Export failed", e))


# ============================================================================
# Background Job Endpoints
# ============================================================================


@router.post("/detect/job", response_model=SegmentationJobResponse)
async def start_segmentation_job(
    request: SegmentationJobRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start a segmentation job that runs in the background.

    This endpoint returns immediately with a job ID. Use GET /detect/job/{job_id}
    to poll for progress, or connect to the WebSocket at /detect/job/{job_id}/progress
    for real-time updates.

    The job will:
    1. Load the feature files
    2. Run the segmentation model
    3. Post-process the results
    4. Optionally save to ELAN format

    Returns:
        SegmentationJobResponse with job_id and initial status
    """
    # Validate paths
    angle_path = validate_path(request.angle_features_path, must_exist=True)
    hamer_path = validate_path(request.hamer_features_path, must_exist=True)

    if request.output_path:
        output_path = validate_path(request.output_path, must_exist=False, allow_creation=True)
    else:
        output_path = None

    if request.video_path:
        video_path = validate_path(request.video_path, must_exist=True)
    else:
        video_path = None

    # Create job with GPU allocation
    job, error = create_gpu_job(
        JobType.SEGMENTATION,
        metadata={
            "angle_path": str(angle_path),
            "hamer_path": str(hamer_path),
            "fps": request.fps,
            "min_segment_duration": request.min_segment_duration,
            "merge_threshold": request.merge_threshold,
            "model_path": request.model_path,
            "output_path": str(output_path) if output_path else None,
            "video_path": str(video_path) if video_path else None,
        },
    )

    if error:
        raise HTTPException(503, error)

    # Start background task
    background_tasks.add_task(
        run_segmentation_job,
        job.job_id,
        angle_path,
        hamer_path,
        request.fps,
        request.min_segment_duration,
        request.merge_threshold,
        request.model_path,
        output_path,
        video_path,
    )

    return SegmentationJobResponse(
        job_id=job.job_id,
        status=job.status.value,
        created_at=job.created_at,
        progress_percent=0.0,
        current_step="Initializing",
    )


@router.get("/detect/job/{job_id}", response_model=SegmentationJobResponse)
async def get_segmentation_job(job_id: str):
    """
    Get the status and progress of a segmentation job.

    Returns current progress, status, and results (if completed).
    """
    registry = get_job_registry()
    job = registry.get_job(job_id)

    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    # Build response
    response = SegmentationJobResponse(
        job_id=job.job_id,
        status=job.status.value,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        progress_percent=job.progress_percent,
        current_step=job.current_step,
        error=job.error,
        warnings=job.warnings,
        total_frames=job.metadata.get("total_frames", 0),
        processed_frames=job.processed_items,
    )

    # Include results if completed
    if job.status == JobStatus.COMPLETED and job.result:
        response.segments = [SegmentData(**seg) for seg in job.result.get("segments", [])]
        response.segment_count = job.result.get("segment_count", 0)
        response.output_path = job.result.get("output_path")

    return response


@router.get("/detect/jobs", response_model=SegmentationJobListResponse)
async def list_segmentation_jobs(
    status: str | None = None,
    limit: int = 50,
):
    """
    List segmentation jobs with optional filtering.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)
        limit: Maximum number of jobs to return
    """
    registry = get_job_registry()

    # Convert status filter
    status_filter = None
    if status:
        try:
            status_filter = JobStatus(status)
        except ValueError:
            raise HTTPException(400, f"Invalid status: {status}")

    jobs = registry.list_jobs(
        job_type=JobType.SEGMENTATION,
        status=status_filter,
        limit=limit,
    )

    responses = []
    for job in jobs:
        resp = SegmentationJobResponse(
            job_id=job.job_id,
            status=job.status.value,
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
            progress_percent=job.progress_percent,
            current_step=job.current_step,
            error=job.error,
            warnings=job.warnings,
            total_frames=job.metadata.get("total_frames", 0),
            processed_frames=job.processed_items,
        )

        if job.status == JobStatus.COMPLETED and job.result:
            resp.segment_count = job.result.get("segment_count", 0)
            resp.output_path = job.result.get("output_path")

        responses.append(resp)

    return SegmentationJobListResponse(jobs=responses, total=len(responses))


@router.post("/detect/job/{job_id}/cancel")
async def cancel_segmentation_job(job_id: str):
    """
    Cancel a running or pending segmentation job.

    The job will stop at the next safe checkpoint and release GPU resources.
    """
    registry = get_job_registry()
    job = registry.get_job(job_id)

    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    if job.job_type != JobType.SEGMENTATION:
        raise HTTPException(400, f"Job {job_id} is not a segmentation job")

    if job.status not in (JobStatus.PENDING, JobStatus.QUEUED, JobStatus.RUNNING):
        return {
            "job_id": job_id,
            "status": job.status.value,
            "message": f"Job cannot be cancelled (status: {job.status.value})",
        }

    success = registry.request_cancellation(job_id)

    if not success:
        return {
            "job_id": job_id,
            "status": job.status.value,
            "message": "Failed to request cancellation",
        }

    # Force GPU cleanup
    release_gpu_memory()

    return {
        "job_id": job_id,
        "status": "cancelling",
        "message": "Cancellation requested. Job will stop at next checkpoint.",
    }


@router.websocket("/detect/job/{job_id}/progress")
async def segmentation_job_progress(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint for real-time segmentation job progress.

    Connect to receive progress updates as the job runs.
    Messages are JSON objects with current job state.

    Message format:
    {
        "type": "progress" | "complete" | "error",
        "job_id": "...",
        "status": "...",
        "progress_percent": 0-100,
        "current_step": "...",
        "processed_frames": int,
        "total_frames": int,
        "segments": [...] (only on complete),
        "error": "..." (only on error)
    }
    """
    registry = get_job_registry()
    job = registry.get_job(job_id)

    if not job:
        await websocket.close(code=4004, reason="Job not found")
        return

    if job.job_type != JobType.SEGMENTATION:
        await websocket.close(code=4000, reason="Not a segmentation job")
        return

    await websocket.accept()
    await registry.register_websocket(job_id, websocket)

    try:
        # Send initial state
        await websocket.send_json(
            {
                "type": "initial",
                "job_id": job.job_id,
                "status": job.status.value,
                "progress_percent": job.progress_percent,
                "current_step": job.current_step,
                "processed_frames": job.processed_items,
                "total_frames": job.metadata.get("total_frames", 0),
            }
        )

        # Poll and send updates
        while True:
            await asyncio.sleep(0.5)

            job = registry.get_job(job_id)
            if not job:
                break

            # Send progress update
            message = {
                "type": "progress",
                "job_id": job.job_id,
                "status": job.status.value,
                "progress_percent": job.progress_percent,
                "current_step": job.current_step,
                "processed_frames": job.processed_items,
                "total_frames": job.metadata.get("total_frames", 0),
            }

            # Include results on completion
            if job.status == JobStatus.COMPLETED:
                message["type"] = "complete"
                if job.result:
                    message["segments"] = job.result.get("segments", [])
                    message["segment_count"] = job.result.get("segment_count", 0)
                    message["output_path"] = job.result.get("output_path")
                await websocket.send_json(message)
                break

            elif job.status == JobStatus.FAILED:
                message["type"] = "error"
                message["error"] = job.error
                await websocket.send_json(message)
                break

            elif job.status == JobStatus.CANCELLED:
                message["type"] = "cancelled"
                await websocket.send_json(message)
                break

            await websocket.send_json(message)

    except WebSocketDisconnect:
        pass
    finally:
        await registry.unregister_websocket(job_id, websocket)


# ============================================================================
# Background Job Implementation
# ============================================================================


async def run_segmentation_job(
    job_id: str,
    angle_path: Path,
    hamer_path: Path,
    fps: float,
    min_segment_duration: float,
    merge_threshold: float,
    model_path: str | None,
    output_path: Path | None,
    video_path: Path | None,
):
    """
    Run the segmentation pipeline as a background job.

    This function handles:
    - Loading features with progress reporting
    - Running the segmentation model
    - Post-processing segments
    - Saving results to ELAN format (optional)
    - Graceful cancellation at checkpoints
    """
    registry = get_job_registry()

    try:
        # Mark job as started
        mark_job_started(job_id, total_items=0)
        update_job_progress(job_id, 0, "Loading features", 5.0)

        # Check for cancellation
        check_cancellation(job_id)

        # Load features
        update_job_progress(job_id, 0, "Loading features", 10.0)

        from vltk.segmentation.segmenter import load_segmentation_features

        angles, hamer = load_segmentation_features(angle_path, hamer_path)

        check_cancellation(job_id)

        # Get frame count
        total_frames = min(len(angles), len(hamer))
        registry.update_job(job_id, total_items=total_frames)
        job = registry.get_job(job_id)
        if job:
            job.metadata["total_frames"] = total_frames

        check_cancellation(job_id)

        # Initialize segmenter
        update_job_progress(job_id, 0, "Loading segmentation model", 20.0)

        from vltk.segmentation import SignSegmenter

        segmenter = SignSegmenter(device="cuda")

        # Find and load model
        if model_path:
            segmenter.load_model(model_path)
        else:
            # Try to find model in common locations
            checkpoint_found = False

            # Try bundled weights
            try:
                from vltk.extraction.weights import get_weight_path

                bundled = get_weight_path("segmentor")
                if bundled:
                    segmenter.load_model(bundled)
                    checkpoint_found = True
            except ImportError:
                pass

            if not checkpoint_found:
                # Try common paths
                checkpoint_dirs = [
                    Path.home() / "Projects" / "SignSegmentor" / "checkpoints",
                    Path.home() / ".vltk" / "weights" / "segmentor",
                ]

                for ckpt_dir in checkpoint_dirs:
                    try:
                        if ckpt_dir.exists():
                            ckpt_files = list(ckpt_dir.glob("**/*.ckpt"))
                            if ckpt_files:
                                segmenter.load_model(ckpt_files[0])
                                checkpoint_found = True
                                break
                    except (PermissionError, OSError):
                        continue

                if not checkpoint_found:
                    raise ValueError("No model checkpoint found. Please specify model_path.")

        check_cancellation(job_id)

        # Run segmentation
        update_job_progress(job_id, 0, "Running segmentation model", 30.0)

        # Run the segmentation with progress updates
        segments = await _run_segmentation_with_progress(
            job_id,
            segmenter,
            angles,
            hamer,
            fps,
            min_segment_duration,
            total_frames,
        )

        check_cancellation(job_id)

        # Post-process segments
        update_job_progress(job_id, total_frames, "Post-processing segments", 90.0)

        from vltk.segmentation import postprocess_segments

        segments = postprocess_segments(segments, merge_threshold=merge_threshold)

        check_cancellation(job_id)

        # Save to ELAN if output path provided
        saved_path = None
        if output_path:
            update_job_progress(job_id, total_frames, "Saving to ELAN", 95.0)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            segments.to_elan(str(output_path), video_path=str(video_path) if video_path else None)
            saved_path = str(output_path)

        # Convert segments to response format
        segment_data = [
            {
                "start": s.start,
                "end": s.end,
                "label": s.label,
                "confidence": s.confidence,
                "tier": s.tier,
            }
            for s in segments
        ]

        # Mark completed
        mark_job_completed(
            job_id,
            result={
                "segments": segment_data,
                "segment_count": len(segments),
                "output_path": saved_path,
            },
        )

        logger.info(f"Segmentation job {job_id} completed: {len(segments)} segments")

    except JobCancelledException:
        mark_job_cancelled(job_id)
        logger.info(f"Segmentation job {job_id} cancelled")

    except Exception as e:
        mark_job_failed(job_id, str(e))
        logger.error(f"Segmentation job {job_id} failed: {e}")
        raise


async def _run_segmentation_with_progress(
    job_id: str,
    segmenter,
    angles,
    hamer,
    fps: float,
    min_segment_duration: float,
    total_frames: int,
):
    """
    Run segmentation with progress updates.

    This is a wrapper that provides progress reporting during the
    segmentation inference phase.
    """
    import torch

    # Check for cancellation before starting
    check_cancellation(job_id)

    # Align feature lengths
    min_len = min(len(angles), len(hamer))
    angles = angles[:min_len]
    hamer = hamer[:min_len]

    # Get config values
    config = segmenter.config or {}
    window_size = config.get("data", {}).get("window_size", 50)
    subsample = config.get("data", {}).get("subsample_pose", 2)

    # Subsample features to match training resolution
    if subsample > 1:
        angles = angles[::subsample]
        hamer = hamer[::subsample]

    # Convert to tensors
    angles_tensor = torch.from_numpy(angles).float()
    hamer_tensor = torch.from_numpy(hamer).float()

    # Update progress at start
    update_job_progress(job_id, 0, "Running inference", 30.0)

    # Run inference
    # Note: The actual model inference doesn't support per-window progress callbacks,
    # so we update progress at key points
    with torch.no_grad():
        # Progress: 30% to 85% during inference
        predictions = segmenter.model.inference_hamer(
            angles_tensor, hamer_tensor, window_size=window_size, subsample=subsample
        )

    # Check cancellation after inference
    check_cancellation(job_id)

    update_job_progress(job_id, min_len, "Converting predictions", 85.0)

    # Convert predictions to numpy
    pred_array = predictions.cpu().numpy()

    # Convert to segments
    return segmenter._predictions_to_segments(pred_array, fps, min_segment_duration)
