"""Processing router — stub for video processing job submission.

The real model integration comes later. This defines the API
contract with proper models and returns simulated data.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from vltk.api.models import (
    ProcessingJobListResponse,
    ProcessingJobStatus,
    ProcessingSubmitRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/processing", tags=["processing"])

# In-memory job storage (stub — will be replaced with real backend)
_jobs: dict[str, ProcessingJobStatus] = {}
MAX_JOBS = 100


@router.post("/submit", response_model=ProcessingJobStatus)
async def submit_processing(request: ProcessingSubmitRequest):
    """Submit videos for processing (stub).

    Returns a job ID immediately. The real implementation will
    launch the processing pipeline in the background.
    """
    if len(_jobs) >= MAX_JOBS:
        # Evict oldest completed/failed jobs
        completed = [
            jid
            for jid, j in _jobs.items()
            if j.status in ("completed", "failed")
        ]
        for jid in completed[:10]:
            _jobs.pop(jid, None)

    job_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    job = ProcessingJobStatus(
        job_id=job_id,
        status="pending",
        created_at=now,
        total_videos=len(request.video_paths),
        processed_videos=0,
        type=request.type,
        model=request.model,
    )
    _jobs[job_id] = job
    return job


@router.get(
    "/status/{job_id}", response_model=ProcessingJobStatus
)
async def processing_status(job_id: str):
    """Get the status of a processing job."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found")
    return job


@router.get("/jobs", response_model=ProcessingJobListResponse)
async def list_processing_jobs():
    """List all recent processing jobs."""
    jobs = sorted(
        _jobs.values(),
        key=lambda j: j.created_at,
        reverse=True,
    )
    return ProcessingJobListResponse(
        jobs=jobs, total=len(jobs)
    )
