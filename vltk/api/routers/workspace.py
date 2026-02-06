"""
Workspace router for simplified data ingestion.

Users point to a directory (or upload files, or provide URLs) containing videos
and optionally ELAN annotation files. The system auto-discovers and matches them
by filename stem.

Matching algorithm:
1. Apply manual overrides first (user-specified pairings).
2. Index ELAN files by stem (case-insensitive).
3. For each video, look up its stem in the ELAN index.
4. Handle ``_annotations`` suffix stripping so that
   ``video1_annotations.eaf`` matches ``video1.mp4``.
5. Same-directory matches are preferred on collision.

Persistence: workspace state is stored in ``~/.vltk/workspace.json``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from vltk.api.dependencies import safe_error_detail, validate_path
from vltk.api.models import (
    WorkspaceFetchUrlRequest,
    WorkspaceFileInfo,
    WorkspaceManualMatchRequest,
    WorkspaceMatch,
    WorkspaceScanRequest,
    WorkspaceScanResponse,
)
from vltk.api.security import sanitize_filename

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/workspace", tags=["workspace"])

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
ELAN_EXTENSIONS: frozenset[str] = frozenset({".eaf"})
FEATURE_EXTENSIONS: frozenset[str] = frozenset({".h5", ".hdf5"})

ALL_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS | ELAN_EXTENSIONS | FEATURE_EXTENSIONS

MAX_SCAN_DEPTH = 3
MAX_UPLOAD_SIZE_MB = 500

# Persistence / upload paths (under user home)
_VLTK_DIR = Path.home() / ".vltk"
WORKSPACE_JSON = _VLTK_DIR / "workspace.json"
UPLOAD_DIR = _VLTK_DIR / "uploads"

# ---------------------------------------------------------------------------
# In-memory workspace state
# ---------------------------------------------------------------------------

_workspace_state: dict[str, Any] = {
    "path": None,
    "matches": [],
    "unmatched_videos": [],
    "unmatched_elan": [],
    "features": [],
    "manual_overrides": {},  # video_path -> elan_path | None
    "upload_dir": None,
    "annotator_id": "",
}

_state_loaded = False


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _save_state() -> None:
    """Persist workspace state to ``~/.vltk/workspace.json``."""
    try:
        _VLTK_DIR.mkdir(parents=True, exist_ok=True)
        with open(WORKSPACE_JSON, "w") as fh:
            json.dump(_workspace_state, fh, indent=2, default=str)
    except OSError:
        logger.exception("Failed to persist workspace state")


def _load_state() -> None:
    """Load workspace state from disk on first access."""
    global _state_loaded
    if _state_loaded:
        return
    _state_loaded = True
    if not WORKSPACE_JSON.exists():
        return
    try:
        with open(WORKSPACE_JSON) as fh:
            data = json.load(fh)
        # Only restore fields we expect (ignore stale keys)
        for key in (
            "path",
            "matches",
            "unmatched_videos",
            "unmatched_elan",
            "features",
            "manual_overrides",
            "upload_dir",
            "annotator_id",
        ):
            if key in data:
                _workspace_state[key] = data[key]
        logger.info("Loaded workspace state from %s", WORKSPACE_JSON)
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to load workspace state; starting fresh")


# ---------------------------------------------------------------------------
# File-info builder
# ---------------------------------------------------------------------------


def _file_info(path: Path, file_type: str) -> WorkspaceFileInfo:
    """Build a ``WorkspaceFileInfo`` from a path on disk."""
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
    except OSError:
        size_mb = 0.0

    return WorkspaceFileInfo(
        path=str(path),
        name=path.name,
        stem=path.stem,
        extension=path.suffix.lower(),
        size_mb=round(size_mb, 2),
        type=file_type,
    )


# ---------------------------------------------------------------------------
# Directory scanning (sync, run via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _scan_directory(
    root: Path, recursive: bool
) -> tuple[list[WorkspaceFileInfo], list[WorkspaceFileInfo], list[WorkspaceFileInfo]]:
    """Walk *root*, classify files, and return (videos, elan, features).

    When *recursive* is ``True`` the walk is bounded to ``MAX_SCAN_DEPTH``
    levels below *root* to avoid runaway traversal.
    """
    videos: list[WorkspaceFileInfo] = []
    elan_files: list[WorkspaceFileInfo] = []
    feature_files: list[WorkspaceFileInfo] = []

    root_depth = len(root.parts)

    def _visit(directory: Path) -> None:
        depth = len(directory.parts) - root_depth
        if recursive and depth > MAX_SCAN_DEPTH:
            return
        try:
            entries = sorted(directory.iterdir())
        except PermissionError:
            logger.warning("Permission denied: %s", directory)
            return

        for entry in entries:
            if entry.name.startswith("."):
                # Skip hidden files / directories
                continue
            if entry.is_dir():
                if recursive and depth < MAX_SCAN_DEPTH:
                    _visit(entry)
                continue
            if not entry.is_file():
                continue

            ext = entry.suffix.lower()
            if ext in VIDEO_EXTENSIONS:
                videos.append(_file_info(entry, "video"))
            elif ext in ELAN_EXTENSIONS:
                elan_files.append(_file_info(entry, "elan"))
            elif ext in FEATURE_EXTENSIONS:
                feature_files.append(_file_info(entry, "features"))

    _visit(root)
    return videos, elan_files, feature_files


# ---------------------------------------------------------------------------
# Auto-matching algorithm
# ---------------------------------------------------------------------------


def _auto_match(
    videos: list[WorkspaceFileInfo],
    elan_files: list[WorkspaceFileInfo],
    feature_files: list[WorkspaceFileInfo],
    manual_overrides: dict[str, str | None],
) -> tuple[list[WorkspaceMatch], list[WorkspaceFileInfo], list[WorkspaceFileInfo]]:
    """Match videos to ELAN annotation files by filename stem.

    Returns ``(matches, unmatched_videos, unmatched_elan)``.
    """

    # Build ELAN index: normalised_stem -> list[WorkspaceFileInfo]
    elan_index: dict[str, list[WorkspaceFileInfo]] = {}
    for ef in elan_files:
        stem_lower = ef.stem.lower()
        elan_index.setdefault(stem_lower, []).append(ef)
        # Also index with ``_annotations`` suffix stripped so that
        # ``video1_annotations.eaf`` can match ``video1.mp4``.
        if stem_lower.endswith("_annotations"):
            stripped = stem_lower[: -len("_annotations")]
            elan_index.setdefault(stripped, []).append(ef)

    # Build feature index similarly
    feat_index: dict[str, list[WorkspaceFileInfo]] = {}
    for ff in feature_files:
        feat_index.setdefault(ff.stem.lower(), []).append(ff)

    # Track which ELAN files have been consumed (by path)
    used_elan_paths: set[str] = set()

    matches: list[WorkspaceMatch] = []
    unmatched_videos: list[WorkspaceFileInfo] = []

    for video in videos:
        matched_elan: WorkspaceFileInfo | None = None

        # 1. Manual override takes priority
        if video.path in manual_overrides:
            override_path = manual_overrides[video.path]
            if override_path is not None:
                # Find the WorkspaceFileInfo for the override
                for ef in elan_files:
                    if ef.path == override_path:
                        matched_elan = ef
                        break
            # If override_path is None the user explicitly unpaired it.
        else:
            # 2. Automatic stem lookup
            stem_lower = video.stem.lower()
            candidates = elan_index.get(stem_lower, [])
            if candidates:
                # Prefer same-directory match
                video_dir = str(Path(video.path).parent)
                same_dir = [c for c in candidates if str(Path(c.path).parent) == video_dir]
                chosen = same_dir[0] if same_dir else candidates[0]
                if chosen.path not in used_elan_paths:
                    matched_elan = chosen

        if matched_elan is not None:
            used_elan_paths.add(matched_elan.path)

        # Associate feature files with the same stem
        matched_features = feat_index.get(video.stem.lower(), [])

        match = WorkspaceMatch(
            video=video,
            elan=matched_elan,
            features=matched_features,
        )
        if matched_elan is not None or matched_features:
            matches.append(match)
        else:
            # Still create a match entry for videos without annotations
            matches.append(match)

    # Unmatched ELAN files
    unmatched_elan = [ef for ef in elan_files if ef.path not in used_elan_paths]

    return matches, unmatched_videos, unmatched_elan


# ---------------------------------------------------------------------------
# Build a scan response from current state
# ---------------------------------------------------------------------------


def _build_response() -> WorkspaceScanResponse:
    """Build a ``WorkspaceScanResponse`` from in-memory state."""
    # Deserialise stored dicts back into Pydantic models where needed
    matches_raw = _workspace_state.get("matches", [])
    matches = [m if isinstance(m, WorkspaceMatch) else WorkspaceMatch(**m) for m in matches_raw]
    unmatched_videos_raw = _workspace_state.get("unmatched_videos", [])
    unmatched_videos = [
        v if isinstance(v, WorkspaceFileInfo) else WorkspaceFileInfo(**v)
        for v in unmatched_videos_raw
    ]
    unmatched_elan_raw = _workspace_state.get("unmatched_elan", [])
    unmatched_elan = [
        e if isinstance(e, WorkspaceFileInfo) else WorkspaceFileInfo(**e)
        for e in unmatched_elan_raw
    ]
    features_raw = _workspace_state.get("features", [])
    features = [
        f if isinstance(f, WorkspaceFileInfo) else WorkspaceFileInfo(**f) for f in features_raw
    ]

    total_videos = len(matches) + len(unmatched_videos)
    total_elan = sum(1 for m in matches if m.elan is not None) + len(unmatched_elan)
    matched_count = sum(1 for m in matches if m.elan is not None)

    return WorkspaceScanResponse(
        path=_workspace_state.get("path") or "",
        matches=matches,
        unmatched_videos=unmatched_videos,
        unmatched_elan=unmatched_elan,
        features=features,
        counts={
            "videos": total_videos,
            "elan": total_elan,
            "matched": matched_count,
            "features": len(features),
        },
        annotator_id=_workspace_state.get("annotator_id", ""),
    )


# ---------------------------------------------------------------------------
# Serialise Pydantic lists for JSON persistence
# ---------------------------------------------------------------------------


def _serialise_list(items: list) -> list[dict]:
    """Convert a list of Pydantic models (or dicts) to plain dicts."""
    out: list[dict] = []
    for item in items:
        if hasattr(item, "model_dump"):
            out.append(item.model_dump())
        elif isinstance(item, dict):
            out.append(item)
        else:
            out.append(dict(item))
    return out


# ============================================================================
# Endpoints
# ============================================================================


@router.post("/scan", response_model=WorkspaceScanResponse)
async def scan_workspace(request: WorkspaceScanRequest):
    """Scan a directory for videos, ELAN files, and features.

    Discovers files, auto-matches videos to annotations by stem, and
    persists the result for subsequent ``/status`` calls.
    """
    _load_state()

    # Validate path via the shared security helper
    root = validate_path(request.path, must_exist=True)
    if not root.is_dir():
        raise HTTPException(400, "Path must be a directory")

    # Run blocking I/O off the event loop
    videos, elan_files, feature_files = await asyncio.to_thread(
        _scan_directory, root, request.recursive
    )

    overrides: dict[str, str | None] = _workspace_state.get("manual_overrides", {})

    matches, unmatched_videos, unmatched_elan = _auto_match(
        videos, elan_files, feature_files, overrides
    )

    # Update in-memory state and persist
    _workspace_state["path"] = str(root)
    _workspace_state["matches"] = _serialise_list(matches)
    _workspace_state["unmatched_videos"] = _serialise_list(unmatched_videos)
    _workspace_state["unmatched_elan"] = _serialise_list(unmatched_elan)
    _workspace_state["features"] = _serialise_list(feature_files)

    await asyncio.to_thread(_save_state)

    return _build_response()


@router.get("/status", response_model=WorkspaceScanResponse)
async def workspace_status():
    """Return the current workspace state (no re-scan)."""
    _load_state()
    return _build_response()


@router.patch("/match", response_model=WorkspaceScanResponse)
async def manual_match(request: WorkspaceManualMatchRequest):
    """Manually pair (or unpair) a video with an ELAN file.

    Set ``elan_path`` to ``null`` to explicitly unpair a video.
    """
    _load_state()

    # Validate the video path
    validate_path(request.video_path, must_exist=True)

    if request.elan_path is not None:
        elan = validate_path(request.elan_path, must_exist=True)
        if elan.suffix.lower() not in ELAN_EXTENSIONS:
            raise HTTPException(
                400,
                f"File is not an ELAN annotation: {elan.suffix}",
            )

    overrides: dict[str, str | None] = _workspace_state.setdefault("manual_overrides", {})
    overrides[request.video_path] = request.elan_path

    # If we already have scan data, re-run matching with updated overrides
    if _workspace_state.get("path"):
        root = Path(_workspace_state["path"])
        if root.is_dir():
            videos, elan_files, feature_files = await asyncio.to_thread(_scan_directory, root, True)
            matches, unmatched_videos, unmatched_elan = _auto_match(
                videos, elan_files, feature_files, overrides
            )
            _workspace_state["matches"] = _serialise_list(matches)
            _workspace_state["unmatched_videos"] = _serialise_list(unmatched_videos)
            _workspace_state["unmatched_elan"] = _serialise_list(unmatched_elan)
            _workspace_state["features"] = _serialise_list(feature_files)

    await asyncio.to_thread(_save_state)
    return _build_response()


@router.post("/upload", response_model=WorkspaceScanResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload a video or ELAN file into the workspace upload directory.

    After saving the file, automatically rescans to include it in
    the workspace results.
    """
    if file.filename is None:
        raise HTTPException(400, "Filename is required")

    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALL_EXTENSIONS:
        allowed = ", ".join(sorted(ALL_EXTENSIONS))
        raise HTTPException(
            400,
            f"Unsupported file extension: {ext}. Allowed: {allowed}",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / safe_name

    # Stream upload to disk to avoid holding the full file in memory
    try:
        size = 0
        max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)  # 1 MiB chunks
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    # Clean up partial file
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(
                        413,
                        f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit",
                    )
                out.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(500, safe_error_detail("Upload failed", exc)) from exc

    # Update state and auto-scan
    _load_state()
    _workspace_state["upload_dir"] = str(UPLOAD_DIR)

    # If no workspace path, use the upload directory
    if not _workspace_state.get("path"):
        _workspace_state["path"] = str(UPLOAD_DIR)

    # Rescan to include the new file
    root = Path(_workspace_state["path"])
    videos, elan_files, feature_files = await asyncio.to_thread(_scan_directory, root, True)

    # Include uploads if in a different directory
    upload_path = UPLOAD_DIR
    if upload_path.is_dir() and upload_path != root:
        uv, ue, uf = await asyncio.to_thread(_scan_directory, upload_path, False)
        videos.extend(uv)
        elan_files.extend(ue)
        feature_files.extend(uf)

    overrides: dict[str, str | None] = _workspace_state.get("manual_overrides", {})
    matches, unmatched_videos, unmatched_elan = _auto_match(
        videos, elan_files, feature_files, overrides
    )

    _workspace_state["matches"] = _serialise_list(matches)
    _workspace_state["unmatched_videos"] = _serialise_list(unmatched_videos)
    _workspace_state["unmatched_elan"] = _serialise_list(unmatched_elan)
    _workspace_state["features"] = _serialise_list(feature_files)

    await asyncio.to_thread(_save_state)

    return _build_response()


@router.post("/fetch-url", response_model=WorkspaceScanResponse)
async def fetch_url(request: WorkspaceFetchUrlRequest):
    """Download a file from a URL into the workspace upload directory.

    After downloading, automatically rescans to include the new file
    in the workspace results.
    """
    try:
        import httpx  # lazy import -- optional dependency
    except ImportError:
        raise HTTPException(
            501,
            "httpx is not installed. Install it with: pip install httpx",
        )

    # Determine filename from request or URL
    if request.filename:
        safe_name = sanitize_filename(request.filename)
    else:
        url_path = request.url.rsplit("/", 1)[-1].split("?")[0]
        safe_name = sanitize_filename(url_path) if url_path else "download"

    ext = Path(safe_name).suffix.lower()
    if ext not in ALL_EXTENSIONS:
        allowed = ", ".join(sorted(ALL_EXTENSIONS))
        raise HTTPException(
            400,
            f"Unsupported file extension: {ext}. Allowed: {allowed}",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / safe_name

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, read=120.0),
            follow_redirects=True,
        ) as client:
            async with client.stream("GET", request.url) as resp:
                resp.raise_for_status()
                size = 0
                max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
                with open(dest, "wb") as out:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                        size += len(chunk)
                        if size > max_bytes:
                            out.close()
                            dest.unlink(missing_ok=True)
                            raise HTTPException(
                                413,
                                f"Download exceeds {MAX_UPLOAD_SIZE_MB} MB limit",
                            )
                        out.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(500, safe_error_detail("URL fetch failed", exc)) from exc

    _load_state()
    _workspace_state["upload_dir"] = str(UPLOAD_DIR)

    # If no workspace path, use the upload directory
    if not _workspace_state.get("path"):
        _workspace_state["path"] = str(UPLOAD_DIR)

    # Rescan to include the new file
    root = Path(_workspace_state["path"])
    videos, elan_files, feature_files = await asyncio.to_thread(_scan_directory, root, True)

    # Include uploads if in a different directory
    upload_path = UPLOAD_DIR
    if upload_path.is_dir() and upload_path != root:
        uv, ue, uf = await asyncio.to_thread(_scan_directory, upload_path, False)
        videos.extend(uv)
        elan_files.extend(ue)
        feature_files.extend(uf)

    overrides: dict[str, str | None] = _workspace_state.get("manual_overrides", {})
    matches, unmatched_videos, unmatched_elan = _auto_match(
        videos, elan_files, feature_files, overrides
    )

    _workspace_state["matches"] = _serialise_list(matches)
    _workspace_state["unmatched_videos"] = _serialise_list(unmatched_videos)
    _workspace_state["unmatched_elan"] = _serialise_list(unmatched_elan)
    _workspace_state["features"] = _serialise_list(feature_files)

    await asyncio.to_thread(_save_state)

    return _build_response()


@router.put("/annotator")
async def set_annotator_id(request: dict):
    """Set the annotator ID for ELAN exports."""
    _load_state()
    annotator_id = request.get("annotator_id", "").strip()
    _workspace_state["annotator_id"] = annotator_id
    await asyncio.to_thread(_save_state)
    return {"annotator_id": annotator_id}


@router.delete("/clear")
async def clear_workspace():
    """Clear the workspace state and optionally remove uploaded files."""
    global _state_loaded

    _workspace_state.update(
        {
            "path": None,
            "matches": [],
            "unmatched_videos": [],
            "unmatched_elan": [],
            "features": [],
            "manual_overrides": {},
            "upload_dir": None,
            "annotator_id": "",
        }
    )

    # Remove persisted state
    try:
        if WORKSPACE_JSON.exists():
            WORKSPACE_JSON.unlink()
    except OSError:
        logger.exception("Failed to remove workspace JSON")

    # Clean upload directory (non-blocking)
    if UPLOAD_DIR.exists():
        try:
            await asyncio.to_thread(shutil.rmtree, UPLOAD_DIR, True)
        except Exception:
            logger.exception("Failed to clean upload directory")

    _state_loaded = False

    return {"status": "cleared"}


@router.post("/rescan", response_model=WorkspaceScanResponse)
async def rescan_workspace():
    """Re-scan the current workspace directory for new files.

    Equivalent to calling ``/scan`` with the previously stored path.
    """
    _load_state()

    workspace_path = _workspace_state.get("path")
    upload_dir = _workspace_state.get("upload_dir")

    # If no workspace path but uploads exist, use the upload directory
    if not workspace_path and upload_dir and Path(upload_dir).is_dir():
        workspace_path = upload_dir
        _workspace_state["path"] = workspace_path

    if not workspace_path:
        raise HTTPException(400, "No workspace path configured. Scan a directory or upload files first.")

    root = Path(workspace_path)
    if not root.is_dir():
        raise HTTPException(404, "Previously configured workspace directory no longer exists.")

    # Validate the path is still allowed
    validate_path(workspace_path, must_exist=True)

    videos, elan_files, feature_files = await asyncio.to_thread(_scan_directory, root, True)

    # Also include uploads directory if present (and different from root)
    if upload_dir:
        upload_path = Path(upload_dir)
        if upload_path.is_dir() and upload_path != root:
            uv, ue, uf = await asyncio.to_thread(_scan_directory, upload_path, False)
            videos.extend(uv)
            elan_files.extend(ue)
            feature_files.extend(uf)

    overrides: dict[str, str | None] = _workspace_state.get("manual_overrides", {})

    matches, unmatched_videos, unmatched_elan = _auto_match(
        videos, elan_files, feature_files, overrides
    )

    _workspace_state["matches"] = _serialise_list(matches)
    _workspace_state["unmatched_videos"] = _serialise_list(unmatched_videos)
    _workspace_state["unmatched_elan"] = _serialise_list(unmatched_elan)
    _workspace_state["features"] = _serialise_list(feature_files)

    await asyncio.to_thread(_save_state)

    return _build_response()
