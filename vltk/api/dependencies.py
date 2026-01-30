"""
Shared dependencies and utilities for the VLTK API.

Contains validation functions, rate limiting helpers, and shared state.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from fastapi import HTTPException

# Rate limiting support (optional)
try:
    from slowapi import Limiter
    from slowapi.util import get_remote_address

    RATE_LIMITING_AVAILABLE = True
except ImportError:
    RATE_LIMITING_AVAILABLE = False
    Limiter = None  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)

# Type variable for decorator
F = TypeVar("F", bound=Callable[..., Any])

# ============================================================================
# Rate Limiting
# ============================================================================

# Global limiter instance (set by main.py)
limiter: Limiter | None = None


def set_limiter(lim: Limiter | None) -> None:
    """Set the global limiter instance."""
    global limiter
    limiter = lim


def rate_limit(limit: str) -> Callable[[F], F]:
    """
    Rate limit decorator that gracefully handles missing slowapi.

    Args:
        limit: Rate limit string (e.g., "5/minute", "100/hour")

    Returns:
        Decorator that applies rate limiting if available, or passes through otherwise.

    Example:
        @rate_limit("10/minute")
        async def my_endpoint():
            ...
    """

    def decorator(func: F) -> F:
        if RATE_LIMITING_AVAILABLE and limiter is not None:
            # Apply the limiter decorator
            return limiter.limit(limit)(func)  # type: ignore[return-value]
        return func

    return decorator


# ============================================================================
# Path Validation
# ============================================================================

# Security: Allowed root directories for file access
# Configure via environment variable or default to common paths
# Include /tmp for uploads and user home directory
_default_allowed = "/vol/research,/home,/tmp"
ALLOWED_ROOTS = [
    Path(p).expanduser().resolve()
    for p in os.environ.get("VLTK_ALLOWED_PATHS", _default_allowed).split(",")
    if p.strip()
]
# Also add the user's home directory explicitly (handles ~ expansion)
_user_home = Path.home()
if _user_home not in ALLOWED_ROOTS:
    ALLOWED_ROOTS.append(_user_home)


def validate_path(path: str, must_exist: bool = True, allow_creation: bool = False) -> Path:
    """
    Validate that a path is within allowed directories and optionally exists.

    Security: This function prevents path traversal attacks by:
    1. Checking for dangerous patterns BEFORE resolution (null bytes, encoded traversal)
    2. Checking for '..' as path components
    3. Verifying the resolved path is within ALLOWED_ROOTS
    4. Re-checking after resolution to prevent symlink attacks

    Args:
        path: The path to validate
        must_exist: If True, check that the file exists
        allow_creation: If True, validates parent directory for new files

    Returns:
        Resolved Path object

    Raises:
        HTTPException: If path is invalid or outside allowed directories
    """
    # Security: Block null bytes which can truncate paths in some systems
    if "\x00" in path:
        logger.warning(f"Path validation blocked null byte attack: {repr(path[:50])}")
        raise HTTPException(403, "Invalid path: null bytes not allowed")

    # Security: Block URL-encoded traversal attempts
    if "%2e" in path.lower() or "%2f" in path.lower():
        logger.warning(f"Path validation blocked encoded traversal: {path[:50]}")
        raise HTTPException(403, "Invalid path: encoded characters not allowed")

    # Block path traversal attempts BEFORE resolution
    # Check for '..' as a path component, not just substring
    path_obj = Path(path).expanduser()  # Expand ~ to user home directory
    if ".." in path_obj.parts:
        logger.warning(f"Path validation blocked traversal attempt: {path[:100]}")
        raise HTTPException(403, "Path traversal not allowed")

    try:
        resolved = path_obj.resolve(strict=False)
    except (OSError, ValueError) as e:
        logger.warning(f"Path validation failed to resolve: {path[:100]} - {e}")
        raise HTTPException(400, f"Invalid path: {e}")

    # Security: Re-check for '..' AFTER resolution (catches symlink attacks)
    # Compare resolved path string to ensure no traversal via symlinks
    if ALLOWED_ROOTS:
        is_allowed = any(
            resolved == root or resolved.is_relative_to(root) for root in ALLOWED_ROOTS
        )
        if not is_allowed:
            logger.warning(f"Path validation blocked access outside allowed roots: {resolved}")
            raise HTTPException(403, "Access denied: Path is outside allowed directories")

    if must_exist and not resolved.exists():
        raise HTTPException(404, f"File not found: {path}")

    # For file creation, validate parent directory exists and is allowed
    if allow_creation and not resolved.exists():
        parent = resolved.parent
        if not parent.exists():
            raise HTTPException(400, f"Parent directory does not exist: {parent}")
        # Ensure parent is also within allowed roots
        if ALLOWED_ROOTS:
            parent_allowed = any(
                parent == root or parent.is_relative_to(root) for root in ALLOWED_ROOTS
            )
            if not parent_allowed:
                logger.warning(
                    f"Path validation blocked file creation outside allowed roots: {resolved}"
                )
                raise HTTPException(
                    403, "Access denied: Cannot create files outside allowed directories"
                )

    return resolved


# ============================================================================
# Dataset Instance Cache
# ============================================================================
# Caches dataset instances to avoid re-parsing large JSON indexes on every request

_dataset_cache: dict[tuple[str, str], tuple[Any, float]] = {}
_dataset_cache_lock = threading.Lock()
DATASET_CACHE_TTL = 3600  # 1 hour (datasets are static, no need to reload frequently)

# Cache size limits to prevent unbounded memory growth
MAX_DATASET_CACHE_SIZE = 20
MAX_SEGMENTS_CACHE_SIZE = 50
MAX_VOCABULARY_CACHE_SIZE = 50

# Cache for loaded segments - avoid reloading for each analysis endpoint
_segments_cache: dict[tuple[str, int], tuple[dict, dict, float]] = {}
_segments_cache_lock = threading.Lock()
SEGMENTS_CACHE_TTL = 300  # 5 minutes for segment data

# Cache for vocabulary - avoid recomputing for each request
_vocabulary_cache: dict[str, tuple[dict, float]] = {}
_vocabulary_cache_lock = threading.Lock()
VOCABULARY_CACHE_TTL = 600  # 10 minutes for vocabulary


def _evict_oldest_cache_entry(cache: dict, lock: threading.Lock, max_size: int) -> None:
    """Evict the oldest entry from a timestamped cache if it exceeds max_size."""
    with lock:
        if len(cache) > max_size:
            # Find and remove the oldest entry (lowest timestamp)
            oldest_key = min(cache.keys(), key=lambda k: cache[k][-1])
            del cache[oldest_key]


def get_cached_dataset(name: str, split: str = "all") -> Any:
    """
    Get or create a cached dataset instance.

    Avoids re-parsing large JSON indexes on every request by caching dataset
    instances with a TTL.

    Args:
        name: Dataset name
        split: Dataset split (default "all")

    Returns:
        Cached or newly created dataset instance

    Raises:
        HTTPException: If dataset not found
    """
    from vltk.data.datasets import DATASETS

    if name not in DATASETS:
        raise HTTPException(404, f"Dataset not found: {name}")

    key = (name, split)
    current_time = time.time()

    # Check cache first
    with _dataset_cache_lock:
        if key in _dataset_cache:
            ds, ts = _dataset_cache[key]
            if current_time - ts < DATASET_CACHE_TTL:
                return ds
            # Expired, remove from cache
            del _dataset_cache[key]

    # Outside lock for initialization (may be slow)
    dataset_cls = DATASETS[name]
    dataset = dataset_cls(split=split)

    # Store in cache
    with _dataset_cache_lock:
        _dataset_cache[key] = (dataset, current_time)

    # Evict oldest entry if cache is too large
    _evict_oldest_cache_entry(_dataset_cache, _dataset_cache_lock, MAX_DATASET_CACHE_SIZE)

    return dataset


# ============================================================================
# File Stat/Exists Cache Helper
# ============================================================================
# Caches filesystem stat results to avoid redundant calls on network mounts


def check_video_path(path: Path | None, cache: dict | None = None) -> tuple[bool, float | None]:
    """
    Check if video exists and get size, with simple caching.

    Args:
        path: Path to check
        cache: Optional dict for caching results within a request

    Returns:
        Tuple of (exists, size_mb)
    """
    if path is None:
        return False, None

    key = str(path)
    if cache is not None and key in cache:
        return cache[key]

    try:
        exists = path.exists()
        size = path.stat().st_size / (1024 * 1024) if exists else None
        result = (exists, round(size, 2) if size else None)
    except (OSError, PermissionError):
        result = (False, None)

    if cache is not None:
        cache[key] = result
    return result


# ============================================================================
# Bounded Directory Scanning
# ============================================================================
# Replaces unbounded rglob() with depth-limited scanning


def scan_videos_bounded(
    root: Path,
    extensions: set[str],
    max_depth: int = 3,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """
    Recursively scan for video files with bounded depth and early termination.

    Uses os.scandir for efficiency instead of rglob.

    Args:
        root: Root directory to scan
        extensions: Set of valid extensions (lowercase, with dot)
        max_depth: Maximum recursion depth
        limit: Maximum number of videos to return

    Returns:
        List of video info dicts with path, name, size_mb
    """
    import os

    videos: list[dict[str, Any]] = []

    def _scan(current: Path, depth: int) -> None:
        if depth > max_depth or len(videos) >= limit:
            return

        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if len(videos) >= limit:
                        return

                    try:
                        if entry.is_file(follow_symlinks=False):
                            suffix = Path(entry.name).suffix.lower()
                            if suffix in extensions:
                                stat = entry.stat()
                                videos.append(
                                    {
                                        "path": entry.path,
                                        "name": entry.name,
                                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                                    }
                                )
                        elif entry.is_dir(follow_symlinks=False):
                            _scan(Path(entry.path), depth + 1)
                    except (OSError, PermissionError):
                        continue
        except (OSError, PermissionError):
            pass

    _scan(root, 0)
    return videos


# ============================================================================
# Segments Cache Functions for Analysis
# ============================================================================


def load_dataset_segments(
    name: str, max_samples: int = 500
) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """
    Load segments from a dataset for linguistic analysis.

    Uses cached dataset instances and segment caching for performance.
    Multiple analysis endpoints can share the same segment data without reloading.

    Returns:
        Tuple of (segments_by_file, signer_ids)
    """
    cache_key = (name, max_samples)
    current_time = time.time()

    # Check segment cache first (shared across analysis endpoints)
    with _segments_cache_lock:
        if cache_key in _segments_cache:
            segments_by_file, signer_ids, ts = _segments_cache[cache_key]
            if current_time - ts < SEGMENTS_CACHE_TTL:
                logger.debug(f"Using cached segments for {name} (max_samples={max_samples})")
                return segments_by_file, signer_ids
            # Expired, remove from cache
            del _segments_cache[cache_key]

    # Load fresh data
    dataset = get_cached_dataset(name, split="all")

    segments_by_file: dict[str, list[Any]] = {}
    signer_ids: dict[str, str] = {}

    for sample_id in dataset._index[:max_samples]:
        try:
            sample = dataset._load_sample(sample_id)
            if sample.segments:
                segments_by_file[sample.id] = sample.segments
                if sample.signer_id:
                    signer_ids[sample.id] = sample.signer_id
        except Exception as e:
            logger.debug(f"Failed to load sample {sample_id}: {e}")
            continue

    if not segments_by_file:
        raise HTTPException(400, f"No segments found in dataset: {name}")

    # Store in cache for reuse by other analysis endpoints
    with _segments_cache_lock:
        _segments_cache[cache_key] = (segments_by_file, signer_ids, current_time)
        logger.debug(f"Cached segments for {name} (max_samples={max_samples})")

    # Evict oldest entry if cache is too large
    _evict_oldest_cache_entry(_segments_cache, _segments_cache_lock, MAX_SEGMENTS_CACHE_SIZE)

    return segments_by_file, signer_ids


# Export cache variables for routers that need direct access
def get_vocabulary_cache() -> tuple[dict, threading.Lock, int]:
    """Get vocabulary cache, lock, and TTL for direct access."""
    return _vocabulary_cache, _vocabulary_cache_lock, VOCABULARY_CACHE_TTL


def get_segments_cache() -> tuple[dict, threading.Lock, int]:
    """Get segments cache, lock, and TTL for direct access."""
    return _segments_cache, _segments_cache_lock, SEGMENTS_CACHE_TTL
