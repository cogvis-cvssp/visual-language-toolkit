"""
Weight path resolver for bundled model weights.

This module provides a centralized way to access bundled model weights,
with fallback support for environment variables, HF Hub auto-download,
and custom paths.

Resolution order:
1. Custom path (if provided)
2. Environment variable override
3. Bundled weights (vlt/weights/)
4. HF Hub cache (~/.cache/vlt/weights/)
5. Auto-download from HF Hub

Usage:
    from vlt.extraction.weights import get_weight_path, get_all_weights_status

    # Get path to a specific weight (auto-downloads if needed)
    wilor_path = get_weight_path("wilor_checkpoint")

    # Get status of all weights
    status = get_all_weights_status()
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import TypedDict

from vlt.exceptions import ModelNotFoundError

logger = logging.getLogger(__name__)

# Weights directory relative to this module
WEIGHTS_DIR = Path(__file__).parent.parent / "weights"

# Environment variable overrides
ENV_OVERRIDES = {
    "wilor_checkpoint": "VLT_WILOR_CHECKPOINT",
    "wilor_detector": "VLT_WILOR_DETECTOR",
    "wilor_config": "VLT_WILOR_CONFIG",
    "nlf_model": "VLT_NLF_MODEL",
    "nlf_smplx": "VLT_NLF_SMPLX",
    "smplx_model": "VLT_SMPLX_MODEL",
    "wilor_mano_dir": "VLT_MANO_DIR",
    "nlf_detector": "VLT_NLF_DETECTOR",
    "signrep_checkpoint": "VLT_SIGNREP_CHECKPOINT",
    "signmatch_checkpoint": "VLT_SIGNMATCH_CHECKPOINT",
    "segmenter": "VLT_SEGMENTER_CHECKPOINT",
    "segmenter_v2": "VLT_SEGMENTER_V2_CHECKPOINT",
    "teaser_checkpoint": "VLT_TEASER_CHECKPOINT",
    "teaser_face_detector": "VLT_TEASER_FACE_DETECTOR",
    # IPN (Index Proposal Network). "ipn" is not a weight name itself, but a
    # pseudo-key so vlt.weights.hub._representative_env_var("ipn") advertises
    # VLT_IPN_DIR (a folder containing ipn-b/ and ipn-m/). The IPN weights
    # have no per-file overrides: a model is a config.json + model.safetensors
    # pair, resolved together by vlt.indexing.base.resolve_index_weights_dir.
    "ipn": "VLT_IPN_DIR",
    # SignSeek: same pseudo-key pattern. VLT_SIGNSEEK_DIR is the folder holding
    # config.json + model.safetensors; no per-file overrides (see
    # vlt.embedding.signseek.weights.resolve_signseek_weights_dir).
    "signseek": "VLT_SIGNSEEK_DIR",
    "flame_model": "VLT_FLAME_MODEL",
    "flame_centroids": "VLT_FLAME_CENTROIDS",
    "flame_indices": "VLT_FLAME_INDICES",
    "smplfx_model": "VLT_SMPLFX_MODEL",
    "smplfx_flame_model": "VLT_SMPLFX_FLAME_MODEL",
    "smplfx_segmentation": "VLT_SMPLFX_SEGMENTATION",
    "smplfx_flame_masks": "VLT_SMPLFX_FLAME_MASKS",
    "smplfx_flame_corr": "VLT_SMPLFX_FLAME_CORR",
    "depth_anything_vits": "VLT_DEPTH_ANYTHING_VITS",
    "depth_anything_vitl": "VLT_DEPTH_ANYTHING_VITL",
    "smplx_assets_dir": "VLT_SMPLX_ASSETS_DIR",
    "flame_assets_dir": "VLT_FLAME_ASSETS_DIR",
    "shared_assets_dir": "VLT_SHARED_ASSETS_DIR",
}

# Relative paths within any weights directory (bundled or cache).
#
# Layout contract (mirrors the cogvis-cvssp/vltk HF repo):
#   - Task checkpoints live in per-model dirs: wilor/, nlf/, teaser/,
#     segmenter/, signrep/, signmatch/.
#   - Parametric human models and their shared assets live under body_models/:
#       body_models/smplx/  — SMPL-X neutral model            (license-gated)
#       body_models/mano/   — MANO L/R models + WiLoR extras  (models gated)
#       body_models/flame/  — FLAME model + face assets        (model gated)
#       body_models/shared/ — cross-model correspondence files (one copy)
WEIGHT_PATHS_RELATIVE = {
    "wilor_checkpoint": "wilor/wilor_final.ckpt",
    "wilor_detector": "wilor/detector.pt",
    "wilor_config": "wilor/model_config.yaml",
    "nlf_model": "nlf/nlf_l_multi_0.3.2.torchscript",
    "nlf_smplx": "body_models/smplx/SMPLX_NEUTRAL.npz",
    "smplx_model": "body_models/smplx/SMPLX_NEUTRAL.npz",
    "wilor_mano_dir": "body_models/mano",
    # Non-gated WiLoR extras that live alongside the (gated) MANO models. These
    # are first-class weights so they auto-download even when the main WiLoR
    # checkpoint is already cached (otherwise ensure_weights("wilor") never
    # fires and these small files get stranded). WiLoR consumes them via
    # cfg.MANO.MEAN_PARAMS and EHM's MANO wrapper via selected_hand_ver.npy.
    "wilor_mean_params": "body_models/mano/mano_mean_params.npz",
    "wilor_selected_hand_ver": "body_models/mano/selected_hand_ver.npy",
    "nlf_detector": "nlf/yolov8x.pt",
    "signrep_checkpoint": "signrep/ckpt.pt",
    "signmatch_checkpoint": "signmatch/signmatch_rgb_v1.pt",
    "segmenter": "segmenter/segmentor_v2.ckpt",
    "segmenter_v2": "segmenter/segmentor_v2.ckpt",
    "teaser_checkpoint": "teaser/Teaser.pt",
    # IPN (Index Proposal Network) — one config.json + model.safetensors pair
    # per sign language. vlt.indexing.base.resolve_index_weights_dir resolves
    # the *folder* (the parent of the config file), not just this one file.
    "ipn_b_config": "ipn/ipn-b/config.json",
    "ipn_b_weights": "ipn/ipn-b/model.safetensors",
    "ipn_m_config": "ipn/ipn-m/config.json",
    "ipn_m_weights": "ipn/ipn-m/model.safetensors",
    # SignSeek pose embedder — one config.json + model.safetensors pair.
    # vlt.embedding.signseek.weights.resolve_signseek_weights_dir resolves the
    # *folder* (the parent of the config file).
    "signseek_config": "signseek/signseek-agcn-rtm/config.json",
    "signseek_weights": "signseek/signseek-agcn-rtm/model.safetensors",
    # EHM asset directories (directories, not files — resolved from env or cache)
    "smplx_assets_dir": "body_models/smplx",
    "flame_assets_dir": "body_models/flame",
    "shared_assets_dir": "body_models/shared",
    # SMPLFX — SMPLX model reused from the shared body_models/smplx location.
    # _resolve_weight_paths takes resolved.parent.parent as model_path, so the
    # fitter also searches the legacy smplfx/smplx/ cache layout (see
    # smplfx_fitting._resolve_weight_paths) for backward compatibility.
    "smplfx_model": "body_models/smplx/SMPLX_NEUTRAL.npz",
    # FLAME neutral model for the SMPLFX face. Unlike the (upstream-gated)
    # generic_model.pkl used by TEASER, FLAME_NEUTRAL.pkl is mirrored in the vltk
    # HF repo and can be auto-downloaded. The vendored SMPLFX loads it as
    # <model_path>/flame/FLAME_NEUTRAL.pkl, matching this cache-relative path.
    "smplfx_flame_model": "body_models/flame/FLAME_NEUTRAL.pkl",
    # FLAME_masks.pkl is a gated FLAME asset, fetched from the FLAME portal via
    # `vlt download-weights flame` (not mirrored on HF). It still resolves from
    # this cache-relative path once downloaded.
    "smplfx_flame_masks": "body_models/flame/FLAME_masks.pkl",
    "smplfx_flame_corr": "body_models/shared/SMPL-X__FLAME_vertex_ids.npy",
    "smplfx_segmentation": "body_models/shared/smplx_vert_segmentation.json",
}

# Legacy cache layouts (pre-``body_models/`` reorg, vltk 2026-09-14).
#
# Before the vltk weights repo was reorganized under ``body_models/``, parametric
# models and shared assets were scattered across the task dirs and duplicated:
#   - SMPL-X lived in ``nlf/`` and ``smplfx/smplx/``
#   - MANO models + WiLoR extras lived in ``wilor/mano_data/``
#   - FLAME model + face assets lived in ``teaser/flame_assets/``
#   - cross-model correspondence files were duplicated across ``nlf/``,
#     ``teaser/flame_assets/`` and ``smplfx/``
#
# Existing user caches (~/.cache/vlt/weights) still hold files at these paths.
# We check them before triggering an auto-download so that upgrading vlt does
# not force a multi-GB re-download of weights the user already has.  Order
# matters: earlier candidates win.
LEGACY_WEIGHT_PATHS_RELATIVE: dict[str, list[str]] = {
    "nlf_smplx": ["nlf/SMPLX_NEUTRAL.npz", "smplfx/smplx/SMPLX_NEUTRAL.npz"],
    "smplx_model": ["nlf/SMPLX_NEUTRAL.npz", "smplfx/smplx/SMPLX_NEUTRAL.npz"],
    "smplfx_model": ["smplfx/smplx/SMPLX_NEUTRAL.npz", "nlf/SMPLX_NEUTRAL.npz"],
    "wilor_mano_dir": ["wilor/mano_data"],
    "smplfx_flame_masks": ["teaser/flame_assets/FLAME_masks.pkl"],
    "smplfx_flame_corr": [
        "nlf/SMPL-X__FLAME_vertex_ids.npy",
        "smplfx/SMPL-X__FLAME_vertex_ids.npy",
    ],
    "smplfx_segmentation": [
        "nlf/smplx_vert_segmentation.json",
        "smplfx/smplx/smplx_vert_segmentation.json",
    ],
    # EHM asset directories.
    "smplx_assets_dir": ["nlf", "smplfx/smplx"],
    "flame_assets_dir": ["teaser/flame_assets"],
    "shared_assets_dir": ["nlf", "teaser/flame_assets"],
}

# Comprehensive legacy→new file moves for migrating an existing cache into the
# ``body_models/`` layout.  Each entry is ``(legacy_relative, new_relative)``.
# Migration moves whole asset *groups* together (all FLAME files, all shared
# correspondence files, …) so directory-based resolvers such as
# ``_resolve_flame_assets`` never see a half-populated dir.  When the same new
# file has multiple possible legacy sources, the first that exists wins (later
# moves are skipped because the destination already exists).
_LEGACY_FILE_MOVES: list[tuple[str, str]] = [
    # SMPL-X neutral model
    ("nlf/SMPLX_NEUTRAL.npz", "body_models/smplx/SMPLX_NEUTRAL.npz"),
    ("smplfx/smplx/SMPLX_NEUTRAL.npz", "body_models/smplx/SMPLX_NEUTRAL.npz"),
    # Cross-model correspondence / shared assets
    ("nlf/MANO_SMPLX_vertex_ids.pkl", "body_models/shared/MANO_SMPLX_vertex_ids.pkl"),
    ("nlf/SMPL-X__FLAME_vertex_ids.npy", "body_models/shared/SMPL-X__FLAME_vertex_ids.npy"),
    ("smplfx/SMPL-X__FLAME_vertex_ids.npy", "body_models/shared/SMPL-X__FLAME_vertex_ids.npy"),
    # SMPLX_to_J14.pkl belongs next to the SMPL-X model (matches the vltk repo),
    # not in shared/.
    ("nlf/SMPLX_to_J14.pkl", "body_models/smplx/SMPLX_to_J14.pkl"),
    ("smplfx/smplx/SMPLX_to_J14.pkl", "body_models/smplx/SMPLX_to_J14.pkl"),
    ("nlf/mediapipe_landmark_embedding.npz", "body_models/shared/mediapipe_landmark_embedding.npz"),
    (
        "teaser/flame_assets/mediapipe_landmark_embedding.npz",
        "body_models/shared/mediapipe_landmark_embedding.npz",
    ),
    ("nlf/smplx_vert_segmentation.json", "body_models/shared/smplx_vert_segmentation.json"),
    (
        "smplfx/smplx/smplx_vert_segmentation.json",
        "body_models/shared/smplx_vert_segmentation.json",
    ),
    # FLAME model + face assets (gated + non-gated, migrated as one group)
    ("teaser/flame_assets/generic_model.pkl", "body_models/flame/generic_model.pkl"),
    ("teaser/flame_assets/FLAME_masks.pkl", "body_models/flame/FLAME_masks.pkl"),
    (
        "teaser/flame_assets/flame_static_embedding.pkl",
        "body_models/flame/flame_static_embedding.pkl",
    ),
    ("teaser/flame_assets/neck_rings.json", "body_models/flame/neck_rings.json"),
    ("teaser/flame_assets/landmark_embedding.npy", "body_models/flame/landmark_embedding.npy"),
    ("teaser/flame_assets/l_eyelid.npy", "body_models/flame/l_eyelid.npy"),
    ("teaser/flame_assets/r_eyelid.npy", "body_models/flame/r_eyelid.npy"),
    ("nlf/flame_l_eyelid.npy", "body_models/flame/l_eyelid.npy"),
    ("nlf/flame_r_eyelid.npy", "body_models/flame/r_eyelid.npy"),
]

# Legacy directories migrated wholesale (contents merged into the destination,
# skipping any file already present).  ``wilor/mano_data`` was a dedicated dir,
# so it is safe to relocate in full — unlike the shared task dirs (``nlf/`` etc.)
# which keep their own checkpoints and are never moved.
_LEGACY_DIR_MOVES: list[tuple[str, str]] = [
    ("wilor/mano_data", "body_models/mano"),
]

# Assets the external ``smplx`` library resolves *relative to the model
# directory* as ``<models_root>/<NAME>`` — i.e. one level ABOVE the ``smplx/``
# folder (it does ``Path(model_path)/".."/NAME`` where model_path is the resolved
# ``body_models/smplx`` dir, giving ``body_models/NAME``).  Their canonical homes
# differ (matching the vltk repo): SMPLX_to_J14.pkl sits in ``body_models/smplx``
# and smplx_vert_segmentation.json in ``body_models/shared``.  After migration we
# also replicate them into ``body_models/`` root so the mesh3d visualization path
# loads the J14 regressor / vertex mask without warnings.  Maps target file name
# (placed at ``body_models/<name>``) to its canonical source relative to the
# cache root.
_SMPLX_ADJACENT_ASSETS: dict[str, str] = {
    "SMPLX_to_J14.pkl": "body_models/smplx/SMPLX_to_J14.pkl",
    "smplx_vert_segmentation.json": "body_models/shared/smplx_vert_segmentation.json",
}

# Cache roots already migrated this process (keyed by str(path)) so the one-shot
# migration runs at most once per root.
_migrated_roots: set[str] = set()

# Default paths within the bundled weights directory
WEIGHT_PATHS = {name: WEIGHTS_DIR / rel_path for name, rel_path in WEIGHT_PATHS_RELATIVE.items()}

# Descriptions for UI display
WEIGHT_DESCRIPTIONS = {
    "wilor_checkpoint": "WiLoR hand pose model checkpoint",
    "wilor_detector": "YOLO hand detector for WiLoR",
    "wilor_config": "WiLoR model configuration",
    "nlf_model": "NLF SMPLX pose estimation model (TorchScript)",
    "nlf_smplx": "SMPLX body model neutral shape (path to SMPLX_NEUTRAL.npz)",
    "smplx_model": "SMPL-X neutral model — download from https://smpl-x.is.tue.mpg.de",
    "wilor_mano_dir": "MANO model directory — download from https://mano.is.tue.mpg.de",
    "wilor_mean_params": "WiLoR MANO mean parameters (non-gated, auto-downloaded)",
    "wilor_selected_hand_ver": "WiLoR selected hand vertex indices (non-gated, auto-downloaded)",
    "nlf_detector": "YOLOv8 body detector for NLF",
    "signrep_checkpoint": "SignRep video embedding model checkpoint",
    "signmatch_checkpoint": "SignMatch dictionary-to-video matching weights",
    "segmenter": "Sign segmentation model checkpoint",
    "segmenter_v2": "Sign segmentation model v2 (WiLoR-only)",
    "teaser_checkpoint": "TEASER FLAME face encoder checkpoint",
    "teaser_face_detector": "YOLOv8 face detector for TEASER",
    "ipn_b_config": "Index Proposal Network config (B model, BSL)",
    "ipn_b_weights": "Index Proposal Network weights (B model, BSL)",
    "ipn_m_config": "Index Proposal Network config (M model, DGS)",
    "ipn_m_weights": "Index Proposal Network weights (M model, DGS)",
    "signseek_config": "SignSeek pose embedder config",
    "signseek_weights": "SignSeek pose embedder weights",
    "flame_model": "FLAME 2020 generic face model (pickle)",
    "flame_centroids": "K-means centroids for expression classification (20 clusters)",
    "flame_indices": "Indices of interest (lower-face vertices) for classification",
    # SMPLFX
    "smplfx_model": "SMPLX neutral body model for SMPLFX fitting",
    "smplfx_flame_model": "FLAME neutral face model (PKL) for SMPLFX fitting (auto-downloaded)",
    "smplfx_segmentation": "SMPLX vertex segmentation JSON for collision detection",
    "smplfx_flame_masks": "FLAME vertex masks (PKL) for SMPLFX face fitting",
    "smplfx_flame_corr": "SMPLX-to-FLAME correspondence mapping (NPY)",
    # Depth Anything
    "depth_anything_vits": "Video Depth Anything ViT-S checkpoint",
    "depth_anything_vitl": "Video Depth Anything ViT-L checkpoint",
}


class WeightStatus(TypedDict):
    """Status information for a weight file."""

    path: str
    exists: bool
    size_mb: float
    source: str  # 'bundled', 'env', or 'missing'
    description: str


def _resolve_legacy_cache_path(name: str) -> Path | None:
    """Resolve a weight from a pre-``body_models/`` cache layout, if present.

    Before the vltk repo reorg (2026-09-14), weights lived at different relative
    paths inside the cache (see ``LEGACY_WEIGHT_PATHS_RELATIVE``).  Existing user
    caches still hold files at those old locations.  This checks both the
    configured cache dir (``VLT_WEIGHTS_DIR``/``get_cache_dir()``) and the
    default cache dir for each known legacy path, returning the first that
    exists so we can reuse it instead of re-downloading.

    Args:
        name: Weight registry name (e.g. ``"smplfx_flame_masks"``).

    Returns:
        Path to the legacy file/dir if found, else ``None``.
    """
    legacy_rel_paths = LEGACY_WEIGHT_PATHS_RELATIVE.get(name)
    if not legacy_rel_paths:
        return None

    try:
        from vlt.weights.hub import _DEFAULT_CACHE_DIR, get_cache_dir
    except (ImportError, ModuleNotFoundError):
        return None

    cache_dir = get_cache_dir()
    search_dirs = [cache_dir]
    if cache_dir != _DEFAULT_CACHE_DIR:
        search_dirs.append(_DEFAULT_CACHE_DIR)

    for search_dir in search_dirs:
        for rel_path in legacy_rel_paths:
            candidate = search_dir / rel_path
            if candidate.exists():
                return candidate

    return None


def _migrate_cache_root(root: Path) -> None:
    """Consolidate one cache root's pre-``body_models/`` files into the new layout.

    Moves whole asset groups (see :data:`_LEGACY_FILE_MOVES` /
    :data:`_LEGACY_DIR_MOVES`) so directory-based resolvers never see a
    half-populated dir.  A file is moved only if its destination doesn't already
    exist, so the operation is idempotent and never clobbers a good file.
    Failures are logged and skipped — the in-place legacy fallback still applies.
    """
    for legacy_rel, new_rel in _LEGACY_FILE_MOVES:
        src = root / legacy_rel
        dst = root / new_rel
        if not src.is_file() or dst.exists():
            continue
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            logger.info("Migrated cached weight to body_models/ layout: %s -> %s", src, dst)
        except OSError as e:
            logger.warning("Could not migrate %s -> %s: %s", src, dst, e)

    for legacy_rel, new_rel in _LEGACY_DIR_MOVES:
        src = root / legacy_rel
        if not src.is_dir():
            continue
        dst = root / new_rel
        try:
            dst.mkdir(parents=True, exist_ok=True)
            for child in src.iterdir():
                target = dst / child.name
                if target.exists():
                    continue
                shutil.move(str(child), str(target))
            logger.info("Migrated cached directory to body_models/ layout: %s -> %s", src, dst)
        except OSError as e:
            logger.warning("Could not migrate dir %s -> %s: %s", src, dst, e)

    # Replicate shared assets the external smplx lib expects next to the model.
    _ensure_smplx_adjacent_assets(root)

    # Best-effort tidy-up: remove legacy dirs left empty by the migration.
    _prune_empty_legacy_dirs(root)


def _ensure_smplx_adjacent_assets(root: Path) -> None:
    """Replicate assets where the external ``smplx`` lib looks for them.

    That lib resolves ``SMPLX_to_J14.pkl`` and ``smplx_vert_segmentation.json``
    as ``<models_root>/<NAME>`` (one level above the ``smplx/`` model dir), not
    from their canonical homes (``body_models/smplx`` and ``body_models/shared``
    respectively).  Copy each into ``body_models/`` so the mesh3d viz path finds
    them — copies (not moves) since the canonical copies are consumed elsewhere.
    """
    body_models = root / "body_models"
    # Only bother if there's actually an SMPL-X model dir to sit above.
    if not (body_models / "smplx").is_dir():
        return
    for name, src_rel in _SMPLX_ADJACENT_ASSETS.items():
        src = root / src_rel
        dst = body_models / name
        if not src.is_file() or dst.exists():
            continue
        try:
            shutil.copy2(str(src), str(dst))
            logger.info("Replicated asset for external smplx lib: %s -> %s", src, dst)
        except OSError as e:
            logger.warning("Could not replicate %s -> %s: %s", src, dst, e)


def _prune_empty_legacy_dirs(root: Path) -> None:
    """Remove now-empty legacy asset dirs (e.g. ``teaser/flame_assets``)."""
    legacy_dirs = {Path(rel).parent for rel, _ in _LEGACY_FILE_MOVES}
    legacy_dirs |= {Path(rel) for rel, _ in _LEGACY_DIR_MOVES}
    for rel_dir in legacy_dirs:
        d = root / rel_dir
        try:
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def migrate_legacy_weights_cache() -> None:
    """Migrate any pre-``body_models/`` cache into the new layout, in place.

    Runs at most once per cache root per process.  Safe to call eagerly from any
    resolution path (``get_weight_path`` and the EHM/FLAME directory resolvers)
    so an existing cache self-heals into the new layout on first access rather
    than triggering multi-GB re-downloads.
    """
    try:
        from vlt.weights.hub import _DEFAULT_CACHE_DIR, get_cache_dir
    except (ImportError, ModuleNotFoundError):
        return

    roots = [get_cache_dir()]
    if _DEFAULT_CACHE_DIR not in roots:
        roots.append(_DEFAULT_CACHE_DIR)

    for root in roots:
        key = str(root)
        if key in _migrated_roots:
            continue
        _migrated_roots.add(key)
        if root.exists():
            _migrate_cache_root(root)


def get_weight_path(name: str, custom_path: str | None = None) -> Path | None:
    """
    Get path to a bundled or configured weight file.

    Resolution order:
    1. Custom path (if provided and exists)
    2. Environment variable override
    3. Bundled weights directory

    Args:
        name: Weight identifier (e.g., 'wilor_checkpoint', 'nlf_detector')
        custom_path: Optional user-specified path to use instead

    Returns:
        Path to the weight file if found, None otherwise

    Example:
        >>> path = get_weight_path("wilor_checkpoint")
        >>> if path:
        ...     model.load_weights(path)
    """
    # Check custom path first
    if custom_path:
        custom = Path(custom_path)
        if custom.exists():
            return custom

    # Check environment variable
    env_var = ENV_OVERRIDES.get(name)
    if env_var:
        env_path = os.environ.get(env_var)
        if env_path:
            env_path_obj = Path(env_path)
            if env_path_obj.exists():
                return env_path_obj

    # Check bundled weights
    bundled = WEIGHT_PATHS.get(name)
    if bundled and bundled.exists():
        return bundled

    # Check HF cache directory
    try:
        from vlt.weights.hub import _DEFAULT_CACHE_DIR, WEIGHT_TO_MODEL, get_cache_dir
    except (ImportError, ModuleNotFoundError):
        return None

    rel_path = WEIGHT_PATHS_RELATIVE.get(name)
    if rel_path:
        # Consolidate any legacy-layout cache into body_models/ *before* looking
        # anything up.  This must run eagerly rather than only on a miss: several
        # weights resolve to a *directory* (the EHM asset dirs), and a dir that
        # merely exists — e.g. a body_models/shared/ holding only some files —
        # would otherwise be returned as-is, shadowing sibling files still
        # stranded in the old layout (nlf/, teaser/flame_assets/, …) and never
        # triggering the migration.  It is guarded to run once per cache root.
        migrate_legacy_weights_cache()

        cache_dir = get_cache_dir()
        cached = cache_dir / rel_path
        if cached.exists():
            return cached
        # VLT_WEIGHTS_DIR may redirect get_cache_dir() to a directory that
        # doesn't contain this particular weight; fall back to the default
        # cache location (~/.cache/vlt/weights/) so weights placed there by
        # earlier downloads are still found.
        if cache_dir != _DEFAULT_CACHE_DIR:
            default_cached = _DEFAULT_CACHE_DIR / rel_path
            if default_cached.exists():
                return default_cached

    # Fall back to resolving a legacy path in place, in case migration could not
    # move it (e.g. a read-only cache or cross-device error).
    legacy = _resolve_legacy_cache_path(name)
    if legacy is not None:
        logger.info(
            "Weight '%s' resolved from legacy cache layout at %s (pre-body_models reorg).",
            name,
            legacy,
        )
        return legacy

    # Auto-download from HF Hub if this is a known model weight
    model = WEIGHT_TO_MODEL.get(name)
    if model and rel_path:
        try:
            from vlt.weights.hub import ensure_weights

            logger.info("Weight '%s' not found locally, downloading from HF Hub...", name)
            paths = ensure_weights(model)
            if rel_path in paths:
                return paths[rel_path]
        except Exception as e:
            env_var = ENV_OVERRIDES.get(name, "VLT_WEIGHTS_DIR")
            logger.warning(
                "Failed to download weight '%s' from HF Hub: %s. "
                "Set %s=/path/to/weights or VLT_AUTO_DOWNLOAD=1",
                name,
                e,
                env_var,
            )

    return None


def get_all_weights_status() -> dict[str, WeightStatus]:
    """
    Get status of all known weight files.

    Returns:
        Dictionary mapping weight names to their status including
        path, existence, size, source, and description.

    Example:
        >>> status = get_all_weights_status()
        >>> for name, info in status.items():
        ...     print(f"{name}: {'Found' if info['exists'] else 'Missing'}")
    """
    result = {}

    for name, bundled_path in WEIGHT_PATHS.items():
        # Check sources in order of priority
        env_var = ENV_OVERRIDES.get(name)
        env_path = os.environ.get(env_var) if env_var else None

        if env_path:
            path = Path(env_path)
            source = "env"
        else:
            path = bundled_path
            source = "bundled"

        exists = path.exists()

        try:
            size_mb = path.stat().st_size / (1024 * 1024) if exists else 0.0
        except (OSError, PermissionError):
            size_mb = 0.0

        result[name] = WeightStatus(
            path=str(path),
            exists=exists,
            size_mb=round(size_mb, 2),
            source=source if exists else "missing",
            description=WEIGHT_DESCRIPTIONS.get(name, ""),
        )

    return result


def ensure_weights_available(required: list[str]) -> dict[str, Path]:
    """
    Ensure all required weights are available.

    Args:
        required: List of weight names that must be available

    Returns:
        Dictionary mapping weight names to their paths

    Raises:
        FileNotFoundError: If any required weight is missing

    Example:
        >>> paths = ensure_weights_available(["wilor_checkpoint", "wilor_detector"])
        >>> extractor.load_model(checkpoint=paths["wilor_checkpoint"])
    """
    paths = {}
    missing = []

    for name in required:
        path = get_weight_path(name)
        if path:
            paths[name] = path
        else:
            missing.append(name)

    if missing:
        missing_str = ", ".join(missing)
        raise ModelNotFoundError(
            missing_str,
            path=str(WEIGHTS_DIR),
        )

    return paths
