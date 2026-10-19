"""
Auto-download model weights from Hugging Face Hub.

Downloads weights on first use per model, caching them locally.
Respects VLT_WEIGHTS_DIR environment variable for custom cache location.

Usage:
    from vlt.weights.hub import ensure_weights

    # Download only what you need
    paths = ensure_weights("wilor")      # downloads WiLoR weights only
    paths = ensure_weights("segmenter")  # downloads segmenter weights only

    # Skip confirmation prompt (e.g. in scripts)
    paths = ensure_weights("wilor", confirm=False)

    # Or set VLT_AUTO_DOWNLOAD=1 to always skip prompts
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# HF repo containing all VLT weights
HF_REPO_ID = "cogvis-cvssp/vltk"

# License-gated models that cannot be auto-downloaded from HF.
# Users must register and download these from the official sites.
#
# ``archives`` drives the credentialed auto-download path in
# :mod:`vlt.weights.gated` (``vlt download-weights <model>``).  A model is one
# or more archives, each keyed by the name used in the links YAML:
#
#     "<archive_key>": {
#         "auth": bool,          # True  -> POST the portal login (download.php)
#                                # False -> plain GET (public direct download)
#         "extract_map": {       # member basename -> cache-relative destination
#             "<basename>": "body_models/.../<file>",
#         },
#     }
#
# The links YAML supplies each archive's URL (a flat ``model: url`` entry is
# treated as a single archive keyed by the model name).  Members are matched by
# basename, so the archive's internal folder depth does not matter.  Destinations
# follow the ``WEIGHT_PATHS_RELATIVE`` layout so the normal resolver finds them.
# Models without ``archives`` can only be placed manually (see
# :func:`print_license_model_instructions`).
LICENSE_GATED_MODELS: dict[str, dict] = {
    "mano": {
        "name": "MANO hand model",
        "url": "https://mano.is.tue.mpg.de",
        "files": "MANO_LEFT.pkl, MANO_RIGHT.pkl",
        "env_var": "VLT_MANO_DIR",
        "default_path": "body_models/mano",
        "archives": {
            # mano_v1_2.zip -> mano_v1_2/models/MANO_{LEFT,RIGHT}.pkl
            "mano": {
                "auth": True,
                "extract_map": {
                    "MANO_LEFT.pkl": "body_models/mano/MANO_LEFT.pkl",
                    "MANO_RIGHT.pkl": "body_models/mano/MANO_RIGHT.pkl",
                },
            },
        },
    },
    "smplx": {
        "name": "SMPL-X body model",
        "url": "https://smpl-x.is.tue.mpg.de",
        "files": (
            "SMPLX_NEUTRAL.npz, SMPLX_NEUTRAL.pkl, MANO_SMPLX_vertex_ids.pkl, "
            "SMPL-X__FLAME_vertex_ids.npy, smplx_vert_segmentation.json"
        ),
        "env_var": "VLT_SMPLX_MODEL",
        "default_path": "body_models/smplx/SMPLX_NEUTRAL.npz",
        "archives": {
            # models_smplx_v1_1.zip -> models/smplx/SMPLX_*.{npz,pkl}; grab both the
            # neutral .npz (VLT's canonical model) and the .pkl (some loaders /
            # the external smplx lib read the pickle form).
            "smplx": {
                "auth": True,
                "extract_map": {
                    "SMPLX_NEUTRAL.npz": "body_models/smplx/SMPLX_NEUTRAL.npz",
                    "SMPLX_NEUTRAL.pkl": "body_models/smplx/SMPLX_NEUTRAL.pkl",
                },
            },
            # smplx_mano_flame_correspondences.zip (gated, domain=smplx) -> the
            # cross-model vertex-id maps consumed by EHM's SMPL-X decoder.
            "correspondences": {
                "auth": True,
                "extract_map": {
                    "MANO_SMPLX_vertex_ids.pkl": "body_models/shared/MANO_SMPLX_vertex_ids.pkl",
                    "SMPL-X__FLAME_vertex_ids.npy": "body_models/shared/SMPL-X__FLAME_vertex_ids.npy",
                },
            },
            # Per-vertex body-part segmentation — a public raw .json from the
            # Meshcapade wiki (pinned commit), not an archive.
            "vert_segmentation": {
                "auth": False,
                "dest": "body_models/shared/smplx_vert_segmentation.json",
            },
        },
    },
    "flame": {
        "name": "FLAME face model",
        "url": "https://flame.is.tue.mpg.de",
        "files": (
            "generic_model.pkl, FLAME_masks.pkl, mediapipe_landmark_embedding.npz, "
            "l_eyelid.npy, r_eyelid.npy, flame_static_embedding.pkl, "
            "landmark_embedding.npy, neck_rings.json"
        ),
        "env_var": "VLT_FLAME_ASSETS_DIR",
        "default_path": "body_models/flame",
        # FLAME ships its assets across several downloads: the gated FLAME2020.zip
        # (the model itself, behind the login) plus public direct downloads — the
        # authors' file server (masks + mediapipe landmarks, zipped) and the
        # pixel3dmm GitHub repo (the eyelid blendshapes, raw .npy files).  An
        # archive spec is either ``extract_map`` (a ZIP) or ``dest`` (a raw file).
        "archives": {
            "flame_pkl": {
                "auth": True,
                # FLAME2020.zip ships one neutral model (generic_model.pkl). Keep
                # it under its own name (TEASER's flame resolver requires exactly
                # that) and also duplicate it as FLAME_GENERIC.pkl / FLAME_NEUTRAL.pkl
                # (the names SMPLFX and downstream loaders expect).
                "extract_map": {
                    "generic_model.pkl": [
                        "body_models/flame/generic_model.pkl",
                        "body_models/flame/FLAME_GENERIC.pkl",
                        "body_models/flame/FLAME_NEUTRAL.pkl",
                    ],
                },
            },
            "flame_masks": {
                "auth": False,
                "extract_map": {"FLAME_masks.pkl": "body_models/flame/FLAME_masks.pkl"},
            },
            "mediapipe_landmarks": {
                "auth": False,
                "extract_map": {
                    "mediapipe_landmark_embedding.npz": (
                        "body_models/shared/mediapipe_landmark_embedding.npz"
                    ),
                },
            },
            "l_eyelid": {"auth": False, "dest": "body_models/flame/l_eyelid.npy"},
            "r_eyelid": {"auth": False, "dest": "body_models/flame/r_eyelid.npy"},
            # Static landmark embedding — fetched from the vltk HF repo (public
            # resolve URL). Consumed by the FLAME body model during SMPLFX fitting,
            # so it must land in body_models/flame alongside the rest of the FLAME
            # assets that `download-weights flame` installs.
            "flame_static_embedding": {
                "auth": False,
                "dest": "body_models/flame/flame_static_embedding.pkl",
            },
            # Barycentric landmark embedding — public raw .npy from the DECA repo.
            "landmark_embedding": {
                "auth": False,
                "dest": "body_models/flame/landmark_embedding.npy",
            },
            # Neck-ring vertex indices — from the vltk HF repo (public resolve URL).
            # Mandatory for SMPLFX construction (the neck-blending path), so it must
            # land in body_models/flame with the other FLAME assets.
            "neck_rings": {
                "auth": False,
                "dest": "body_models/flame/neck_rings.json",
            },
        },
    },
}


# Default cache location
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "vlt" / "weights"

# Which HF repo files belong to each model
MODEL_FILES: dict[str, list[str]] = {
    "wilor": [
        "wilor/wilor_final.ckpt",
        "wilor/detector.pt",
        "wilor/model_config.yaml",
        # mano_mean_params.npz and selected_hand_ver.npy are not license-gated
        # (only MANO_LEFT/RIGHT.pkl are), so they can be auto-downloaded from
        # HF Hub alongside WiLoR.  They now live under body_models/mano/ with
        # the (gated) MANO models rather than under wilor/mano_data/.
        "body_models/mano/mano_mean_params.npz",
        "body_models/mano/selected_hand_ver.npy",
    ],
    "nlf": [
        "nlf/nlf_l_multi_0.3.2.torchscript",
        "nlf/yolov8x.pt",
        # SMPLX_to_J14.pkl lives NEXT TO the SMPL-X model in the vltk repo
        # (body_models/smplx/), not in shared/ — EHM's _shared() finds it there
        # via its smplx_assets_dir fallback, and the external smplx lib resolves
        # it relative to the model dir.
        "body_models/smplx/SMPLX_to_J14.pkl",
        # NOTE: the cross-model correspondence/segmentation assets consumed by
        # EHM's SMPL-X decoder (MANO_SMPLX_vertex_ids.pkl,
        # SMPL-X__FLAME_vertex_ids.npy, smplx_vert_segmentation.json) are NOT
        # mirrored here — they come via `vlt download-weights smplx` (see
        # LICENSE_GATED_MODELS["smplx"]). Likewise the FLAME eyelids and mediapipe
        # landmarks come via `vlt download-weights flame`.
    ],
    "signrep": [
        "signrep/ckpt.pt",
    ],
    "signmatch": [
        "signmatch/signmatch_rgb_v1.pt",
    ],
    "segmenter": [
        "segmenter/segmentor_v2.ckpt",
    ],
    "teaser": [
        "teaser/Teaser.pt",
        # FLAME assets mirrored (non-gated) in the vltk HF repo, needed to build
        # the FLAME body model (TEASER / SMPLFX). TeaserConfig.__post_init__
        # ensure_weights("teaser")s these even when Teaser.pt is already cached,
        # so `vlt extract teaser` fetches them. They are ALSO installed by
        # `vlt download-weights flame` (same cache paths) for the SMPLFX flow,
        # which never triggers a teaser download.
        #   - neck_rings.json: neck-blending vertex indices (mandatory for SMPLFX)
        #   - flame_static_embedding.pkl: static landmark barycentrics
        "body_models/flame/neck_rings.json",
        "body_models/flame/flame_static_embedding.pkl",
        # NOTE: the portal-sourced FLAME assets (generic_model.pkl, FLAME_masks.pkl,
        # mediapipe_landmark_embedding.npz, l/r_eyelid.npy, landmark_embedding.npy)
        # are NOT in this group — they come via `vlt download-weights flame`.
    ],
    "ipn": [
        "ipn/ipn-b/config.json",
        "ipn/ipn-b/model.safetensors",
        "ipn/ipn-m/config.json",
        "ipn/ipn-m/model.safetensors",
    ],
    # NOTE: there is no "smplfx" HF group any more. Everything SMPLFX needs is now
    # portal-sourced via `vlt download-weights {flame,smplx}`:
    #   - FLAME_NEUTRAL.pkl is generated from the FLAME2020 model (a copy of
    #     generic_model.pkl made by the flame downloader),
    #   - FLAME_masks.pkl is a gated FLAME asset,
    #   - the SMPL-X model + SMPL-X↔FLAME correspondence come from the smplx group.
    "signseek": [
        "signseek/signseek-agcn-rtm/config.json",
        "signseek/signseek-agcn-rtm/model.safetensors",
    ],
}

# Approximate download sizes per model group (MB)
MODEL_SIZES_MB: dict[str, float] = {
    "wilor": 2500.0,
    "nlf": 540.0,
    "signrep": 350.0,
    "signmatch": 250.0,
    "segmenter": 180.0,
    "teaser": 520.0,
    "ipn": 60.0,
    "signseek": 40.0,
}

# Map weight registry names (from weights.py) to model groups
WEIGHT_TO_MODEL: dict[str, str] = {
    "wilor_checkpoint": "wilor",
    "wilor_detector": "wilor",
    "wilor_config": "wilor",
    # Non-gated MANO extras bundled in the wilor group. Mapped here so they can
    # be auto-downloaded on their own when the main checkpoint is already
    # cached (ensure_weights only fetches the files that are actually missing).
    "wilor_mean_params": "wilor",
    "wilor_selected_hand_ver": "wilor",
    "nlf_model": "nlf",
    "nlf_detector": "nlf",
    "signrep_checkpoint": "signrep",
    "signmatch_checkpoint": "signmatch",
    "segmenter": "segmenter",
    "segmenter_v2": "segmenter",
    "teaser_checkpoint": "teaser",
    "ipn_b_config": "ipn",
    "ipn_b_weights": "ipn",
    "ipn_m_config": "ipn",
    "ipn_m_weights": "ipn",
    # SMPLFX weights (smplfx_flame_model/FLAME_NEUTRAL.pkl, smplfx_flame_masks,
    # smplfx_segmentation) are NOT listed here, nor are nlf_smplx / wilor_mano_dir
    # — they are license-gated / portal-sourced and fetched via
    # `vlt download-weights {smplx,mano,flame}` (see LICENSE_GATED_MODELS), not
    # from HF Hub.  (FLAME_NEUTRAL.pkl is a local copy of the FLAME2020 model made
    # by the flame downloader.)
    "signseek_config": "signseek",
    "signseek_weights": "signseek",
}


def _representative_env_var(model: str) -> str:
    """Pick the canonical override env var to show users for a model group.

    Derived from the authoritative ``ENV_OVERRIDES`` table in
    :mod:`vlt.extraction.weights` so prompts/errors never advertise a var
    name that wouldn't actually override the weight (e.g. the "segmenter"
    group resolves via ``VLT_SEGMENTER_CHECKPOINT``, not the v2 variant).
    """
    from vlt.extraction.weights import ENV_OVERRIDES

    # Prefer the weight whose registry name matches the model group exactly
    # (e.g. "segmenter" -> VLT_SEGMENTER_CHECKPOINT), falling back to any
    # weight that belongs to this model group.
    if model in ENV_OVERRIDES:
        return ENV_OVERRIDES[model]
    for weight_name, group in WEIGHT_TO_MODEL.items():
        if group == model and weight_name in ENV_OVERRIDES:
            return ENV_OVERRIDES[weight_name]
    return "VLT_WEIGHTS_DIR"


# Environment variable to advertise per model group when prompting the user.
# Built from the authoritative ENV_OVERRIDES table in weights.py rather than
# redefined here, so the two modules can never disagree.
MODEL_ENV_VARS: dict[str, str] = {model: _representative_env_var(model) for model in MODEL_FILES}


def get_cache_dir() -> Path:
    """Get the weights cache directory, respecting VLT_WEIGHTS_DIR env var."""
    env_dir = os.environ.get("VLT_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir)
    return _DEFAULT_CACHE_DIR


def _should_auto_download() -> bool:
    """Check if auto-download is enabled via environment variable."""
    return os.environ.get("VLT_AUTO_DOWNLOAD", "").lower() in ("1", "true", "yes")


def _prompt_download(model: str) -> bool:
    """
    Prompt the user for confirmation before downloading model weights.

    Shows model size and how to set paths manually. Returns True if the
    user confirms, False otherwise. Non-interactive sessions (no TTY)
    will always return False.
    """
    size_mb = MODEL_SIZES_MB.get(model, 0)
    env_var = MODEL_ENV_VARS.get(model, "VLT_WEIGHTS_DIR")
    cache_dir = get_cache_dir()

    if size_mb >= 1000:
        size_str = f"{size_mb / 1000:.1f} GB"
    else:
        size_str = f"{size_mb:.0f} MB"

    print(f"\n{'=' * 60}", file=sys.stderr)
    print(f"  VLT: {model.upper()} model weights not found locally", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)
    print(f"  Download size:  ~{size_str}", file=sys.stderr)
    print(f"  Source:         huggingface.co/{HF_REPO_ID}", file=sys.stderr)
    print(f"  Cache location: {cache_dir}/{model}/", file=sys.stderr)
    print("", file=sys.stderr)
    print("  To skip this prompt, set one of:", file=sys.stderr)
    print("    export VLT_AUTO_DOWNLOAD=1", file=sys.stderr)
    print(f"    export {env_var}=/path/to/your/weights", file=sys.stderr)
    print("    export VLT_WEIGHTS_DIR=/path/to/all/weights", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    # Check if we're in an interactive terminal
    if not sys.stdin.isatty():
        print("  Non-interactive session detected. Skipping download.", file=sys.stderr)
        print("  Set VLT_AUTO_DOWNLOAD=1 to enable automatic downloads.\n", file=sys.stderr)
        return False

    try:
        response = input("  Download now? [y/N]: ").strip().lower()
        return response in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print("", file=sys.stderr)
        return False


def ensure_weights(model: str, *, confirm: bool = True) -> dict[str, Path]:
    """
    Ensure all weight files for a model are downloaded.

    Downloads from Hugging Face Hub on first use. Subsequent calls
    return cached paths immediately. Prompts for confirmation before
    downloading unless ``confirm=False`` or ``VLT_AUTO_DOWNLOAD=1``.

    Args:
        model: Model name — one of "wilor", "nlf", "signrep", "signmatch", "segmenter", "teaser"
        confirm: If True (default), prompt user before downloading.
                 Set to False to download without prompting.

    Returns:
        Dict mapping relative file paths to their local absolute paths.

    Raises:
        ValueError: If model name is unknown.
        ImportError: If huggingface_hub is not installed.
        RuntimeError: If user declines the download.
    """
    if model not in MODEL_FILES:
        available = ", ".join(sorted(MODEL_FILES.keys()))
        raise ValueError(f"Unknown model '{model}'. Available: {available}")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError(
            "huggingface_hub is required for weight downloads. "
            "Install with: pip install huggingface_hub"
        )

    cache_dir = get_cache_dir()
    files = MODEL_FILES[model]
    paths: dict[str, Path] = {}

    # Check which files need downloading
    missing: list[str] = []
    for rel_path in files:
        local_path = cache_dir / rel_path
        if local_path.exists():
            paths[rel_path] = local_path
        else:
            print(f"Missing {rel_path} for {model} model. Will download to {local_path}.")
            missing.append(rel_path)

    # If everything is cached, return immediately
    if not missing:
        logger.debug("All %s weights found in cache at %s", model, cache_dir)
        print("All %s weights found in cache at %s", model, cache_dir)
        return paths

    # Prompt user before downloading
    if confirm and not _should_auto_download():
        if not _prompt_download(model):
            env_var = MODEL_ENV_VARS.get(model, "VLT_WEIGHTS_DIR")
            raise RuntimeError(
                f"Download declined for {model} weights. "
                f"Set {env_var}=/path/to/weights or VLT_AUTO_DOWNLOAD=1"
            )

    # Download missing files
    logger.info("Downloading %d file(s) for %s model...", len(missing), model)
    for rel_path in missing:
        logger.info("Downloading %s from %s...", rel_path, HF_REPO_ID)
        downloaded = hf_hub_download(  # type: ignore[call-overload]
            repo_id=HF_REPO_ID,
            filename=rel_path,
            local_dir=str(cache_dir),
            local_dir_use_symlinks=False,
        )
        paths[rel_path] = Path(downloaded)
        logger.info("Downloaded %s", rel_path)

    logger.info("All %s weights ready at %s", model, cache_dir)
    return paths


def print_license_model_instructions(model: str) -> None:
    """
    Print download instructions for a license-gated model.

    These models require registration on the authors' website and cannot be
    auto-downloaded. Call this when the required files are not found locally.

    Args:
        model: One of "mano" or "smplx".
    """
    info = LICENSE_GATED_MODELS.get(model)
    if not info:
        available = ", ".join(sorted(LICENSE_GATED_MODELS.keys()))
        raise ValueError(f"Unknown license-gated model '{model}'. Available: {available}")

    cache_dir = get_cache_dir()
    default_path = cache_dir / info["default_path"]

    print(f"\n{'=' * 60}", file=sys.stderr)
    print(f"  VLT: {info['name'].upper()} files not found", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)
    print(f"  {info['name']} requires registration and cannot be", file=sys.stderr)
    print("  auto-downloaded. Please obtain the files manually:", file=sys.stderr)
    print("", file=sys.stderr)
    print("  1. Register and download from:", file=sys.stderr)
    print(f"       {info['url']}", file=sys.stderr)
    print(f"  2. Required files: {info['files']}", file=sys.stderr)
    print("  3. Place them in the default location (no env var needed):", file=sys.stderr)
    print(f"       {default_path}", file=sys.stderr)
    print("     Or set an environment variable to a custom path:", file=sys.stderr)
    print(
        f"       export {info['env_var']}=/path/to/{info['files'].split(',')[0].strip()}",
        file=sys.stderr,
    )
    if info.get("archives"):
        print("", file=sys.stderr)
        print("  Already registered? Let VLT fetch it for you:", file=sys.stderr)
        print(f"       vlt download-weights {model}", file=sys.stderr)
    print(f"{'=' * 60}\n", file=sys.stderr)


def ensure_weight_by_name(name: str) -> Path | None:
    """
    Ensure a specific weight is available by its registry name.

    This is the integration point with weights.py — call this when
    the bundled/env path doesn't exist to auto-download.

    Args:
        name: Weight registry name (e.g., "wilor_checkpoint")

    Returns:
        Path to the weight file, or None if the weight name is unknown.
    """
    model = WEIGHT_TO_MODEL.get(name)
    if not model:
        return None

    from vlt.extraction.weights import WEIGHT_PATHS_RELATIVE

    paths = ensure_weights(model)
    rel_path = WEIGHT_PATHS_RELATIVE.get(name)
    if rel_path and rel_path in paths:
        return paths[rel_path]

    return None
