"""Locate the SignSeek weights folder (``config.json`` + ``model.safetensors``).

Torch-free. Mirrors :func:`sltk.indexing.base.resolve_index_weights_dir`.
"""

from __future__ import annotations

import os
from pathlib import Path

WEIGHT_FILES = ("config.json", "model.safetensors")


def _require_weight_files(folder: Path, source: str) -> Path:
    missing = [f for f in WEIGHT_FILES if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"SignSeek weights folder {folder} ({source}) is missing {', '.join(missing)}"
        )
    return folder


def resolve_signseek_weights_dir(weights_dir: str | Path | None = None) -> Path:
    """Resolve the local weights folder.

    Resolution order:
        1. ``weights_dir`` if given explicitly.
        2. ``SLTK_SIGNSEEK_DIR`` env var -- the folder itself, holding
           ``config.json`` and ``model.safetensors`` (make one from the released
           checkpoint with ``scripts/convert_signseek_checkpoint.py``).
        3. The SLTK weights cache (``<cache>/signseek/signseek-agcn-rtm/``),
           downloading from the weights hub any file that is missing, so an
           interrupted download is completed on the next call.

    Raises:
        FileNotFoundError: If an explicit folder is incomplete, or no weights
            can be resolved.
    """
    if weights_dir is not None:
        return _require_weight_files(Path(weights_dir), "weights_dir")

    env_dir = os.environ.get("SLTK_SIGNSEEK_DIR")
    if env_dir:
        return _require_weight_files(Path(env_dir), "SLTK_SIGNSEEK_DIR")

    from sltk.extraction.weights import get_weight_path

    # Resolve both files: each lookup downloads its file if it is missing, so a
    # cache holding only config.json (an interrupted download) gets repaired.
    config_path = get_weight_path("signseek_config")
    weights_path = get_weight_path("signseek_weights")
    if (
        config_path is not None
        and weights_path is not None
        and Path(config_path).parent == Path(weights_path).parent
    ):
        return Path(config_path).parent

    raise FileNotFoundError(
        "SignSeek weights not found. Set SLTK_SIGNSEEK_DIR=/path/to/folder (holding "
        "config.json and model.safetensors; create it from the released checkpoint with "
        "scripts/convert_signseek_checkpoint.py), pass weights_dir=, or set "
        "SLTK_AUTO_DOWNLOAD=1 to download them from the SLTK weights hub."
    )
