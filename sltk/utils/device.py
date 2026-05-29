"""Cross-platform device detection for SLTK."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_cuda_warning_shown = False


def _check_nvidia_gpu_without_cuda() -> bool:
    """Detect an NVIDIA GPU when torch lacks CUDA support."""
    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return False


def auto_detect_device() -> str:
    """Return the best available torch device string.

    Priority: cuda > mps (opt-in) > cpu.
    MPS is only used when ``SLTK_ENABLE_MPS=1`` because PyTorch MPS
    support is still experimental and some operations may fail.

    Emits a one-time warning if an NVIDIA GPU is present but PyTorch
    was installed without CUDA support.
    """
    global _cuda_warning_shown

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        # Always return an indexed device — some downstream code parses an
        # integer GPU id from this (e.g. ``int(device.split(":")[-1])``) which
        # fails on the bare ``"cuda"`` form.
        return "cuda:0"

    # Warn once if NVIDIA GPU exists but torch has no CUDA
    if not _cuda_warning_shown and _check_nvidia_gpu_without_cuda():
        _cuda_warning_shown = True
        logger.warning(
            "NVIDIA GPU detected but PyTorch was installed without CUDA support. "
            "Falling back to CPU (extraction will be much slower).\n"
            "To enable GPU acceleration, reinstall PyTorch with CUDA:\n"
            "\n"
            "  pip uninstall torch torchvision\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118\n"
        )

    if (
        os.environ.get("SLTK_ENABLE_MPS", "0") == "1"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"

    return "cpu"


def resolve_device(device: str) -> str:
    """Resolve ``'auto'`` to a concrete device, pass through anything else."""
    if device == "auto":
        return auto_detect_device()
    return device


def is_cuda_device(device: object) -> bool:
    """Return ``True`` if *device* refers to a CUDA device."""
    return str(device).startswith("cuda")
