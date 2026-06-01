"""
SignRep configuration + aggregation helpers.

Holds :class:`SignRepConfig` (the embedder config, reused by
:class:`~sltk.embedding.pipeline.SignRepVideoEmbedder`) and the aggregation-name
resolver shared by the embedder's ``embed_video`` / ``embed_frames``. Torch-free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sltk.exceptions import ValidationError

logger = logging.getLogger(__name__)


def _get_default_checkpoint() -> Path:
    """Get default SignRep checkpoint from weight system or bundled location."""
    from sltk.extraction.weights import get_weight_path

    path = get_weight_path("signrep_checkpoint")
    if path:
        return path

    bundled = Path(__file__).parent.parent / "weights" / "signrep" / "ckpt.pt"
    return bundled


DEFAULT_CHECKPOINT = _get_default_checkpoint()


@dataclass
class SignRepConfig:
    """Configuration for SignRep model."""

    checkpoint_path: str | Path = field(default_factory=lambda: DEFAULT_CHECKPOINT)
    device: str = "auto"
    segment_length: int = 16  # Number of frames per segment
    stride: int = 2  # Stride between segments
    out_dim: int = 768
    mask_ratio: float = 0.0
    batch_size: int = 8
    num_workers: int = 4
    amp: bool = True
    preload: bool = False

    # Model architecture parameters (kept for backward compat)
    backbone_params: dict[str, Any] = field(
        default_factory=lambda: {
            "drop_path_rate": 0.0,
            "num_cls_tokens": 0,
        }
    )

    cls_head_params: dict[str, Any] = field(
        default_factory=lambda: {
            "latents_params": {"hidden_dim": 512, "out_dim": 384},
            "total_frames": 16,
            "projection_params": {
                "full_body_angles": {"hidden_dim": None, "output_dim": 22 * 2},
                "full_right_angles": {"hidden_dim": None, "output_dim": 41 * 2},
                "full_left_angles": {"hidden_dim": None, "output_dim": 41 * 2},
                "body_pose": {"hidden_dim": None, "output_dim": 61 * 3},
                "right_pose": {"hidden_dim": None, "output_dim": 21 * 3},
                "left_pose": {"hidden_dim": None, "output_dim": 21 * 3},
                "body_dist": {"hidden_dim": None, "output_dim": 12 * 22 * 3},
                "right_dist": {"hidden_dim": None, "output_dim": 5 * 11 * 3},
                "left_dist": {"hidden_dim": None, "output_dim": 5 * 11 * 3},
            },
        }
    )

    def __post_init__(self) -> None:
        # Resolve "auto" -> a concrete device at construction time, matching
        # ExtractionConfig / SegmenterConfig / SpotterConfig. resolve_device is
        # idempotent, so the embedder's load() re-resolving is harmless.
        from sltk.utils.device import resolve_device

        self.device = resolve_device(self.device)


# Mapping from old aggregation names to pipeline pooling methods.
#
# Only 'mean' and 'max' are meaningful and behave identically across both the
# embed_video (pipeline pooling) and embed_frames (in-process) code paths.
# 'first'/'last' previously aliased to the pipeline 'middle' pooling in
# embed_video while embed_frames implemented them literally, so the two entry
# points returned different embeddings for the same logical request. Rather than
# silently disagree, they are no longer supported (see _resolve_aggregation).
_AGGREGATION_TO_POOLING = {
    "mean": "mean_pool",
    "max": "max_pool",
}

# Aggregation names accepted by both embed_video and embed_frames.
_SUPPORTED_AGGREGATIONS = tuple(_AGGREGATION_TO_POOLING)


def _resolve_aggregation(aggregation: str) -> str:
    """Validate an aggregation name and return its pipeline pooling method.

    Raises ValueError for unknown/unsupported aggregations so that embed_video
    and embed_frames share one consistent contract.
    """
    try:
        return _AGGREGATION_TO_POOLING[aggregation]
    except KeyError:
        raise ValidationError(
            f"Unknown aggregation: {aggregation!r}. "
            f"Supported: {', '.join(_SUPPORTED_AGGREGATIONS)}"
        ) from None
