"""SignSeek embedder: pose clip in, L2-normalised 128-d vector out.

Wraps the ported encoder (:mod:`vlt.embedding.signseek.model`) and preprocessing
(:mod:`vlt.embedding.signseek.preprocessing`). The module imports no torch at
module scope (so :class:`SignSeekEmbedderConfig` is importable without it); torch
is imported when a model is loaded.

Batching (D3): the encoder's squeeze-and-excitation pooling is not masked, so
padding a clip to a longer length changes its embedding (cosine ~0.98 for a
40-frame clip padded to 100). ``embed_batch`` therefore groups only clips of
*identical* length (after frame subsampling) and never pads, so every clip gets
the embedding it would get alone. With the default ``batch_size=1`` it is simply
one forward pass per clip, like SignSeek's own evaluation scripts.

Precision: the model runs in fp32 by default. ``dtype="bf16"`` (or ``"fp16"``) casts
the whole model and its inputs, as SignSeek's retrieval evaluation does (its
``--dtype`` default is bf16); the returned embedding is always float32 and
L2-normalised in fp32.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vlt.embedding.base import BasePoseEmbedder
from vlt.embedding.signseek.preprocessing import (
    MAX_FRAMES,
    as_xy_scores,
    preprocess_clip,
    sample_frames,
)

logger = logging.getLogger(__name__)

_PARTS = ("face_all", "body", "left", "right")
_DEFAULT_EMBEDDING_DIM = 128
_DTYPES = ("fp32", "bf16", "fp16")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class SignSeekEmbedderConfig:
    """Configuration for :class:`SignSeekEmbedder`.

    Attributes:
        weights_dir: Folder with ``config.json`` + ``model.safetensors``. ``None``
            resolves ``VLT_SIGNSEEK_DIR``, then the VLT weights cache (see
            :func:`~vlt.embedding.signseek.weights.resolve_signseek_weights_dir`).
            Not resolved until :meth:`SignSeekEmbedder.load`.
        device: Torch device string (``"auto"`` resolves to CUDA when available).
        batch_size: Max clips per forward pass in ``embed_batch``; only clips of
            identical length are ever batched together (see module docstring).
        max_frames: Longer clips are subsampled to this many evenly spaced
            frames. (The original draws a random sample; this is deterministic.)
        dtype: Model precision: ``"fp32"`` (default), ``"bf16"`` or ``"fp16"``. The
            released weights are stored in bf16 and SignSeek's retrieval evaluation
            runs the model in bf16. Half precision is meant for CUDA; embeddings
            differ slightly from fp32 ones, so a saved dictionary store is only
            reused with the same dtype.
    """

    weights_dir: str | Path | None = None
    device: str = "auto"
    batch_size: int = 1
    max_frames: int = MAX_FRAMES
    dtype: str = "fp32"

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {self.max_frames}")
        if self.dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}, got {self.dtype!r}")
        from vlt.utils.device import resolve_device

        self.device = resolve_device(self.device)


class SignSeekEmbedder(BasePoseEmbedder):
    """Embed isolated-sign pose clips with the released SignSeek encoder.

    Example:
        embedder = SignSeekEmbedder(SignSeekEmbedderConfig(weights_dir="signseek-agcn-rtm"))
        vec = embedder.embed_poses(keypoints)   # (T, 133, 3) -> (128,), unit length
    """

    name = "signseek"

    def __init__(self, config: SignSeekEmbedderConfig | None = None) -> None:
        self.config = config or SignSeekEmbedderConfig()
        self.model: Any = None
        self._device: Any = None
        self._torch_dtype: Any = None
        self._weights_sha256: str = ""

    # -- lifecycle -----------------------------------------------------------
    def load(self) -> None:
        if self.model is not None:
            return
        import torch

        from vlt.embedding.signseek.model import WEIGHTS_NAME, SignSeekEncoder
        from vlt.embedding.signseek.weights import resolve_signseek_weights_dir

        device = self.config.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            device = "cpu"
        self._device = torch.device(device)
        folder = resolve_signseek_weights_dir(self.config.weights_dir)
        logger.info("Loading SignSeek weights from %s", folder)
        model = SignSeekEncoder.from_pretrained(folder, map_location=self._device)
        self._weights_sha256 = _file_sha256(Path(folder) / WEIGHTS_NAME)
        self._torch_dtype = {
            "fp32": torch.float32,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.config.dtype]
        self.model = model.to(self._torch_dtype)

    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def embedding_dim(self) -> int:
        if self.model is not None:
            return int(self.model.config.feature_dim)
        return _DEFAULT_EMBEDDING_DIM  # the released model's, known before loading

    @property
    def device(self) -> Any:
        return self._device if self._device is not None else self.config.device

    @property
    def weights_sha256(self) -> str:
        """sha256 of the loaded ``model.safetensors`` file itself (not the
        provenance ``source_sha256`` in ``config.json``, which a re-saved or
        fine-tuned model would inherit); saved dictionaries key their validity on it."""
        self.load()
        return self._weights_sha256

    def close(self) -> None:
        self.model = None
        self._device = None
        self._torch_dtype = None
        self._weights_sha256 = ""

    # -- embedding -----------------------------------------------------------
    def embed_poses(self, keypoints: np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
        parts = self._prepare(*as_xy_scores(keypoints, scores))
        if not parts["body"].any():
            logger.warning(
                "Clip has fewer than 4 confident body keypoints (> 0.3); "
                "it is embedded as an all-zero input"
            )
        return self._forward([parts])[0]

    def embed_batch(self, clips: Sequence, batch_size: int | None = None) -> np.ndarray:
        """Embed many clips (see :meth:`BasePoseEmbedder.embed_batch`).

        Clips of identical length (after subsampling to ``max_frames``) are
        grouped into forward passes of at most ``batch_size`` (default: the
        config's); a clip is never padded, so results equal those of
        ``embed_poses`` clip by clip. Output order matches ``clips``.
        """
        size = self.config.batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError(f"batch_size must be >= 1, got {size}")
        if not len(clips):
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        prepared = []
        for clip in clips:
            xy, conf = as_xy_scores(*clip) if isinstance(clip, tuple) else as_xy_scores(clip)
            prepared.append(self._prepare(xy, conf))

        by_length: dict[int, list[int]] = defaultdict(list)
        for i, parts in enumerate(prepared):
            by_length[parts["body"].shape[0]].append(i)

        out = np.zeros((len(prepared), self.embedding_dim), dtype=np.float32)
        for indices in by_length.values():
            for k in range(0, len(indices), size):
                chunk = indices[k : k + size]
                out[chunk] = self._forward([prepared[i] for i in chunk])
        return out

    # -- internals -----------------------------------------------------------
    def _prepare(self, xy: np.ndarray, conf: np.ndarray) -> dict[str, np.ndarray]:
        """Subsample (> max_frames) and preprocess one clip."""
        if xy.ndim != 3 or xy.shape[0] == 0:
            raise ValueError(f"Cannot embed a clip of shape {xy.shape}: need T >= 1 frames")
        idx = sample_frames(xy.shape[0], self.config.max_frames)
        return preprocess_clip(xy[idx], conf[idx])

    def _forward(self, group: list[dict[str, np.ndarray]]) -> np.ndarray:
        """One forward pass over clips that all have the same length."""
        import torch
        import torch.nn.functional as F

        self.load()
        length = group[0]["body"].shape[0]
        if any(p["body"].shape[0] != length for p in group):
            raise ValueError("Internal error: a batch must hold clips of identical length")
        batch = {
            part: torch.from_numpy(np.stack([p[part] for p in group])).to(
                self._device, dtype=self._torch_dtype
            )
            for part in _PARTS
        }
        mask = torch.ones(len(group), length, dtype=torch.bool, device=self._device)
        with torch.inference_mode():
            emb = F.normalize(self.model(batch, mask).float(), dim=1)
        return emb.cpu().numpy().astype(np.float32, copy=False)
