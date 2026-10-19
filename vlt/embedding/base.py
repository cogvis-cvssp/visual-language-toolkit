"""Base classes for video-embedding and gloss-spotting backends.

Three ABCs mirror the pose-extraction pattern:

* :class:`BasePoseEmbedder` — turns a clip of 2D RTMPose whole-body keypoints
  into one vector (no video decoding). Shares the duck-typed
  ``embed_video`` / ``is_loaded`` / ``embedding_dim`` contract with
  :class:`BaseVideoEmbedder`, so :class:`~vlt.embedding.similarity.SimilaritySearch`
  works with either.
* :class:`BaseVideoEmbedder` — turns video into embeddings. Exposes the
  duck-typed contract :class:`~vlt.embedding.similarity.SimilaritySearch` needs
  (``embed_video`` / ``is_loaded`` / ``embedding_dim``) **plus** a windowed
  contract (``embed_windows`` / ``embed_segment_crops``) that a spotter consumes.
* :class:`BaseSpotter` — backend-independent gloss spotting (dictionary build,
  pooling, cosine matching) parameterized by a :class:`BaseVideoEmbedder`.

Torch-free at module scope so ``import vlt`` / ``list_embedders`` stay torch-free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class BaseVideoEmbedder(ABC):
    """Abstract base class for video embedders.

    The embedder owns the heavy model and all video → feature extraction. Two
    tiers of contract:

    * **Duck-typed** (for ``SimilaritySearch``): :meth:`embed_video`,
      :meth:`embed_frames`, :meth:`is_loaded`, :attr:`embedding_dim`.
    * **Windowed** (for ``BaseSpotter``): :meth:`embed_windows`,
      :meth:`embed_segment_crops`, plus :attr:`device` / :attr:`segment_length` /
      :attr:`supports_active_probs`.
    """

    #: Registry name, recorded in saved dictionaries so stores from different
    #: models are never mixed.
    name: str = "custom"

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Length of the embedding vector."""

    @property
    @abstractmethod
    def device(self) -> Any:
        """Torch device the model runs on (spotters move tensors here)."""

    @property
    @abstractmethod
    def segment_length(self) -> int:
        """Sliding-window length in frames."""

    @property
    def supports_active_probs(self) -> bool:
        """Whether :meth:`embed_windows` can return meaningful activity probs."""
        return False

    @abstractmethod
    def load(self) -> None:
        """Load the heavy model (idempotent)."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model is loaded."""

    @abstractmethod
    def embed_windows(self, video_path: str | Path, stride: int, need_active: bool = True):
        """Embed every sliding window of a video.

        Returns ``(features, active_probs, frame_indices, fps, total_frames)`` (GPU
        tensors; ``active_probs`` may be ``None``), or ``None`` if no valid windows.
        """

    @abstractmethod
    def embed_segment_crops(self, video_path: str | Path, segments: list[dict]):
        """Embed the centered crop of each segment.

        Returns ``(features, seg_indices, fps)`` — ``features`` is ``(N_seg, D)``
        fp32 (not yet L2-normalized).
        """

    @abstractmethod
    def embed_video(
        self,
        video_path: str | Path,
        aggregation: str = "mean",
        return_all_segments: bool = False,
    ):
        """Embed a clip into one pooled, L2-normalized vector (duck-typed contract)."""

    @abstractmethod
    def embed_frames(
        self,
        frames,
        aggregation: str = "mean",
        return_all_segments: bool = False,
    ):
        """Embed an in-memory ``(T, H, W, C)`` frame array (duck-typed contract)."""

    def close(self) -> None:
        """Release the model. Override for backend-specific cleanup."""

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *exc):
        self.close()


class BasePoseEmbedder(ABC):
    """Abstract base class for embedders of 2D RTMPose whole-body pose clips.

    A *clip* is one isolated sign: ``T`` frames of RTMPose COCO-WholeBody-133
    keypoints. Every embedding method returns **L2-normalised** float32
    vectors, so cosine similarity is a dot product. Torch-free at module scope;
    backends import their framework lazily.

    Clips are passed either as a ``(T, 133, 3)`` array of ``(x, y,
    confidence)`` (the RTMPose extractor's layout: callers never split the
    confidence channel or apply a confidence threshold themselves) or as a
    ``(keypoints (T, 133, 2), scores (T, 133))`` pair. Coordinates must be in
    pixels (or scaled equally in x and y).

    Backends implement :meth:`embed_poses`; :meth:`embed_batch` (a loop),
    :meth:`embed_h5` and :meth:`embed_video` are provided.
    """

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Length of the embedding vector."""

    @property
    @abstractmethod
    def device(self) -> Any:
        """Device the model runs on."""

    @abstractmethod
    def load(self) -> None:
        """Load the model (idempotent)."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model is loaded."""

    @abstractmethod
    def embed_poses(self, keypoints: np.ndarray, scores: np.ndarray | None = None) -> np.ndarray:
        """Embed one clip into an L2-normalised ``(embedding_dim,)`` vector.

        Args:
            keypoints: ``(T, 133, 3)`` (x, y, confidence) when ``scores`` is
                ``None``; otherwise ``(T, 133, 2)`` pixel x, y.
            scores: ``(T, 133)`` confidences, or ``None``.
        """

    def embed_batch(self, clips: Sequence, batch_size: int = 1) -> np.ndarray:
        """Embed many clips into ``(N, embedding_dim)``, in input order.

        Each clip is a ``(T, 133, 3)`` array or a ``(keypoints, scores)`` pair.
        ``batch_size`` is a hint: backends whose output depends on batch
        composition must only batch clips for which that is harmless. The
        default embeds clips one at a time.
        """
        if not clips:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        return np.stack([self._embed_clip(c) for c in clips])

    def _embed_clip(self, clip) -> np.ndarray:
        if isinstance(clip, tuple):
            keypoints, scores = clip
            return self.embed_poses(keypoints, scores)
        return self.embed_poses(clip)

    def embed_h5(
        self,
        path: str | Path,
        start: int | None = None,
        end: int | None = None,
        person: int | None = None,
    ) -> np.ndarray:
        """Embed (a frame range of) one pose H5 file.

        Reads an VLT RTMPose H5 (``vlt extract rtmpose``) or a SignSeek-format
        H5 (see :class:`vlt.embedding.signseek.PoseClips`).

        Args:
            path: Pose H5 file.
            start: First frame (default 0).
            end: Last frame, **inclusive** (default: the last frame); clamped to
                the file.
            person: Person slot (default: the slot with the most valid frames).
        """
        from vlt.embedding.signseek.h5_loader import PoseClips

        keypoints, scores = PoseClips(path).clip(start, end, person)
        return self.embed_poses(keypoints, scores)

    def embed_video(self, video_path: str | Path, **kwargs: Any) -> np.ndarray:
        """Alias of :meth:`embed_h5` (given a pose H5 path, not a video), so
        :class:`~vlt.embedding.similarity.SimilaritySearch`, which calls
        ``embed_video(path)``, works unchanged."""
        return self.embed_h5(video_path, **kwargs)

    def close(self) -> None:
        """Release the model. Override for backend-specific cleanup."""

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass
class SpotterConfig:
    """Configuration shared by all spotters."""

    embedder: str = "signrep"
    device: str = "auto"
    stride: int = 4
    top_k: int = 20
    segment_pooling: str = "max"
    dict_feature_key: str = "best_latent"
    deduplicate: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from vlt.utils.device import resolve_device

        self.device = resolve_device(self.device)


class BaseSpotter(ABC):
    """Abstract base class for gloss spotters.

    A spotter wraps a :class:`BaseVideoEmbedder` and implements dictionary
    building + cosine matching. Selecting a spotter by name swaps the whole
    pipeline; the embedder it consumes is independently swappable.
    """

    def __init__(self, embedder: BaseVideoEmbedder, config: SpotterConfig | None = None):
        self.embedder = embedder
        self.config = config or SpotterConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical backend name (the value the registry/CLI accept)."""

    @abstractmethod
    def extract_dictionary(self, video_path, method: str = "middle", stride: int = 1):
        """Isolated sign clip -> one pooled dictionary feature."""

    @abstractmethod
    def extract_continuous(self, video_path, stride: int = 4):
        """Full video -> dense sliding-window features."""

    @abstractmethod
    def load_dictionary(self, paths, feature_key: str = "best_latent", deduplicate: bool = True):
        """Load a dictionary index from .npz directories and/or .pt files."""

    @abstractmethod
    def spot(self, features, segments, dictionary, top_k: int = 20, segment_pooling: str = "max"):
        """Match continuous features against a dictionary per segment."""

    @abstractmethod
    def spot_from_video(
        self,
        video_path,
        segments_json,
        dictionary_dirs,
        top_k: int = 20,
        stride: int = 4,
        segment_pooling: str = "max",
        dict_feature_key: str = "best_latent",
    ):
        """End-to-end: extract features then spot against a dictionary."""
