"""Base classes for video-embedding and gloss-spotting backends.

Two ABCs mirror the pose-extraction pattern:

* :class:`BaseVideoEmbedder` — turns video into embeddings. Exposes the
  duck-typed contract :class:`~sltk.embedding.similarity.SimilaritySearch` needs
  (``embed_video`` / ``is_loaded`` / ``embedding_dim``) **plus** a windowed
  contract (``embed_windows`` / ``embed_segment_crops``) that a spotter consumes.
* :class:`BaseSpotter` — backend-independent gloss spotting (dictionary build,
  pooling, cosine matching) parameterized by a :class:`BaseVideoEmbedder`.

Torch-free at module scope so ``import sltk`` / ``list_embedders`` stay torch-free.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
        from sltk.utils.device import resolve_device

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
