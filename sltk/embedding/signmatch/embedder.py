"""SignMatch embedder and spotter backends.

SignMatch is asymmetric: a dictionary clip and a window of continuous signing go
through different heads into one 512-d space. So the embedder, not the spotter,
owns how a dictionary clip becomes one vector (:meth:`embed_dictionary`), and the
spotter's dictionary extraction calls it instead of pooling window features.

Use the registry accessors rather than constructing directly:

    from sltk.embedding import get_spotter

    spotter = get_spotter("signmatch")
    result = spotter.spot_from_video("video.mp4", "segments.json", ["dictionary_videos/"])
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sltk.embedding.base import BaseVideoEmbedder, SpotterConfig
from sltk.embedding.pipeline import SignRepSpotter
from sltk.embedding.signmatch.config import EMBED_DIM, STRIDE, WINDOW, SignMatchConfig
from sltk.embedding.signmatch.model import load_signmatch
from sltk.embedding.signmatch.video import (
    dictionary_frame_indices,
    iter_continuous_windows,
    read_frames,
    read_window,
    to_model_input,
    to_windows,
    video_info,
)
from sltk.embedding.spotting_core import DictionaryResult
from sltk.exceptions import ValidationError

logger = logging.getLogger(__name__)


class SignMatchVideoEmbedder(BaseVideoEmbedder):
    """SignMatch video embedder: the model, its two branches and video windowing.

    * :meth:`embed_windows` — continuous branch: one vector per 32-frame window.
    * :meth:`embed_dictionary` — dictionary branch: one vector per isolated clip.
      :meth:`embed_video` / :meth:`embed_frames` use it too, since an isolated
      clip is what they embed.
    """

    name = "signmatch"

    def __init__(self, config: SignMatchConfig | None = None):
        self.config = config or SignMatchConfig()
        self.model: Any = None
        self._device: Any = None
        self._signrep: Any = None

    # -- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if self.model is not None:
            return
        from sltk.utils.device import resolve_device

        device = resolve_device(self.config.device)
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            device = "cpu"
        self._device = torch.device(device)

        checkpoint = self.config.checkpoint_path
        if checkpoint is None:
            from sltk.extraction.weights import get_weight_path

            checkpoint = get_weight_path("signmatch_checkpoint")
            if checkpoint is None:
                raise FileNotFoundError(
                    "SignMatch weights not found and could not be downloaded. Set "
                    "SLTK_SIGNMATCH_CHECKPOINT=/path/to/signmatch_rgb_v1.pt."
                )
        self.model = load_signmatch(checkpoint, self._device, batch_size=self.config.batch_size)

        if self.config.trim_dictionary:
            from sltk.embedding.registry import get_embedder

            self._signrep = get_embedder(
                "signrep", device=device, checkpoint_path=self.config.trim_checkpoint
            )

    def is_loaded(self) -> bool:
        return self.model is not None

    def close(self) -> None:
        self.model = None
        self._signrep = None

    # -- properties ---------------------------------------------------------
    @property
    def embedding_dim(self) -> int:
        return EMBED_DIM

    @property
    def device(self) -> Any:
        self.load()
        return self._device

    @property
    def segment_length(self) -> int:
        """Source frames one continuous window covers."""
        return (WINDOW - 1) * self.config.frame_stride + 1

    # -- backbone -------------------------------------------------------------
    def _encode(self, windows: torch.Tensor) -> torch.Tensor:
        amp = self.config.amp and self._device.type == "cuda"
        # Move one batch at a time: a streamed block can hold hundreds of windows
        # (19 MB each), which must not all land on the device at once.
        with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=amp):
            return torch.cat(
                [
                    self.model.encode(chunk.to(self._device, non_blocking=True))
                    for chunk in windows.split(self.config.batch_size)
                ]
            )

    # -- continuous branch (consumed by the spotter) ---------------------------
    def embed_windows(self, video_path, stride, need_active=True):
        """Embed every window of a continuous video, streaming it in blocks.

        Returns ``(features, None, frame_indices, fps, total_frames)``: features
        are ``(N, 512)``, L2-normalised and on the model's device; frame indices
        are each window's first source frame. SignMatch has no activity head, so
        ``need_active`` is ignored.
        """
        self.load()
        fps, total_frames = video_info(video_path)
        embeddings, starts = [], []
        blocks = iter_continuous_windows(
            video_path,
            frame_stride=self.config.frame_stride,
            stride=stride,
            block_frames=self.config.block_frames,
        )
        for windows, spans in blocks:
            embeddings.append(self.model.embed_clips(self._encode(windows)))
            starts += [start for start, _ in spans]
        if not embeddings:
            return None
        frame_indices = torch.tensor(starts, dtype=torch.long)
        return torch.cat(embeddings), None, frame_indices, fps, total_frames

    def embed_segment_crops(self, video_path, segments):
        """Embed the window centred on each segment with the continuous branch."""
        self.load()
        fps, total_frames = video_info(video_path)
        span = self.segment_length
        features = []
        for first in range(0, len(segments), self.config.batch_size):
            windows = []
            for seg in segments[first : first + self.config.batch_size]:
                seg_len = seg["end_frame"] - seg["start_frame"] + 1
                mid = seg["start_frame"] + seg_len // 2
                start = max(0, min(mid - span // 2, total_frames - span))
                frames = read_window(video_path, start, span)[:: self.config.frame_stride]
                windows.append(to_model_input(frames).permute(1, 0, 2, 3))  # (C, T, H, W)
            features.append(self.model.embed_clips(self._encode(torch.stack(windows))))
        return torch.cat(features), torch.arange(len(segments)), fps

    # -- dictionary branch ----------------------------------------------------
    def embed_dictionary_frames(self, frames, first: int | None = None, last: int | None = None):
        """Embed an isolated clip's RGB frames with the dictionary head.

        Args:
            frames: The clip's RGB uint8 frames.
            first: First frame of the signing (inclusive); ``None`` for the start,
                or the trimmed start when ``trim_dictionary`` is set.
            last: Last frame of the signing (inclusive); likewise.

        Returns:
            ``(embedding, features, (first, last))``: the ``(512,)`` L2-normalised
            clip embedding, the ``(N, 768)`` backbone features of its windows, and
            the frame span embedded.
        """
        self.load()
        model_input = None  # the whole clip, normalised, once trimming has built it
        if first is None and last is None and self._signrep is not None:
            from sltk.embedding.signmatch.trimming import active_span

            model_input = to_model_input(frames)
            first, last = active_span(self._signrep, model_input)
        first = 0 if first is None else first
        last = len(frames) - 1 if last is None else last
        indices = dictionary_frame_indices(first, last)
        if model_input is None:
            selected = to_model_input([frames[i] for i in indices])
        else:
            selected = model_input[torch.from_numpy(indices)]
        windows = to_windows(selected)
        features = self._encode(windows)
        embedding = self.model.embed_dictionary(features, torch.tensor([len(windows)]))[0]
        return embedding, features, (first, last)

    def embed_dictionary(
        self, video_path: str | Path, first: int | None = None, last: int | None = None
    ) -> np.ndarray:
        """Embed an isolated sign clip into one ``(512,)`` vector (dictionary branch)."""
        video_info(video_path)
        embedding, _, _ = self.embed_dictionary_frames(read_frames(video_path), first, last)
        return embedding.cpu().numpy()

    # -- duck-typed contract (consumed by SimilaritySearch) -------------------
    def embed_video(self, video_path, aggregation="mean", return_all_segments=False):
        """Embed an isolated clip into one L2-normalised vector (dictionary branch)."""
        _check_aggregation(aggregation)
        video_info(video_path)
        return self._clip_output(read_frames(video_path), return_all_segments)

    def embed_frames(self, frames, aggregation="mean", return_all_segments=False):
        """Embed an in-memory ``(T, H, W, C)`` RGB clip (dictionary branch)."""
        _check_aggregation(aggregation)
        return self._clip_output(list(frames), return_all_segments)

    def _clip_output(self, frames, return_all_segments):
        embedding, features, _ = self.embed_dictionary_frames(frames)
        vector = embedding.cpu().numpy()
        if not return_all_segments:
            return vector
        windows = self.model.embed_clips(features).cpu().numpy()
        return {
            "embedding": vector,
            "segments": windows,
            "latents": windows,
            "num_segments": len(windows),
        }


def _check_aggregation(aggregation: str) -> None:
    if aggregation != "mean":
        raise ValidationError(
            f"SignMatch embeds a clip with its dictionary head, not by pooling windows: "
            f"aggregation {aggregation!r} is not supported; leave it as 'mean'."
        )


class SignMatchSpotter(SignRepSpotter):
    """SignMatch gloss spotter.

    Matching, dictionary loading and the result types are
    :class:`~sltk.embedding.pipeline.SignRepSpotter`'s, which work with any
    embedder. Dictionary extraction uses SignMatch's dictionary head, and the
    default window stride is SignMatch's 16 frames.

    Example:
        from sltk.embedding import get_spotter
        spotter = get_spotter("signmatch")
        result = spotter.spot_from_video("video.mp4", "segments.json", ["dictionary_videos/"])
    """

    def __init__(
        self, embedder: SignMatchVideoEmbedder | None = None, config: SpotterConfig | None = None
    ):
        embedder = embedder or SignMatchVideoEmbedder()
        if not isinstance(embedder, SignMatchVideoEmbedder):
            raise ValidationError(
                f"The signmatch spotter needs the signmatch embedder, got {embedder.name!r}: "
                "a dictionary clip's vector comes from SignMatch's dictionary head."
            )
        super().__init__(embedder, config)
        self.signmatch: SignMatchVideoEmbedder = embedder

    @property
    def name(self) -> str:
        return "signmatch"

    def extract_dictionary(
        self, video_path: str | Path, method: str = "dictionary", stride: int = 1
    ) -> DictionaryResult:
        """Embed an isolated sign clip with the dictionary head.

        Args:
            video_path: Path to the clip.
            method: Only ``"dictionary"``; SignMatch does not pool windows.
            stride: Ignored; dictionary windows are fixed at 32 frames, stride 16.

        Returns:
            DictionaryResult holding the one clip vector.
        """
        if method != "dictionary":
            raise ValidationError(
                f"SignMatch embeds dictionary clips with its dictionary head; "
                f"method {method!r} is not supported."
            )
        fps, total_frames = video_info(video_path)
        embedding, _, (first, _) = self.signmatch.embed_dictionary_frames(read_frames(video_path))
        feature = embedding.cpu().numpy()
        return DictionaryResult(
            feature=feature,
            all_features=feature[None],
            active_probs=np.zeros(1, dtype=np.float32),
            frame_indices=np.array([first]),
            fps=fps,
            total_frames=total_frames,
            pooling_method="dictionary",
            source_path=str(video_path),
            segment_length=self.embedder.segment_length,
            embedder=self.embedder.name,
        )

    def load_dictionary(self, paths, feature_key="best_latent", deduplicate=False):
        """Load a dictionary, keeping every clip unless ``deduplicate`` is set.

        Unlike SignRep's, the default keeps all clips of a gloss, so different
        variants of a sign can match.
        """
        return super().load_dictionary(paths, feature_key=feature_key, deduplicate=deduplicate)

    def extract_dictionary_batch(
        self, input_dir, output_dir=None, method="dictionary", stride=1, resume=False
    ):
        return super().extract_dictionary_batch(input_dir, output_dir, method, stride, resume)

    def extract_continuous(self, video_path, stride=STRIDE):
        return super().extract_continuous(video_path, stride=stride)

    def spot_from_video(
        self,
        video_path,
        segments_json,
        dictionary_dirs,
        top_k=20,
        stride=STRIDE,
        segment_pooling="max",
        dict_feature_key="best_latent",
    ):
        return super().spot_from_video(
            video_path,
            segments_json,
            dictionary_dirs,
            top_k=top_k,
            stride=stride,
            segment_pooling=segment_pooling,
            dict_feature_key=dict_feature_key,
        )
