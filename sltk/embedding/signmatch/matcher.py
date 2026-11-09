"""SignMatcher: match dictionary signs to sign language video in a few lines.

Example:
    from sltk.embedding.signmatch import SignMatcher

    matcher = SignMatcher.from_videos(["dictionary/"])
    matcher.lookup("clip.mp4", k=5)                          # which sign is this clip?
    matcher.find("signing.mp4", glosses=["HOUSE"])           # where is HOUSE signed?
    matcher.gloss_segments("signing.mp4", "segments.json")   # gloss each segment
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from sltk.embedding.signmatch.config import STRIDE
from sltk.embedding.spotting_core import (
    DictionaryIndex,
    SpottingResult,
    frame_to_ms,
    locate_entries,
    segments_for_video,
)
from sltk.exceptions import ValidationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GlossMatch:
    """One dictionary entry ranked against a query clip."""

    gloss: str
    score: float
    entry: str  # the dictionary video's file stem


@dataclass(frozen=True)
class SignHit:
    """Where a dictionary sign was found in a continuous video.

    ``end_frame`` is inclusive, as in segment JSON; ``end_ms`` is the end of
    that frame.
    """

    gloss: str
    entry: str
    start_frame: int
    end_frame: int
    start_ms: int
    end_ms: int
    score: float


class SignMatcher:
    """A SignMatch model with a loaded dictionary.

    Build one with :meth:`from_videos` (dictionary clips) or
    :meth:`from_dictionary` (already-embedded ``.npz`` folders or ``.pt`` files).
    The model is the cached ``get_spotter("signmatch")`` one, so several matchers
    share it.

    Dictionary clips are named ``<GLOSS>.mp4`` or ``<GLOSS>-<id>.mp4``; the gloss
    is the stem without a numeric ``-<id>`` suffix.
    """

    def __init__(self, spotter, dictionary: DictionaryIndex):
        self.spotter = spotter
        self.dictionary = dictionary

    @classmethod
    def from_videos(
        cls,
        dictionary_dirs: Sequence[str | Path],
        *,
        cache_dir: str | Path | None = None,
        deduplicate: bool = False,
        device: str = "auto",
        **config,
    ) -> SignMatcher:
        """Embed folders of dictionary clips.

        Args:
            dictionary_dirs: Folders of isolated sign clips.
            cache_dir: Save each clip's embedding as ``.npz`` under
                ``<cache_dir>/<folder name>/`` and reuse it next time. Without it
                the clips are embedded in memory on every call.
            deduplicate: Keep only the first clip of each gloss. Off by default, so
                every clip stays its own entry and different variants of a sign can
                all match.
            device: Torch device, or ``"auto"``.
            **config: :class:`SignMatchConfig` fields, e.g. ``trim_dictionary=True``
                or ``checkpoint_path=...``.
        """
        spotter = _spotter(device, config)
        sources: list[str | Path] = list(dictionary_dirs)
        if cache_dir is not None:
            sources = []
            for directory in map(Path, dictionary_dirs):
                out = Path(cache_dir) / directory.name
                spotter.extract_dictionary_batch(directory, out, resume=True)
                sources.append(out)
        return cls(spotter, spotter.load_dictionary(sources, deduplicate=deduplicate))

    @classmethod
    def from_dictionary(
        cls,
        paths: Sequence[str | Path],
        *,
        deduplicate: bool = False,
        device: str = "auto",
        **config,
    ) -> SignMatcher:
        """Load an embedded dictionary: ``.npz`` folders and/or ``.pt`` files."""
        spotter = _spotter(device, config)
        return cls(spotter, spotter.load_dictionary(list(paths), deduplicate=deduplicate))

    @property
    def glosses(self) -> list[str]:
        """The dictionary's glosses, in entry order."""
        return list(self.dictionary.glosses)

    def __len__(self) -> int:
        return len(self.dictionary)

    def lookup(self, video_path: str | Path, k: int = 5) -> list[GlossMatch]:
        """Rank the dictionary against an isolated sign clip, best first."""
        query = self.spotter.embedder.embed_video(video_path)
        query = torch.from_numpy(query).to(self.dictionary.features.device)
        scores = self.dictionary.features @ query
        top = torch.topk(scores, min(k, len(self.dictionary)))
        return [
            GlossMatch(self.dictionary.glosses[i], round(s, 4), self.dictionary.filenames[i])
            for s, i in zip(top.values.tolist(), top.indices.tolist())
        ]

    def find(
        self,
        video_path: str | Path,
        glosses: Sequence[str] | None = None,
        top_k: int = 10,
        per_gloss: int = 1,
        gap: int | None = None,
        threshold: float | None = None,
        stride: int = STRIDE,
    ) -> list[SignHit]:
        """Find where dictionary signs occur in a continuous video, best first.

        No segmentation is needed: every window of the video is scored against
        the dictionary.

        Args:
            video_path: Continuous signing video.
            glosses: Only look for these; ``None`` for the whole dictionary.
            top_k: Most hits to return.
            per_gloss: Most hits per dictionary entry.
            gap: Minimum frames between two hits of one entry; defaults to one
                window.
            threshold: Drop hits scoring below this.
            stride: Frames between windows.
        """
        entries = list(range(len(self.dictionary)))
        if glosses is not None:
            wanted = set(glosses)
            entries = [i for i in entries if self.dictionary.glosses[i] in wanted]
            missing = wanted - {self.dictionary.glosses[i] for i in entries}
            if missing:
                raise ValidationError(f"Not in the dictionary: {', '.join(sorted(missing))}")

        embedder = self.spotter.embedder
        result = embedder.embed_windows(video_path, stride)
        if result is None:
            return []
        features, _, frame_indices, fps, total_frames = result
        index = torch.tensor(entries, device=self.dictionary.features.device)
        scores = features @ self.dictionary.features[index].T
        starts = frame_indices.tolist()
        span = embedder.segment_length
        floor = -1.0 if threshold is None else threshold
        hits = []
        for window, column, score in locate_entries(
            scores,
            starts,
            top_k,
            per_entry=per_gloss,
            gap=span if gap is None else gap,
            floor=floor,
        ):
            entry = entries[column]
            start = starts[window]
            end = min(start + span, total_frames) - 1 if total_frames else start + span - 1
            hits.append(
                SignHit(
                    gloss=self.dictionary.glosses[entry],
                    entry=self.dictionary.filenames[entry],
                    start_frame=start,
                    end_frame=end,
                    start_ms=frame_to_ms(start, fps),
                    end_ms=frame_to_ms(end + 1, fps),
                    score=round(score, 4),
                )
            )
        return hits

    def gloss_segments(
        self,
        video_path: str | Path,
        segments: str | Path | list[dict],
        k: int = 5,
        stride: int = STRIDE,
        pooling: str = "max",
    ) -> SpottingResult:
        """Rank the dictionary for each segment of a continuous video.

        Args:
            video_path: Continuous signing video.
            segments: A segments JSON (from ``sltk segment``) or a list of
                ``{"start_frame", "end_frame"}`` dicts, frames inclusive.
            k: Glosses per segment.
            stride: Frames between windows.
            pooling: How a segment's window scores combine: ``max``, ``mean`` or
                ``softmax_weighted``.

        Returns:
            A SpottingResult; ``save_eaf`` writes it for ELAN.
        """
        segment_list = (
            segments_for_video(segments, video_path)
            if isinstance(segments, (str, Path))
            else segments
        )
        segments = [
            {"segment_id": i, "original_video_id": Path(video_path).stem, **seg}
            for i, seg in enumerate(segment_list)
        ]
        continuous = self.spotter.extract_continuous(video_path, stride=stride)
        return self.spotter.spot(
            continuous, segments, self.dictionary, top_k=k, segment_pooling=pooling
        )


def _spotter(device: str, config: dict):
    from sltk.embedding.registry import get_spotter

    return get_spotter("signmatch", device=device, **config)
