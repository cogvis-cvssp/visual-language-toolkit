"""Gloss retrieval over a dictionary of embedded pose clips (torch-free).

The library layer behind ``vlt retrieve``; also meant for other callers (a web
API, pipeline blocks) so none re-implements it:

* :func:`find_pose_files`, :func:`pose_stem`, :func:`load_gloss_csv` -- turn paths
  into dictionary entries (a stem, e.g. ``HOUSE-12``, and a gloss, ``HOUSE``);
* :func:`embed_pose_files` -- embed pose H5 files (each read once), skipping bad ones;
* :func:`build_dictionary` -- an :class:`~vlt.embedding.similarity.EmbeddingStore`
  of the dictionary, reusing embeddings from a previous store while they are still
  valid (same file, same weights);
* :func:`entries_for_file` -- the entries embedded from a given file;
* :func:`rank_glosses` -- the top-k *glosses* for a query vector, scoring each
  gloss by its best-matching clip;
* :class:`SignRetriever` -- the above behind one object: a dictionary plus an
  embedder, queried with ``lookup`` (one clip) or ``gloss_segments`` (the
  segments of a continuous video, e.g. from ``vlt segment``).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from vlt.embedding.signseek.preprocessing import CONF_THRESHOLD, has_enough_body_points
from vlt.embedding.similarity import EmbeddingStore

if TYPE_CHECKING:  # pragma: no cover - typing only
    from vlt.embedding.signseek.h5_loader import PoseClips
    from vlt.segmentation.segments_json import VideoSegments

logger = logging.getLogger(__name__)

DICTIONARY_DATASET = "dictionary"
#: :func:`embed_pose_files` logs its progress (INFO) about every this many files.
PROGRESS_EVERY = 512
_SUFFIX = "_rtmpose"  # `vlt extract rtmpose` writes <video stem>_rtmpose.h5


def pose_stem(path: str | Path) -> str:
    """Dictionary key of a pose file: its name without ``.h5`` and without the
    ``_rtmpose`` suffix that ``vlt extract rtmpose`` appends
    (``HOUSE-12_rtmpose.h5`` -> ``HOUSE-12``)."""
    stem = Path(path).name
    if stem.lower().endswith(".h5"):
        stem = stem[:-3]
    return stem[: -len(_SUFFIX)] if stem.endswith(_SUFFIX) else stem


def find_pose_files(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files and directories (searched recursively for ``*.h5``) into a
    sorted, de-duplicated list of files.

    Raises:
        FileNotFoundError: If a path does not exist.
        ValueError: If a directory holds no ``.h5`` files.
    """
    found: dict[Path, None] = {}
    for p in map(Path, paths):
        if p.is_dir():
            files = sorted(p.rglob("*.h5"))
            if not files:
                raise ValueError(f"No .h5 files found under {p}")
            found.update(dict.fromkeys(files))
        elif p.is_file():
            found[p] = None
        else:
            raise FileNotFoundError(f"Not found: {p}")
    return list(found)


def load_gloss_csv(path: str | Path) -> dict[str, str]:
    """Read a ``stem,gloss`` CSV (header required) into ``{stem: gloss}``."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"stem", "gloss"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: gloss CSV needs 'stem' and 'gloss' columns")
        return {pose_stem(row["stem"].strip()): row["gloss"].strip() for row in reader}


def gloss_of(stem: str, gloss_map: dict[str, str] | None = None) -> str:
    """Gloss of a dictionary entry: from ``gloss_map``, else from the stem.

    Two naming conventions are understood, tried in this order:

    1. VLT's numeric id suffix, ``-<digits>`` at the end (``HOUSE-12`` -> ``HOUSE``,
       ``THANK_YOU-12`` -> ``THANK_YOU``), as :func:`~vlt.embedding.pipeline.parse_gloss_name`;
    2. SignSeek's numbered further entries, ``_<digits>`` at the end (``LOOK_2`` ->
       ``LOOK``, ``COVID-19_2`` -> ``COVID-19``; multi-word glosses use ``-``).

    Anything else is its own gloss. A gloss that itself ends in ``-<digits>`` (``COVID-19``)
    is read as gloss ``COVID`` with id 19 under rule 1: label such entries with a
    ``stem,gloss`` CSV (``gloss_map``), or give them a ``_<n>`` suffix.
    """
    if gloss_map and stem in gloss_map:
        return gloss_map[stem]
    from vlt.embedding.spotting_core import parse_gloss_name

    gloss = parse_gloss_name(stem)
    if gloss != stem:
        return gloss
    m = re.match(r"^(.+)_\d+$", stem)
    return m.group(1) if m else stem


@dataclass
class EmbeddedFiles:
    """Result of :func:`embed_pose_files`."""

    vectors: dict[Path, np.ndarray] = field(default_factory=dict)
    skipped: dict[Path, str] = field(default_factory=dict)  # path -> reason
    #: files extracted with a ``kpt_thr`` above SignSeek's 0.3 (joints between were lost)
    high_kpt_thr: list[Path] = field(default_factory=list)


def embed_pose_files(
    files: Sequence[Path],
    embedder: Any,
    *,
    person: int | None = None,
    batch_size: int = 1,
    chunk: int = 64,
) -> EmbeddedFiles:
    """Embed whole pose H5 files, reading each file once.

    A file that cannot be read or embedded is skipped (and reported in
    ``skipped``), not fatal. Files are processed ``chunk`` at a time to bound
    memory; ``embedder.embed_batch`` only batches clips of equal length.

    Args:
        files: Pose H5 files.
        embedder: A pose embedder (``embed_batch``), e.g. ``get_embedder("signseek")``.
        person: Person slot to embed (default: each file's most-present slot).
        batch_size: Forward-pass size passed to ``embed_batch``.
        chunk: Files held in memory at once.
    """
    from vlt.embedding.signseek.h5_loader import PoseClips

    out = EmbeddedFiles()
    logged = 0
    for lo in range(0, len(files), chunk):
        paths, clips = [], []
        for path in files[lo : lo + chunk]:
            try:
                poses = PoseClips(path)
                clips.append(poses.clip(person=person))
            except (ValueError, OSError, KeyError) as err:
                out.skipped[path] = str(err)
                continue
            paths.append(path)
            if poses.kpt_thr is not None and poses.kpt_thr > CONF_THRESHOLD:
                out.high_kpt_thr.append(path)
        if clips:
            vectors = embedder.embed_batch(clips, batch_size=batch_size)
            out.vectors.update(zip(paths, vectors))
        done = min(lo + chunk, len(files))
        if done - logged >= PROGRESS_EVERY or done == len(files):
            logger.info(
                "SignSeek: embedded %d/%d pose files (%d skipped)",
                done - len(out.skipped),
                len(files),
                len(out.skipped),
            )
            logged = done
    return out


@dataclass
class DictionaryReport:
    """What :func:`build_dictionary` did."""

    embedded: int = 0
    reused: int = 0
    skipped: dict[Path, str] = field(default_factory=dict)
    high_kpt_thr: list[Path] = field(default_factory=list)
    missing_gloss: int = 0  # entries labelled from the file name, not the CSV


def _signature(embedder: Any) -> dict[str, Any]:
    """What an embedding depends on besides the file: weights, frame cap and dtype."""
    cfg = getattr(embedder, "config", None)
    return {
        "weights_sha256": getattr(embedder, "weights_sha256", ""),
        "max_frames": getattr(cfg, "max_frames", None),
        "dtype": getattr(cfg, "dtype", None),
    }


def build_dictionary(
    files: Sequence[Path],
    embedder: Any,
    *,
    gloss_map: dict[str, str] | None = None,
    store_path: str | Path | None = None,
    batch_size: int = 1,
) -> tuple[EmbeddingStore, DictionaryReport]:
    """Embed a dictionary of pose files into an :class:`EmbeddingStore`.

    Entries are keyed by :func:`pose_stem`. With ``store_path``, embeddings saved
    by an earlier run are reused when the file (path, size, mtime) and the weights
    (``weights_sha256``, the hash of ``model.safetensors``), frame cap and dtype are
    unchanged, and everything else is re-embedded; the store is then rewritten to hold exactly the current ``files`` (nothing is
    duplicated, nothing stale is kept).

    Raises:
        ValueError: If two files share a stem, or no file could be embedded.
    """
    by_stem: dict[str, Path] = {}
    for f in files:
        stem = pose_stem(f)
        if stem in by_stem:
            raise ValueError(
                f"Dictionary files {by_stem[stem]} and {f} share the stem {stem!r}; "
                "entries are keyed by stem, so rename one"
            )
        by_stem[stem] = f

    sig = _signature(embedder)
    old = EmbeddingStore(store_path) if store_path and Path(store_path).exists() else None
    store = EmbeddingStore()
    report = DictionaryReport()

    def add(stem: str, path: Path, vec: np.ndarray, stat: os.stat_result) -> None:
        gloss = gloss_of(stem, gloss_map)
        if not (gloss_map and stem in gloss_map):
            report.missing_gloss += 1
        store.add(
            stem,
            vec,
            dataset=DICTIONARY_DATASET,
            gloss=gloss,
            video_path=str(path.resolve()),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            **sig,
        )

    todo: list[Path] = []
    for stem, path in by_stem.items():
        stat = path.stat()
        hit = old.get(stem) if old is not None else None
        if hit is not None:
            vec, meta = hit
            if (
                meta.get("size") == stat.st_size
                and meta.get("mtime_ns") == stat.st_mtime_ns
                and meta.get("video_path") == str(path.resolve())
                and all(meta.get(k) == v for k, v in sig.items())
            ):
                add(stem, path, vec, stat)
                report.reused += 1
                continue
        todo.append(path)

    logger.info(
        "SignSeek dictionary: %d pose files, %d reused from the store, %d to embed",
        len(by_stem),
        report.reused,
        len(todo),
    )
    result = embed_pose_files(todo, embedder, batch_size=batch_size)
    for path, vec in result.vectors.items():
        add(pose_stem(path), path, vec, path.stat())
    report.embedded = len(result.vectors)
    report.skipped = result.skipped
    report.high_kpt_thr = result.high_kpt_thr

    if len(store) == 0:
        raise ValueError("No dictionary clip could be embedded" + _why(result.skipped))
    if store_path:
        target = Path(store_path)
        tmp = target.with_name(target.name + ".tmp")
        store.save(tmp)
        os.replace(tmp, target)
    return store, report


def _why(skipped: dict[Path, str]) -> str:
    if not skipped:
        return ""
    path, reason = next(iter(skipped.items()))
    return f" ({len(skipped)} skipped; first: {path}: {reason})"


def load_dictionary_store(path: str | Path, embedder: Any | None = None) -> EmbeddingStore:
    """Open a saved dictionary store, checking it fits ``embedder``.

    Raises:
        ValueError: If the store is empty, its embedding size differs from the
            embedder's, or it was built with different weights (re-embed from the
            pose files instead).
    """
    store = EmbeddingStore(path)
    if len(store) == 0:
        raise ValueError(f"{path}: not a dictionary store, or it is empty")
    if embedder is not None:
        dim = store.get_statistics()["embedding_dim"]
        if dim != embedder.embedding_dim:
            raise ValueError(
                f"{path}: embeddings have {dim} dimensions, the embedder produces "
                f"{embedder.embedding_dim}"
            )
        # the same check build_dictionary makes before reusing an entry: weights and frame cap
        sig = _signature(embedder)
        have = {
            tuple(entry[1].get(key) for key in sig)
            for entry in map(store.get, store.ids())
            if entry is not None
        }
        if have and have != {tuple(sig.values())}:
            known = sorted({str(sha)[:12] if sha else "unrecorded" for sha, *_ in have})
            raise ValueError(
                f"{path} was not built with these weights and settings (store: {', '.join(known)}; "
                f"loaded: {str(sig['weights_sha256'])[:12] or 'unrecorded'}, "
                f"max_frames={sig['max_frames']}, dtype={sig['dtype']}). Rebuild it from the pose files."
            )
    return store


def entries_for_file(store: EmbeddingStore, path: str | Path) -> list[str]:
    """Ids of the ``store`` entries embedded from the file ``path`` (compared as
    resolved paths), e.g. to leave a query's own clip out of :func:`rank_glosses`.
    A different file with the same stem is not matched."""
    target = Path(path).resolve()
    ids = []
    for entry_id in store.ids():
        entry = store.get(entry_id)
        video_path = entry[1].get("video_path") if entry is not None else None
        if video_path and Path(video_path).resolve() == target:
            ids.append(entry_id)
    return ids


def rank_glosses(
    query: np.ndarray,
    store: EmbeddingStore,
    k: int = 5,
    exclude: Iterable[str] | None = None,
) -> list[tuple[str, float, str]]:
    """Top-``k`` glosses for ``query``, by cosine similarity.

    Each gloss scores the **maximum** similarity over its clips in ``store`` (so a
    gloss with many exemplars is not favoured), and ``stem`` is the clip that
    achieved it. Entries without a gloss are ignored.

    Args:
        query: Query embedding ``(D,)``.
        store: Dictionary store (entries need a ``gloss``).
        k: Number of glosses to return.
        exclude: Entry ids (stems) to leave out, e.g. the query's own clip
            (:func:`entries_for_file`).

    Returns:
        ``[(gloss, score, stem), ...]``, best first; fewer than ``k`` when the
        dictionary has fewer glosses.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    # Matches come best-first, so a gloss's first match is its best clip.
    best: dict[str, tuple[float, str]] = {}
    for m in store.search(query, top_k=len(store), exclude_ids=list(exclude or [])):
        if m.gloss is not None and m.gloss not in best:
            best[m.gloss] = (m.similarity, m.video_id)
            if len(best) == k:
                break
    return [(gloss, score, stem) for gloss, (score, stem) in best.items()]


class GlossMatch(NamedTuple):
    """One ranked gloss: unpacks as ``(gloss, score, stem)`` like :func:`rank_glosses`."""

    gloss: str
    score: float
    stem: str  # the dictionary clip that achieved the score


@dataclass
class RetrievalResults:
    """Result of :meth:`SignRetriever.lookup_many`."""

    matches: dict[Path, list[GlossMatch]] = field(default_factory=dict)
    skipped: dict[Path, str] = field(default_factory=dict)  # path -> reason
    high_kpt_thr: list[Path] = field(default_factory=list)


class SegmentGlosses(NamedTuple):
    """One segment of a continuous video and its glosses, best first."""

    start_frame: int  # inclusive, in the segments' own frame numbering
    end_frame: int  # inclusive
    matches: list[GlossMatch]


@dataclass
class VideoGlosses:
    """Result of :meth:`SignRetriever.gloss_segments`: the glosses of each segment
    of one continuous video.

    Segment frames are as given (e.g. those of a ``vlt segment`` file); add
    ``frame_offset`` to get frames of the pose file.

    Attributes:
        path: The pose file.
        person: Person slot that was embedded.
        fps: Frame rate (of the segments, else of the pose file), or ``None``.
        frame_offset: Pose-file frame of the segments' frame 0.
        segments: Glossed segments, in input order.
        skipped: ``(start_frame, end_frame, reason)`` of segments that could not
            be glossed.
    """

    path: Path
    person: int
    fps: float | None = None
    frame_offset: int = 0
    segments: list[SegmentGlosses] = field(default_factory=list)
    skipped: list[tuple[int, int, str]] = field(default_factory=list)

    def _times(self, start: int, end: int) -> dict[str, float]:
        """``start_sec`` / ``end_sec`` (end exclusive), as ``vlt segment`` writes them."""
        if not self.fps:
            return {}
        return {
            "start_sec": round((start + self.frame_offset) / self.fps, 4),
            "end_sec": round((end + 1 + self.frame_offset) / self.fps, 4),
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready ``{query, person, fps, frame_offset, segments, skipped}``; each
        segment lists ``results`` as ``vlt retrieve`` does for a clip."""
        return {
            "query": str(self.path),
            "person": self.person,
            "fps": self.fps,
            "frame_offset": self.frame_offset,
            "segments": [
                {
                    "start_frame": seg.start_frame,
                    "end_frame": seg.end_frame,
                    **self._times(seg.start_frame, seg.end_frame),
                    "results": [
                        {"gloss": m.gloss, "score": float(m.score), "stem": m.stem}
                        for m in seg.matches
                    ],
                }
                for seg in self.segments
            ],
            "skipped": [
                {"start_frame": s, "end_frame": e, "reason": reason}
                for s, e, reason in self.skipped
            ],
        }

    def save_json(self, path: str | Path) -> Path:
        """Write :meth:`to_dict` to ``path``."""
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path

    def save_eaf(
        self,
        path: str | Path,
        *,
        media_path: str | Path | None = None,
        tier: str = "Gloss",
        candidates_tier: str | None = "Gloss candidates",
    ) -> Path:
        """Write the glosses to ELAN tiers.

        ``tier`` holds each segment's best gloss; ``candidates_tier`` (unless
        ``None``) all its glosses with scores (``HOUSE 0.83 | HOME 0.80``). An
        existing file is updated in place (e.g. the ``.eaf`` from ``vlt segment``),
        replacing these tiers if an earlier run wrote them.

        Args:
            path: The ``.eaf`` file.
            media_path: Video to link when a new file is created.

        Raises:
            ValueError: If the frame rate is unknown (``fps`` is ``None``).
        """
        if not self.fps:
            raise ValueError(
                "The frame rate is unknown (neither the segments nor the pose file record "
                "one), so ELAN times cannot be computed; pass fps= to gloss_segments"
            )
        from vlt.io.elan_roundtrip import ElanDocument

        path = Path(path)
        doc = ElanDocument.open(path) if path.exists() else ElanDocument.new(media_path)
        names = [tier] + ([candidates_tier] if candidates_tier else [])
        existing = {t.name for t in doc.get_tiers()}
        for name in names:
            if name in existing:
                doc.delete_tier(name)
            doc.add_tier(name)
        for seg in self.segments:
            if not seg.matches:
                continue
            times = self._times(seg.start_frame, seg.end_frame)
            start, end = times["start_sec"], times["end_sec"]
            doc.add_segment(tier, start, end, seg.matches[0].gloss)
            if candidates_tier:
                label = " | ".join(f"{m.gloss} {m.score:.2f}" for m in seg.matches)
                doc.add_segment(candidates_tier, start, end, label)
        doc.save(path)
        return path


class SignRetriever:
    """Look isolated signs up in a dictionary of embedded pose clips.

    Holds an embedder and a dictionary :class:`EmbeddingStore`; ``lookup`` embeds a
    query clip and returns the closest glosses (each scored by its best clip).

    Example:
        retriever = SignRetriever.from_poses(["dictionary/"], store_path="dict.h5")
        retriever.lookup("query_rtmpose.h5", k=5)   # [GlossMatch(gloss, score, stem), ...]

    Attributes:
        embedder: The pose embedder (``"signseek"`` unless one was passed in).
        store: The dictionary.
        report: What building the dictionary did (:class:`DictionaryReport`), or
            ``None`` when it was loaded from a saved store.
    """

    def __init__(self, embedder: Any, store: EmbeddingStore, *, batch_size: int = 1) -> None:
        if len(store) == 0:
            raise ValueError("The dictionary store is empty")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.embedder = embedder
        self.store = store
        self.batch_size = batch_size
        self.report: DictionaryReport | None = None

    # -- construction --------------------------------------------------------
    @classmethod
    def from_poses(
        cls,
        paths: Iterable[str | Path],
        embedder: Any | None = None,
        *,
        gloss_map: dict[str, str] | str | Path | None = None,
        store_path: str | Path | None = None,
        batch_size: int = 1,
        **embedder_kwargs: Any,
    ) -> SignRetriever:
        """Embed a dictionary of pose H5 files (see :func:`build_dictionary`).

        Args:
            paths: Pose files and/or directories of them (searched recursively).
            embedder: A pose embedder. Default: ``get_embedder("signseek")``
                configured with ``embedder_kwargs`` (``device``, ``weights_dir``, ...).
            gloss_map: ``{stem: gloss}``, or the path of a ``stem,gloss`` CSV.
            store_path: Save the embeddings here and reuse them while a clip's
                file and the weights are unchanged.
            batch_size: Clips per forward pass (only equal-length clips are batched).

        Raises:
            FileNotFoundError, ValueError: As :func:`find_pose_files` and
                :func:`build_dictionary`.
        """
        files = find_pose_files(paths)
        if gloss_map is not None and not isinstance(gloss_map, dict):
            gloss_map = load_gloss_csv(gloss_map)
        embedder = _resolve_embedder(embedder, batch_size, embedder_kwargs)
        store, report = build_dictionary(
            files, embedder, gloss_map=gloss_map, store_path=store_path, batch_size=batch_size
        )
        self = cls(embedder, store, batch_size=batch_size)
        self.report = report
        return self

    @classmethod
    def from_store(
        cls,
        path: str | Path,
        embedder: Any | None = None,
        *,
        batch_size: int = 1,
        **embedder_kwargs: Any,
    ) -> SignRetriever:
        """Open a dictionary saved with ``store_path`` (see :func:`load_dictionary_store`).

        Raises:
            ValueError: If the store is empty or was built with other weights.
        """
        embedder = _resolve_embedder(embedder, batch_size, embedder_kwargs)
        store = load_dictionary_store(path, embedder)
        return cls(embedder, store, batch_size=batch_size)

    # -- queries -------------------------------------------------------------
    def lookup(
        self,
        query: str | Path | np.ndarray | tuple[np.ndarray, np.ndarray],
        k: int = 5,
        *,
        start: int | None = None,
        end: int | None = None,
        person: int | None = None,
        exclude_self: bool = True,
    ) -> list[GlossMatch]:
        """Top-``k`` glosses for one sign clip, best first.

        Args:
            query: A pose H5 file, or a clip as ``(T, 133, 3)`` (x, y, confidence)
                or ``(keypoints (T, 133, 2), scores (T, 133))``.
            k: Number of glosses.
            start, end: Inclusive frame range of an H5 query (default: the file).
            person: Person slot of an H5 query (default: the one with the most
                valid frames).
            exclude_self: For a whole-file H5 query, leave out the dictionary clip
                embedded from that same file.

        Raises:
            ValueError: If ``start``, ``end`` or ``person`` is given for a clip array.
        """
        exclude: list[str] = []
        clip: Any
        if isinstance(query, (str, Path)):
            from vlt.embedding.signseek.h5_loader import PoseClips

            path = Path(query)
            poses = PoseClips(path)
            _warn_if_high_kpt_thr(path, poses)
            clip = poses.clip(start, end, person)
            if exclude_self and start is None and end is None:
                exclude = entries_for_file(self.store, path)
        else:
            if (start, end, person) != (None, None, None):
                raise ValueError("start, end and person only apply to a pose H5 file query")
            clip = query
        vec = self.embedder.embed_batch([clip], batch_size=1)[0]
        return self.lookup_embedding(vec, k, exclude=exclude)

    def lookup_embedding(
        self, vec: np.ndarray, k: int = 5, *, exclude: Iterable[str] | None = None
    ) -> list[GlossMatch]:
        """Top-``k`` glosses for an already embedded query (see :func:`rank_glosses`)."""
        return [GlossMatch(*m) for m in rank_glosses(vec, self.store, k=k, exclude=exclude)]

    def lookup_many(
        self,
        paths: Iterable[str | Path],
        k: int = 5,
        *,
        person: int | None = None,
        exclude_self: bool = True,
    ) -> RetrievalResults:
        """Top-``k`` glosses for many pose H5 files (or directories of them).

        A file that cannot be read or embedded is listed in ``skipped``, not fatal.
        """
        files = find_pose_files(paths)
        embedded = embed_pose_files(files, self.embedder, person=person, batch_size=self.batch_size)
        out = RetrievalResults(skipped=embedded.skipped, high_kpt_thr=embedded.high_kpt_thr)
        for path in files:
            if path in embedded.vectors:
                exclude = entries_for_file(self.store, path) if exclude_self else None
                out.matches[path] = self.lookup_embedding(
                    embedded.vectors[path], k, exclude=exclude
                )
        return out

    def gloss_segments(
        self,
        poses: str | Path | PoseClips,
        segments: Iterable[tuple[int, int]] | VideoSegments,
        k: int = 5,
        *,
        person: int | None = None,
        fps: float | None = None,
        frame_offset: int | None = None,
        min_frames: int = 1,
    ) -> VideoGlosses:
        """Top-``k`` glosses for each segment of a continuous video.

        Each segment is cut from the video's pose file and looked up like an
        isolated clip, so it should hold one sign (as ``vlt segment`` produces).
        Segments that cannot be glossed (empty, too short, outside the pose file,
        or with too few body keypoints) are listed in ``skipped``, not fatal.

        Example:
            from vlt.segmentation import read_segments_json

            segments = read_segments_json("video_segments.json")
            glosses = retriever.gloss_segments("video_rtmpose.h5", segments)
            glosses.save_eaf("video.eaf")

        Args:
            poses: The video's pose H5 file, or a :class:`PoseClips` already read.
            segments: Inclusive ``(start_frame, end_frame)`` pairs, or a
                :class:`~vlt.segmentation.segments_json.VideoSegments`, whose
                ``fps`` and ``frame_offset`` are then the defaults.
            k: Glosses per segment.
            person: Person slot of the pose file (default: the one with the most
                valid frames). The pose file numbers its people with its own
                tracker, so this is not the person id of a multi-person
                ``vlt segment`` file.
            fps: Frame rate of the segments; it must match the pose file's when
                both are known.
            frame_offset: Pose-file frame of the segments' frame 0 (default 0), for
                segments of part of the video (``vlt segment --start``).
            min_frames: Skip segments shorter than this.

        Raises:
            ValueError: If ``k`` or ``min_frames`` is below 1, ``person`` is out of
                range, or ``fps`` differs from the pose file's.
        """
        from vlt.embedding.signseek.h5_loader import PoseClips
        from vlt.segmentation.segments_json import VideoSegments

        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if min_frames < 1:
            raise ValueError(f"min_frames must be >= 1, got {min_frames}")
        if isinstance(segments, VideoSegments):
            spans = list(segments.spans)
            fps = segments.fps if fps is None else fps
            frame_offset = segments.frame_offset if frame_offset is None else frame_offset
        else:
            spans = [(int(s), int(e)) for s, e in segments]
        offset = frame_offset or 0

        clips_from = poses if isinstance(poses, PoseClips) else PoseClips(poses)
        _warn_if_high_kpt_thr(clips_from.path, clips_from)
        if fps and clips_from.fps and abs(fps - clips_from.fps) > 1e-3:
            raise ValueError(
                f"The segments are at {fps:g} fps but {clips_from.path} is at "
                f"{clips_from.fps:g} fps, so their frames do not line up"
            )
        who = clips_from.default_person() if person is None else int(person)
        if not 0 <= who < clips_from.num_persons:
            raise ValueError(
                f"{clips_from.path}: person {who} out of range "
                f"(file has {clips_from.num_persons} slot(s))"
            )

        out = VideoGlosses(
            path=clips_from.path, person=who, fps=fps or clips_from.fps, frame_offset=offset
        )
        kept: list[tuple[int, int]] = []
        clips = []
        last = clips_from.num_frames - 1
        for s, e in spans:
            if e < s:
                reason = "ends before it starts"
            elif e - s + 1 < min_frames:
                reason = f"shorter than {min_frames} frames"
            elif s + offset > last or e + offset < 0:
                reason = f"outside the pose file ({clips_from.num_frames} frames)"
            else:
                if e + offset > last:
                    logger.warning(
                        "%s: segment %d-%d ends past the pose file's last frame (%d); "
                        "cut at the end of the file",
                        clips_from.path,
                        s,
                        e,
                        last - offset,
                    )
                clip = clips_from.clip(s + offset, e + offset, who, warn=False)
                if has_enough_body_points(clip[1]):
                    kept.append((s, e))
                    clips.append(clip)
                    continue
                reason = "fewer than 4 confident body keypoints"
            out.skipped.append((s, e, reason))

        if clips:
            vectors = self.embedder.embed_batch(clips, batch_size=self.batch_size)
            for (s, e), vec in zip(kept, vectors):
                out.segments.append(SegmentGlosses(s, e, self.lookup_embedding(vec, k)))
        logger.info(
            "SignSeek: glossed %d of %d segments of %s",
            len(out.segments),
            len(spans),
            clips_from.path,
        )
        return out

    def __len__(self) -> int:
        return len(self.store)


def _resolve_embedder(embedder: Any | None, batch_size: int, kwargs: dict[str, Any]) -> Any:
    if embedder is not None:
        if kwargs:
            raise TypeError(
                f"{sorted(kwargs)} configure the embedder created here; "
                "they cannot be combined with an embedder that is passed in"
            )
        return embedder
    from vlt.embedding import get_embedder

    return get_embedder("signseek", batch_size=batch_size, **kwargs)


def _warn_if_high_kpt_thr(path: Path, poses: Any) -> None:
    if poses.kpt_thr is not None and poses.kpt_thr > CONF_THRESHOLD:
        logger.warning(
            "%s was extracted with kpt_thr %.2f > %.2f: joints in between are already lost; "
            "extract with `vlt extract rtmpose --kpt-thr 0.3` or lower",
            path,
            poses.kpt_thr,
            CONF_THRESHOLD,
        )
