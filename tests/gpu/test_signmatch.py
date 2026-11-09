"""Tests for the SignMatch backend (sltk.embedding.signmatch).

Covers:
- Windowing: dictionary frame sampling, edge padding, continuous streaming
- Trimming: SignMatch's kept-span rule
- locate_entries: the greedy search behind SignMatcher.find
- Model: strict loading of a weights file, both dictionary heads, output shapes
- SignMatcher end to end on synthetic videos with random weights
- Generic spotter fixes: embedder-matched get_spotter, model-tagged dictionaries

Parity with the SignMatch repository itself (bit-exact for both branches and
the windowing) was checked against its code; it is not a dependency here.

Run with:
    pytest tests/gpu/test_signmatch.py -m gpu -v
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

DEVICE = "cuda"


def _write_video(path, num_frames, seed, size=64, fps=25):
    rng = np.random.default_rng(seed)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for _ in range(num_frames):
        writer.write(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))
    writer.release()
    return path


# ---------------------------------------------------------------------------
# Windowing
# ---------------------------------------------------------------------------


class TestWindowing:
    def test_dictionary_frames_every_second_inclusive(self):
        from sltk.embedding.signmatch.video import dictionary_frame_indices

        assert dictionary_frame_indices(3, 11).tolist() == [3, 5, 7, 9, 11]

    def test_dictionary_frames_capped_at_80(self):
        from sltk.embedding.signmatch.video import dictionary_frame_indices

        indices = dictionary_frame_indices(0, 999)
        assert len(indices) == 80
        assert indices[0] == 0 and indices[-1] == 998

    @pytest.mark.parametrize(
        "num_frames, windows, left_pad", [(10, 1, 11), (32, 1, 0), (33, 2, 7), (48, 2, 0)]
    )
    def test_to_windows_pads_to_the_grid(self, num_frames, windows, left_pad):
        from sltk.embedding.signmatch.video import to_windows

        frames = torch.arange(num_frames, dtype=torch.float32)[:, None, None, None]
        frames = frames.expand(num_frames, 3, 2, 2)
        out = to_windows(frames)
        assert out.shape == (windows, 3, 32, 2, 2)
        # Edge padding: the first `left_pad` frames repeat frame 0.
        assert out[0, 0, : left_pad + 1, 0, 0].eq(0).all()

    def test_continuous_spans_cover_the_video(self, tmp_path):
        from sltk.embedding.signmatch.video import iter_continuous_windows

        path = _write_video(tmp_path / "v.mp4", 100, 0)
        blocks = list(iter_continuous_windows(path, block_frames=40))
        spans = [span for _, block_spans in blocks for span in block_spans]
        assert spans == [(0, 32), (16, 48), (32, 64), (48, 80), (64, 96)]
        assert sum(len(w) for w, _ in blocks) == len(spans)
        assert blocks[0][0].shape[1:] == (3, 32, 224, 224)

    def test_continuous_frame_stride(self, tmp_path):
        from sltk.embedding.signmatch.video import iter_continuous_windows

        path = _write_video(tmp_path / "v.mp4", 100, 0)
        spans = [s for _, block in iter_continuous_windows(path, frame_stride=2) for s in block]
        assert spans == [(0, 63), (32, 95)]  # 50 kept frames, windows in source frames

    def test_short_continuous_video_is_padded(self, tmp_path):
        from sltk.embedding.signmatch.video import iter_continuous_windows

        path = _write_video(tmp_path / "v.mp4", 12, 0)
        (windows, spans), *rest = list(iter_continuous_windows(path))
        assert not rest
        assert windows.shape[0] == 1 and spans == [(0, 12)]


# ---------------------------------------------------------------------------
# Trimming and the find search
# ---------------------------------------------------------------------------


class TestKeptSpan:
    def test_keeps_frames_whose_mean_score_passes(self):
        from sltk.embedding.signmatch.trimming import kept_span

        # 40 frames -> 25 stride-1 windows; windows 5..14 are active.
        scores = torch.zeros(25)
        scores[5:15] = 1.0
        first, last = kept_span(scores, 40)
        assert 0 < first < last < 39

    def test_no_activity_keeps_everything(self):
        from sltk.embedding.signmatch.trimming import kept_span

        assert kept_span(torch.zeros(25), 40) == (0, 39)
        assert kept_span(torch.empty(0), 10) == (0, 9)


class TestLocateEntries:
    def test_best_first_one_per_entry(self):
        from sltk.embedding.spotting_core import locate_entries

        scores = torch.tensor([[0.9, 0.1], [0.8, 0.7], [0.2, 0.6]])
        hits = locate_entries(scores, [0, 16, 32], top_k=5)
        assert [(w, e) for w, e, _ in hits] == [(0, 0), (1, 1)]

    def test_gap_and_per_entry(self):
        from sltk.embedding.spotting_core import locate_entries

        scores = torch.tensor([[0.9], [0.85], [0.8], [0.1]])
        starts = [0, 16, 64, 96]
        hits = locate_entries(scores, starts, top_k=5, per_entry=3, gap=32)
        assert [w for w, _, _ in hits] == [0, 2, 3]  # window 1 is too close to 0

    def test_zero_gap_keeps_neighbouring_windows(self):
        from sltk.embedding.spotting_core import locate_entries

        scores = torch.tensor([[0.9], [0.85]])
        hits = locate_entries(scores, [0, 16], top_k=5, per_entry=2, gap=0)
        assert [w for w, _, _ in hits] == [0, 1]

    def test_widens_the_search_when_a_few_entries_dominate(self):
        from sltk.embedding.spotting_core import locate_entries

        # Entry 0 outscores the rest in every one of 12,000 windows, filling the
        # initial 10,000-score slice; per_entry keeps one of those hits only.
        windows = 12_000
        scores = torch.stack(
            [torch.full((windows,), 0.9), torch.full((windows,), 0.5), torch.full((windows,), 0.4)],
            dim=1,
        )
        hits = locate_entries(scores, list(range(windows)), top_k=3)
        assert sorted(e for _, e, _ in hits) == [0, 1, 2]

    def test_no_hits_requested(self):
        from sltk.embedding.spotting_core import locate_entries

        assert locate_entries(torch.tensor([[0.9]]), [0], top_k=0) == []

    def test_floor(self):
        from sltk.embedding.spotting_core import locate_entries

        scores = torch.tensor([[0.9], [0.3]])
        hits = locate_entries(scores, [0, 100], top_k=5, per_entry=2, floor=0.5)
        assert [w for w, _, _ in hits] == [0]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A random-weights SignMatch weights file (BiLSTM head)."""
    from sltk.embedding.signmatch.model import SignMatchModel

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("signmatch") / "weights.pt"
    torch.save(SignMatchModel().state_dict(), path)
    return path


class TestModel:
    def test_patch_embedding_reads_32_frames(self):
        from sltk.embedding.signmatch.model import SignMatchModel

        proj = SignMatchModel().backbone.backbone.backbone.patch_embed.proj
        assert proj.kernel_size == (5, 7, 7) and proj.stride == (4, 4, 4)

    @pytest.mark.parametrize("head", ["bilstm", "lstm"])
    def test_load_detects_the_dictionary_head(self, tmp_path, head):
        from sltk.embedding.signmatch.model import SignMatchModel, load_signmatch

        path = tmp_path / "w.pt"
        torch.save({"model": SignMatchModel(dictionary_head=head).state_dict()}, path)
        model = load_signmatch(path, DEVICE)
        windows = torch.randn(3, 3, 32, 224, 224, device=DEVICE)
        features = model.encode(windows)
        assert features.shape == (3, 768)
        clips = model.embed_clips(features)
        dictionary = model.embed_dictionary(features, torch.tensor([2, 1]))
        assert clips.shape == (3, 512) and dictionary.shape == (2, 512)
        assert torch.allclose(dictionary.norm(dim=1), torch.ones(2, device=DEVICE))

    def test_rejects_an_incomplete_weights_file(self, tmp_path):
        from sltk.embedding.signmatch.model import SignMatchModel, load_signmatch

        state = SignMatchModel().state_dict()
        state.pop("backbone.fc.1.weight")
        torch.save(state, tmp_path / "w.pt")
        with pytest.raises(RuntimeError, match="Missing key"):
            load_signmatch(tmp_path / "w.pt", "cpu")

    def test_spotter_rejects_another_embedder(self):
        from sltk.embedding.signmatch import SignMatchSpotter
        from sltk.exceptions import ValidationError

        class Other:
            name = "signrep"

        with pytest.raises(ValidationError, match="signmatch embedder"):
            SignMatchSpotter(embedder=Other())

    def test_aggregation_other_than_default_raises(self, checkpoint, tmp_path):
        from sltk.embedding.signmatch import SignMatchConfig, SignMatchVideoEmbedder
        from sltk.exceptions import ValidationError

        embedder = SignMatchVideoEmbedder(SignMatchConfig(checkpoint_path=checkpoint))
        with pytest.raises(ValidationError, match="dictionary head"):
            embedder.embed_frames(np.zeros((10, 64, 64, 3), np.uint8), aggregation="max")


# ---------------------------------------------------------------------------
# SignMatcher end to end
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    root = tmp_path_factory.mktemp("videos")
    dictionary = root / "dictionary"
    dictionary.mkdir()
    for i, name in enumerate(["HOUSE", "CAT-12", "DOG"]):
        _write_video(dictionary / f"{name}.mp4", 30 + 10 * i, i)
    continuous = _write_video(root / "signing.mp4", 120, 9)
    segments = root / "segments.json"
    segments.write_text(
        json.dumps(
            {"signing": [{"start_frame": 5, "end_frame": 40}, {"start_frame": 70, "end_frame": 80}]}
        )
    )
    return dictionary, continuous, segments


@pytest.fixture(scope="module")
def matcher(checkpoint, videos, tmp_path_factory):
    from sltk.embedding import reset_embedders, reset_spotters
    from sltk.embedding.signmatch import SignMatcher

    reset_embedders()
    reset_spotters()
    cache = tmp_path_factory.mktemp("cache")
    yield SignMatcher.from_videos([videos[0]], cache_dir=cache, checkpoint_path=checkpoint)
    reset_embedders()
    reset_spotters()


class TestSignMatcher:
    def test_dictionary_glosses(self, matcher):
        assert sorted(matcher.glosses) == ["CAT", "DOG", "HOUSE"]
        assert matcher.dictionary.features.shape == (3, 512)

    def test_lookup_finds_the_clip_itself(self, matcher, videos):
        matches = matcher.lookup(videos[0] / "CAT-12.mp4", k=2)
        assert matches[0].gloss == "CAT" and matches[0].entry == "CAT-12"
        assert matches[0].score == pytest.approx(1.0, abs=1e-3)
        assert len(matches) == 2

    def test_find(self, matcher, videos):
        hits = matcher.find(videos[1], glosses=["HOUSE"], top_k=3, per_gloss=3)
        assert hits and all(h.gloss == "HOUSE" for h in hits)
        for hit in hits:
            assert 0 <= hit.start_frame <= hit.end_frame <= 119
            assert hit.end_frame - hit.start_frame + 1 == 32
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_find_unknown_gloss(self, matcher, videos):
        from sltk.exceptions import ValidationError

        with pytest.raises(ValidationError, match="ZEBRA"):
            matcher.find(videos[1], glosses=["ZEBRA"])

    def test_gloss_segments(self, matcher, videos, tmp_path):
        result = matcher.gloss_segments(videos[1], videos[2], k=2)
        assert [(s.start_frame, s.end_frame) for s in result.segments] == [(5, 40), (70, 80)]
        assert all(len(s.top_glosses) == 2 and s.num_windows > 0 for s in result.segments)
        assert result.metadata["feature_dim"] == 512
        result.save_eaf(tmp_path / "out.eaf", media_path=str(videos[1]))
        assert (tmp_path / "out.eaf").exists()

    def test_cached_dictionary_reloads(self, matcher, checkpoint):
        from sltk.embedding.signmatch import SignMatcher

        source = Path(matcher.dictionary.file_paths[0]).parent
        assert source.name == "dictionary"  # <cache_dir>/<folder name>/
        reloaded = SignMatcher.from_dictionary([source], checkpoint_path=checkpoint)
        assert torch.allclose(reloaded.dictionary.features, matcher.dictionary.features)

    def test_signrep_spotter_rejects_signmatch_dictionary(self, matcher):
        from sltk.embedding.pipeline import SignRepSpotter, SignRepVideoEmbedder
        from sltk.exceptions import ValidationError

        source = Path(matcher.dictionary.file_paths[0]).parent
        spotter = SignRepSpotter(SignRepVideoEmbedder())
        with pytest.raises(ValidationError, match="embedded with 'signmatch'"):
            spotter.load_dictionary([source])

    def test_spotter_embeds_a_video_folder(self, matcher, videos):
        index = matcher.spotter.load_dictionary([videos[0]])
        assert torch.allclose(
            index.features[index.glosses.index("DOG")],
            matcher.dictionary.features[matcher.dictionary.glosses.index("DOG")],
            atol=1e-5,
        )

    def test_video_folder_is_embedded_once_per_spotter(self, matcher, videos, monkeypatch):
        spotter = matcher.spotter
        spotter._video_dictionary_cache.clear()
        calls = []
        real = spotter.extract_dictionary
        monkeypatch.setattr(
            spotter, "extract_dictionary", lambda *a, **k: calls.append(a) or real(*a, **k)
        )
        spotter.load_dictionary([videos[0]])
        assert len(calls) == 3
        spotter.load_dictionary([videos[0]])
        assert len(calls) == 3

    def test_pt_dictionary_from_another_model_is_rejected(self, matcher, tmp_path):
        from sltk.embedding.pipeline import SignRepSpotter, SignRepVideoEmbedder
        from sltk.exceptions import ValidationError

        path = tmp_path / "dictionary.pt"
        torch.save(
            {"features": torch.zeros(1, 512), "filenames": ["CAT-1"], "embedder": "signmatch"}, path
        )
        with pytest.raises(ValidationError, match="embedded with 'signmatch'"):
            SignRepSpotter(SignRepVideoEmbedder()).load_dictionary([path])
        assert len(matcher.spotter.load_dictionary([path])) == 1

    def test_spot_batch_rejects_features_of_another_dimension(self, matcher, videos, tmp_path):
        from sltk.exceptions import ValidationError

        features = tmp_path / "features"
        features.mkdir()
        np.savez(
            features / "signing.npz",
            latents=np.zeros((4, 768), dtype=np.float32),
            frame_indices=np.arange(4) * 16,
        )
        with pytest.raises(ValidationError, match="768-dim"):
            matcher.spotter.spot_batch(features, videos[2], [videos[0]], tmp_path / "out.json")

    def test_clips_of_one_gloss_are_kept_unless_deduplicated(self, matcher, tmp_path):
        from sltk.embedding.signmatch import SignMatcher

        folder = tmp_path / "variants"
        folder.mkdir()
        _write_video(folder / "CAT-1.mp4", 60, 21)
        _write_video(folder / "CAT-2.mp4", 60, 22)
        checkpoint = matcher.spotter.embedder.config.checkpoint_path

        kept = SignMatcher.from_videos([folder], checkpoint_path=checkpoint)
        assert kept.dictionary.filenames == ["CAT-1", "CAT-2"]
        deduplicated = SignMatcher.from_videos(
            [folder], deduplicate=True, checkpoint_path=checkpoint
        )
        assert deduplicated.dictionary.filenames == ["CAT-1"]
        # The spotter, which `sltk spot --spotter signmatch` uses, keeps them too.
        assert matcher.spotter.load_dictionary([folder]).filenames == ["CAT-1", "CAT-2"]

    def test_get_spotter_uses_the_matching_embedder(self, matcher):
        from sltk.embedding import get_spotter
        from sltk.embedding.signmatch import SignMatchVideoEmbedder

        assert isinstance(matcher.spotter.embedder, SignMatchVideoEmbedder)
        assert matcher.spotter.embedder.segment_length == 32
        checkpoint = matcher.spotter.embedder.config.checkpoint_path
        assert get_spotter("signmatch", checkpoint_path=checkpoint) is matcher.spotter
