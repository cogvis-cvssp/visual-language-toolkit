"""Tests for the SignSeek model and embedder (gpu tier: need torch + safetensors).

Parity with the original code needs the converted released weights: point
``VLT_SIGNSEEK_DIR`` at the folder made by ``scripts/convert_signseek_checkpoint.py``;
those tests are also marked ``integration`` and fail (naming the variable) when it is
not set. Everything else runs on a small random-initialised model written to a temp
folder. The torch-free parts are covered by ``tests/test_signseek_loader.py``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import load_file, save_file  # noqa: E402

from tests._signseek_h5 import BODY, synth_pose, write_rtmpose_h5, write_signseek_h5  # noqa: E402
from vlt.embedding.signseek import (  # noqa: E402
    SignSeekConfig,
    SignSeekEmbedder,
    SignSeekEmbedderConfig,
    SignSeekEncoder,
    preprocess_clip,
    sample_frames,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "signseek_reference.npz"


@pytest.fixture(scope="module")
def reference():
    return np.load(FIXTURE)


def _clip_names(ref):
    return sorted({k.split("/")[0] for k in ref.files if k.startswith("clip")})


@pytest.fixture(scope="module")
def random_dir(tmp_path_factory):
    """A random-initialised (seeded) model in the on-disk weights layout."""
    torch.manual_seed(0)
    model = SignSeekEncoder(SignSeekConfig(trained_on="random", source_sha256="f" * 64))
    return model.save_pretrained(tmp_path_factory.mktemp("random_signseek"))


@pytest.fixture(scope="module")
def real_dir(reference):
    folder = os.environ.get("VLT_SIGNSEEK_DIR")
    if not folder or not (Path(folder) / "model.safetensors").exists():
        pytest.fail(
            "parity needs the converted released weights: set VLT_SIGNSEEK_DIR to the folder "
            "made by scripts/convert_signseek_checkpoint.py",
            pytrace=False,
        )
    sha = json.loads((Path(folder) / "config.json").read_text()).get("source_sha256")
    assert sha == str(reference["meta_checkpoint_sha256"]), (
        f"{folder} was converted from a different checkpoint ({sha}) than the one the "
        f"fixture was generated with ({reference['meta_checkpoint_sha256']})"
    )
    return Path(folder)


def _embedder(folder, **kwargs) -> SignSeekEmbedder:
    kwargs.setdefault("device", "cpu")
    return SignSeekEmbedder(SignSeekEmbedderConfig(weights_dir=folder, **kwargs))


# ---------------------------------------------------------------------------
# Parity with the original implementation (released weights)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_embeddings_match_original_cpu_fp32(real_dir, reference):
    emb = _embedder(real_dir)
    for name in _clip_names(reference):
        kp, sc = reference[f"{name}/raw_kp"], reference[f"{name}/raw_score"]
        expected = reference[f"{name}/emb_fp32"]
        got = emb.embed_poses(kp, sc)
        assert got.shape == (128,) and got.dtype == np.float32
        np.testing.assert_allclose(got, expected, atol=1e-5, err_msg=name)
        # the RTMPose extractor's (T, 133, 3) layout gives the same vector
        raw3 = np.concatenate([kp, sc[..., None]], axis=-1)
        np.testing.assert_array_equal(emb.embed_poses(raw3), got)


@pytest.mark.integration
def test_encoder_matches_original_on_original_inputs(real_dir, reference):
    """The model alone, fed the original's preprocessed arrays."""
    model = SignSeekEncoder.from_pretrained(real_dir)
    assert not model.training
    for name in _clip_names(reference):
        inputs = {
            part: torch.from_numpy(reference[f"{name}/in_{part}"])[None]
            for part in ("body", "left", "right", "face_all")
        }
        T = inputs["body"].shape[1]
        with torch.inference_mode():
            out = torch.nn.functional.normalize(
                model(inputs, torch.ones(1, T, dtype=torch.bool)), dim=1
            )[0]
        np.testing.assert_allclose(out.numpy(), reference[f"{name}/emb_fp32"], atol=1e-5)


@pytest.mark.integration
def test_embeddings_match_original_on_gpu(real_dir, reference):
    emb = _embedder(real_dir, device="cuda:0")
    for name in _clip_names(reference):
        got = emb.embed_poses(reference[f"{name}/raw_kp"], reference[f"{name}/raw_score"])
        np.testing.assert_allclose(got, reference[f"{name}/emb_fp32"], atol=1e-4, err_msg=name)


@pytest.mark.integration
def test_padding_changes_embeddings_which_is_why_batches_are_bucketed(real_dir, reference):
    """Control for the bucketing: with the released weights, zero-padding a clip to a
    longer length (what a mixed-length batch would do) measurably changes it."""
    model = SignSeekEncoder.from_pretrained(real_dir)
    name = "clip02"  # 40 frames
    parts = preprocess_clip(reference[f"{name}/raw_kp"], reference[f"{name}/raw_score"])
    T, pad = parts["body"].shape[0], 60

    def embed(extra):
        data = {
            k: torch.from_numpy(np.concatenate([v, np.repeat(v[-1:], extra, 0)]))[None]
            for k, v in parts.items()
        }
        mask = torch.cat([torch.ones(1, T), torch.zeros(1, extra)], 1).bool()
        with torch.inference_mode():
            return torch.nn.functional.normalize(model(data, mask), dim=1)[0]

    cos = float(embed(0) @ embed(pad))
    assert cos < 0.995  # released weights: ~0.97


# ---------------------------------------------------------------------------
# Embedder behaviour (random-initialised model)
# ---------------------------------------------------------------------------


def test_embed_poses_is_unit_length_and_deterministic(random_dir):
    emb = _embedder(random_dir)
    kp, sc = synth_pose(25, seed=2)
    a, b = emb.embed_poses(kp, sc), emb.embed_poses(kp, sc)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (128,) and a.dtype == np.float32
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert emb.embedding_dim == 128 and emb.is_loaded()
    assert not emb.model.training  # eval mode: train mode changes outputs


def test_embedder_loads_lazily_and_closes(random_dir):
    emb = _embedder(random_dir)
    assert not emb.is_loaded() and emb.embedding_dim == 128
    emb.embed_poses(*synth_pose(5))
    assert emb.is_loaded()
    emb.close()
    assert not emb.is_loaded()


def test_embedder_loads_weights_from_environment(random_dir, monkeypatch):
    monkeypatch.setenv("VLT_SIGNSEEK_DIR", str(random_dir))
    emb = SignSeekEmbedder(SignSeekEmbedderConfig(device="cpu"))
    emb.load()
    import hashlib

    assert (
        emb.weights_sha256
        == hashlib.sha256((random_dir / "model.safetensors").read_bytes()).hexdigest()
    )


def test_weights_sha256_follows_the_weights_not_the_config(random_dir, tmp_path):
    """A re-saved model keeps config.source_sha256 but must not keep the store key."""
    model = SignSeekEncoder.from_pretrained(random_dir)
    with torch.no_grad():
        model.fc[2].bias.add_(0.5)
    tuned = model.save_pretrained(tmp_path / "tuned")
    assert json.loads((tuned / "config.json").read_text())["source_sha256"] == "f" * 64
    assert _embedder(tuned).weights_sha256 != _embedder(random_dir).weights_sha256


def test_embedder_without_weights_raises_a_helpful_error(tmp_path, monkeypatch):
    monkeypatch.delenv("VLT_SIGNSEEK_DIR", raising=False)
    monkeypatch.setenv("VLT_WEIGHTS_DIR", str(tmp_path / "empty"))
    monkeypatch.setenv("VLT_AUTO_DOWNLOAD", "0")
    # The resolver also looks in the default cache (~/.cache/vlt/weights), which
    # gpu tests keep (see tests/conftest.py); hide it so cached weights don't load.
    monkeypatch.setattr("vlt.weights.hub._DEFAULT_CACHE_DIR", tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="VLT_SIGNSEEK_DIR"):
        SignSeekEmbedder(SignSeekEmbedderConfig(device="cpu")).load()
    with pytest.raises(FileNotFoundError, match="missing"):
        SignSeekEmbedder(SignSeekEmbedderConfig(weights_dir=tmp_path, device="cpu")).load()


def test_embed_poses_accepts_both_input_layouts(random_dir):
    emb = _embedder(random_dir)
    kp, sc = synth_pose(15, seed=3)
    raw3 = np.concatenate([kp, sc[..., None]], axis=-1)
    np.testing.assert_array_equal(emb.embed_poses(raw3), emb.embed_poses(kp, sc))
    raw3[4, 7] = np.nan  # an absent joint (NaN) is zero confidence, not NaN output
    assert np.isfinite(emb.embed_poses(raw3)).all()
    with pytest.raises(ValueError):
        emb.embed_poses(kp)  # 2 channels and no scores


def test_empty_clip_raises(random_dir):
    emb = _embedder(random_dir)
    with pytest.raises(ValueError, match="T >= 1"):
        emb.embed_poses(np.zeros((0, 133, 3), np.float32))
    with pytest.raises(ValueError, match="T >= 1"):
        emb.embed_batch([np.zeros((0, 133, 3), np.float32)])


def test_clip_without_body_points_warns_but_embeds(random_dir, caplog):
    emb = _embedder(random_dir)
    kp, sc = synth_pose(8)
    sc[:, BODY] = 0.0
    with caplog.at_level(logging.WARNING, logger="vlt.embedding.signseek.embedder"):
        vec = emb.embed_poses(kp, sc)
    assert np.isfinite(vec).all() and "fewer than 4 confident body keypoints" in caplog.text


def test_long_clips_are_subsampled_deterministically(random_dir):
    emb = _embedder(random_dir)
    kp, sc = synth_pose(300, seed=4)
    full = emb.embed_poses(kp, sc)
    idx = sample_frames(300)
    assert len(idx) == 256
    np.testing.assert_array_equal(full, emb.embed_poses(kp[idx], sc[idx]))
    np.testing.assert_array_equal(full, emb.embed_poses(kp, sc))  # no randomness

    small = _embedder(random_dir, max_frames=50)
    np.testing.assert_array_equal(
        small.embed_poses(kp, sc),
        emb.embed_poses(kp[sample_frames(300, 50)], sc[sample_frames(300, 50)]),
    )


@pytest.mark.parametrize("dtype,torch_dtype", [("bf16", torch.bfloat16), ("fp16", torch.float16)])
def test_half_precision_embeddings(random_dir, dtype, torch_dtype):
    full = _embedder(random_dir)
    half = _embedder(random_dir, dtype=dtype)
    half.load()
    assert all(p.dtype == torch_dtype for p in half.model.parameters())
    kp, sc = synth_pose(40, seed=3)
    a, b = full.embed_poses(kp, sc), half.embed_poses(kp, sc)
    assert b.shape == (128,) and b.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(b), 1.0, atol=1e-5)  # normalised in fp32
    assert float(a @ b) > 0.98  # same embedding up to half-precision rounding
    # batching semantics are unchanged: equal-length clips match one-at-a-time
    clips = [synth_pose(40, seed=s) for s in (5, 6)]
    batched = _embedder(random_dir, dtype=dtype, batch_size=2).embed_batch(clips)
    singles = np.stack([half.embed_poses(*c) for c in clips])
    assert float((batched * singles).sum(axis=1).min()) > 0.99


def _mixed_clips():
    lengths = [40, 40, 97, 40, 7, 97, 40]
    return [synth_pose(T, seed=10 + i) for i, T in enumerate(lengths)]


def _record_forward_groups(emb):
    groups = []
    original = emb._forward

    def spy(group):
        groups.append([p["body"].shape[0] for p in group])
        return original(group)

    emb._forward = spy
    return groups


def test_batches_hold_only_clips_of_identical_length(random_dir):
    emb = _embedder(random_dir)
    groups = _record_forward_groups(emb)
    emb.embed_batch(_mixed_clips(), batch_size=2)
    assert all(len(set(g)) == 1 for g in groups), groups  # never a padded, mixed batch
    assert all(len(g) <= 2 for g in groups)
    assert sorted(len(g) for g in groups) == [1, 2, 2, 2]  # 40x4 -> 2+2, 97x2 -> 2, 7 -> 1


def test_batch_size_one_runs_every_clip_alone(random_dir):
    emb = _embedder(random_dir)
    groups = _record_forward_groups(emb)
    emb.embed_batch(_mixed_clips())  # default batch_size=1
    assert all(len(g) == 1 for g in groups)
    assert sorted(g[0] for g in groups) == [7, 40, 40, 40, 40, 97, 97]


def test_bucketed_batches_equal_batch_one_and_keep_input_order(random_dir):
    emb = _embedder(random_dir)
    clips = _mixed_clips()
    alone = np.stack([emb.embed_poses(kp, sc) for kp, sc in clips])
    for bs in (1, 2, 3, 8):
        batched = emb.embed_batch(clips, batch_size=bs)
        assert batched.shape == (len(clips), 128)
        # Equal to float32 rounding (same-length batches use differently blocked
        # matmuls, so not necessarily bit-identical).
        np.testing.assert_allclose(batched, alone, atol=1e-6)
    np.testing.assert_array_equal(emb.embed_batch(clips, batch_size=1), alone)


def test_embed_batch_takes_both_clip_layouts_and_empty_input(random_dir):
    emb = _embedder(random_dir)
    kp, sc = synth_pose(12, seed=5)
    raw3 = np.concatenate([kp, sc[..., None]], axis=-1)
    out = emb.embed_batch([(kp, sc), raw3])
    np.testing.assert_array_equal(out[0], out[1])
    assert emb.embed_batch([]).shape == (0, 128)
    with pytest.raises(ValueError, match="batch_size"):
        emb.embed_batch([raw3], batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        SignSeekEmbedderConfig(batch_size=0)


def test_embed_h5_both_formats(random_dir, tmp_path):
    emb = _embedder(random_dir)
    kp, sc = write_signseek_h5(tmp_path / "s.h5", T=14, seed=6)
    np.testing.assert_array_equal(emb.embed_h5(tmp_path / "s.h5"), emb.embed_poses(kp, sc))
    # end is inclusive
    np.testing.assert_array_equal(
        emb.embed_h5(tmp_path / "s.h5", start=2, end=5), emb.embed_poses(kp[2:6], sc[2:6])
    )

    full = write_rtmpose_h5(tmp_path / "r.h5", T=14, N=2, seed=7, absent={0: [0, 1, 2]})
    # person defaults to the slot with the most valid frames (slot 1)
    np.testing.assert_array_equal(emb.embed_h5(tmp_path / "r.h5"), emb.embed_poses(full[:, 1]))
    np.testing.assert_array_equal(
        emb.embed_h5(tmp_path / "r.h5", person=0), emb.embed_poses(np.nan_to_num(full[:, 0]))
    )
    # embed_video is an alias, so SimilaritySearch (which calls embed_video) works
    np.testing.assert_array_equal(
        emb.embed_video(tmp_path / "s.h5"), emb.embed_h5(tmp_path / "s.h5")
    )


def test_similarity_search_works_with_a_pose_embedder(random_dir, tmp_path):
    from vlt.embedding.similarity import SimilaritySearch

    emb = _embedder(random_dir)
    for i, name in enumerate(["HOUSE-1", "CAT-1"]):
        write_signseek_h5(tmp_path / f"{name}.h5", T=12, seed=30 + i)
    search = SimilaritySearch(emb)
    for name in ("HOUSE-1", "CAT-1"):
        search.index_video(tmp_path / f"{name}.h5", gloss=name.split("-")[0], dataset="d")
    own = search.find_similar(tmp_path / "HOUSE-1.h5", top_k=2, exclude_self=False)
    # A random-weight encoder barely responds to its input, so both clips score 1.0
    # to float32 precision and their order is a tie: check the self-match by id.
    sims = {m.video_id: m.similarity for m in own}
    assert set(sims) == {"HOUSE-1", "CAT-1"}
    assert sims["HOUSE-1"] == pytest.approx(1.0, abs=1e-5)
    others = search.find_similar(tmp_path / "HOUSE-1.h5", top_k=2)
    assert [m.video_id for m in others] == ["CAT-1"]


def test_get_embedder_builds_and_caches_a_signseek_embedder(random_dir):
    from vlt.embedding import BasePoseEmbedder, get_embedder, reset_embedders

    reset_embedders()
    try:
        emb = get_embedder("signseek", device="cpu", weights_dir=str(random_dir), batch_size=2)
        assert isinstance(emb, SignSeekEmbedder) and isinstance(emb, BasePoseEmbedder)
        assert emb.is_loaded() and emb.config.batch_size == 2
        assert (
            get_embedder("signseek", device="cpu", weights_dir=str(random_dir), batch_size=2) is emb
        )
    finally:
        reset_embedders()


def test_get_spotter_rejects_a_pose_embedder_instance(random_dir):
    from vlt.embedding import get_spotter

    with pytest.raises(TypeError, match="embeds pose clips"):
        get_spotter("signrep", embedder=_embedder(random_dir))


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------


def test_save_and_load_round_trip(tmp_path):
    torch.manual_seed(1)
    original = SignSeekEncoder(SignSeekConfig(trained_on="x", source_sha256="a" * 64)).eval()
    folder = original.save_pretrained(tmp_path / "m")
    assert {p.name for p in folder.iterdir()} == {"config.json", "model.safetensors"}

    loaded = SignSeekEncoder.from_pretrained(folder)
    assert not loaded.training and loaded.config == original.config
    assert set(loaded.state_dict()) == set(original.state_dict())
    for key, value in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)

    parts = preprocess_clip(*synth_pose(20, seed=8))
    data = {k: torch.from_numpy(v)[None] for k, v in parts.items()}
    mask = torch.ones(1, 20, dtype=torch.bool)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(data, mask), original(data, mask), rtol=0, atol=0)


def test_config_ignores_unknown_keys_and_keeps_provenance(tmp_path):
    cfg = SignSeekConfig.from_dict({"c_in": 64, "future_field": 1, "source_sha256": "abc"})
    assert cfg.source_sha256 == "abc" and not hasattr(cfg, "future_field")


def _write_variant(random_dir, tmp_path, mutate):
    tensors = load_file(str(random_dir / "model.safetensors"))
    mutate(tensors)
    out = tmp_path / "variant"
    out.mkdir()
    (out / "config.json").write_text((random_dir / "config.json").read_text())
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    return out


def test_strict_load_fails_on_a_missing_key(random_dir, tmp_path):
    out = _write_variant(random_dir, tmp_path, lambda t: t.pop("fc.2.bias"))
    with pytest.raises(RuntimeError, match=r"Missing key\(s\).*fc\.2\.bias"):
        SignSeekEncoder.from_pretrained(out)


def test_strict_load_fails_on_an_unexpected_key(random_dir, tmp_path):
    out = _write_variant(
        random_dir, tmp_path, lambda t: t.__setitem__("art_mask_tokens.body", torch.zeros(384))
    )
    with pytest.raises(RuntimeError, match=r"Unexpected key\(s\).*art_mask_tokens\.body"):
        SignSeekEncoder.from_pretrained(out)


def test_bf16_weights_are_cast_to_fp32_on_load(random_dir, tmp_path):
    out = _write_variant(
        random_dir,
        tmp_path,
        lambda t: t.update(
            {k: v.to(torch.bfloat16) for k, v in t.items() if v.is_floating_point()}
        ),
    )
    model = SignSeekEncoder.from_pretrained(out)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert model.conformer.pos_encoding.pe.dtype == torch.float32
