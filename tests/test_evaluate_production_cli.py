"""``vlt evaluate-production`` wiring and the model-file resolvers (torch-free: scoring is stubbed).

The real scoring path runs in tests/gpu/test_soke_posed.py.
"""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from vlt.cli.main import main


@pytest.fixture
def fake_scores(monkeypatch):
    """evaluate_clip stub: DTW_JPE_body = generated length; records the keyword arguments."""
    calls: list[dict] = []

    def fake(gen, ref, **kwargs):
        calls.append(kwargs)
        return {"DTW_JPE_body": float(len(gen))}

    monkeypatch.setattr("vlt.metrics.body_adapters.evaluate_clip", fake)
    return calls


def _run(*args):
    return CliRunner().invoke(main, ["evaluate-production", *map(str, args)])


@pytest.fixture
def dirs(tmp_path):
    for side in ("gen", "ref"):
        (tmp_path / side).mkdir()
    for name, num_frames in {"a": 4, "b": 8}.items():
        np.save(tmp_path / "gen" / f"{name}.npy", np.zeros((num_frames, 184), np.float32))
        np.save(tmp_path / "ref" / f"{name}.npy", np.zeros((10, 184), np.float32))
    return tmp_path / "gen", tmp_path / "ref"


def test_directories_are_matched_by_name_and_averaged(tmp_path, dirs, fake_scores):
    np.save(dirs[0] / "only_generated.npy", np.zeros((3, 184)))
    out = tmp_path / "new" / "scores.json"
    result = _run(*dirs, "-o", out, "--target-fps", 30, "--ref-fps", 50, "--dataset", "csl", "--no-pa", "--face",
                  "--smplx-dir", tmp_path, "--smplfx-assets", tmp_path)  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "2 clips" in result.output and "no counterpart for 1 clips" in result.output
    scores = json.loads(out.read_text())
    assert scores["n"] == 2 and scores["mean"]["DTW_JPE_body"] == 6.0
    assert fake_scores[0] == {"fps": 25.0, "ref_fps": 50.0, "target_fps": 30.0, "dataset": "csl", "pa": False,
                              "face": True, "model_dir": tmp_path, "smplfx_assets": tmp_path,
                              "device": "cpu"}  # fmt: skip


def test_soke_names_and_two_files_pair_whatever_their_names(dirs, fake_scores):
    result = _run(dirs[0] / "a.npy", dirs[1] / "b.npy", "--soke-names")
    assert result.exit_code == 0, result.output
    assert "1 clips" in result.output and "DTW_MPJPE_PA_body: 4.0000" in result.output


@pytest.mark.parametrize("files", [("a.npy", "a_smplfx.h5"), ("a.txt",)])
def test_bad_inputs_are_rejected(tmp_path, files):
    for name in files:
        (tmp_path / name).touch()
    path = tmp_path if len(files) > 1 else tmp_path / files[0]
    result = _run(path, path)
    assert result.exit_code != 0 and "one file per clip" in result.output


def test_no_matching_clips(tmp_path, dirs):
    assert "no generated / reference clips" in _run(dirs[0], tmp_path).output


@pytest.mark.parametrize("env", ["VLT_SMPLX_DIR", "VLT_SMPLFX_ASSETS"])
def test_model_file_resolution(tmp_path, monkeypatch, env):
    from vlt.metrics.body_adapters import resolve_smplx_dir
    from vlt.metrics.face import resolve_smplfx_assets

    resolve = resolve_smplx_dir if env == "VLT_SMPLX_DIR" else resolve_smplfx_assets
    monkeypatch.setenv(env, "")  # empty counts as unset
    for found in (None, tmp_path / "nlf" / "SMPLX_NEUTRAL.npz"):  # missing, not in <root>/smplx/
        monkeypatch.setattr("vlt.extraction.weights.get_weight_path", lambda name, p=found: p)
        with pytest.raises(FileNotFoundError, match=env):
            resolve()
    monkeypatch.setenv(env, str(tmp_path))
    assert str(resolve()) == str(resolve("")) == str(tmp_path)
    assert str(resolve(tmp_path / "arg")) == str(tmp_path / "arg")


def test_asset_layouts(tmp_path):
    from vlt.metrics.body_adapters import find_asset

    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "corr.npy").touch()  # weights-cache layout
    (tmp_path / "masks.pkl").touch()  # flat layout
    assert find_asset(tmp_path, "corr.npy") == tmp_path / "shared" / "corr.npy"
    assert find_asset(tmp_path, "masks.pkl") == tmp_path / "masks.pkl"
    with pytest.raises(FileNotFoundError, match="FLAME_NEUTRAL.pkl"):
        find_asset(tmp_path, "FLAME_NEUTRAL.pkl")


@pytest.mark.parametrize("shape", [(5, 133), (184,), (1, 5, 184)])
def test_posing_rejects_other_layouts(shape):
    from vlt.metrics.body_adapters import features_to_joints
    from vlt.metrics.face import face_vertices

    for pose in (features_to_joints, lambda features: face_vertices(None, features)):
        with pytest.raises(ValueError, match="184"):
            pose(np.zeros(shape))
