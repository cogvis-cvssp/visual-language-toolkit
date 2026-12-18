"""Write ``tests/fixtures/soke_posed_reference.npz`` for tests/gpu/test_soke_posed.py.

Per seeded feature pair of ``tests/_soke_synthetic.py``: three frames of the posed joints and the motion,
reconstruction and face columns, computed with ``vlt.metrics`` (the pull request that added this script
records a one-off cross-check against the original SOKE code). Needs torch, SMPL-X and FLAME files.

Usage (repo root): ``python scripts/make_soke_posed_reference.py [--check]``. Model files come from
``$VLT_SMPLX_DIR`` / ``$VLT_SMPLFX_ASSETS``, then the weights cache (``vlt download-weights smplx flame``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests import _soke_synthetic as synthetic  # noqa: E402
from vlt.metrics.body_adapters import clip_from_features, features_to_joints  # noqa: E402
from vlt.metrics.face import score_face  # noqa: E402
from vlt.metrics.reconstruction import frame_errors  # noqa: E402
from vlt.metrics.sign_production import score_clip  # noqa: E402

OUT_PATH = ROOT / "tests" / "fixtures" / "soke_posed_reference.npz"
# The tolerances of tests/gpu/test_soke_*.py: float32 posing differs in the last bits between
# BLAS builds and thread counts.
JOINT_ATOL, RTOL, ATOL = 1e-6, 1e-5, 1e-7


def build() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, (_, rst, ref) in synthetic.feature_pairs().items():
        clip = clip_from_features(rst, ref)
        out.update({f"{name}/joints/{k}": v[[0, len(v) // 2, -1]] for k, v in clip.items()})
        cols, face = score_clip(clip, pa=True), score_face(rst, ref)
        num = min(len(rst), len(ref))
        rst_j, ref_j = (features_to_joints(f[:num]) for f in (rst, ref))
        errors = frame_errors(rst_j["body"], ref_j["body"], rst_j["vertices"], ref_j["vertices"])
        out.update({f"{name}/col/{k}": np.float64(v) for k, v in cols.items()})
        out.update({f"{name}/mr/{k}": v for k, v in errors.items()})
        out.update({f"{name}/face/{k}": np.float64(v) for k, v in face.items()})
    return out


if __name__ == "__main__":
    data = build()
    if "--check" not in sys.argv:
        np.savez_compressed(OUT_PATH, **data)
        print(f"wrote {OUT_PATH}")
        sys.exit()
    old = np.load(OUT_PATH)
    assert set(data) == set(old.files), sorted(set(data) ^ set(old.files))
    for key, value in data.items():
        atol = JOINT_ATOL if "/joints/" in key else ATOL
        np.testing.assert_allclose(value, old[key], rtol=RTOL, atol=atol, err_msg=key)
    print(f"{OUT_PATH.name}: matches")
