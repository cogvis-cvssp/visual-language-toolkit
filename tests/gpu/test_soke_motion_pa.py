"""DTW-PA-JPE (torch Procrustes) on the seeded joints; see tests/test_soke_motion.py for the numpy columns."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests import _soke_synthetic as synthetic  # noqa: E402
from tests.test_soke_motion import EXPECTED  # noqa: E402
from vlt.metrics.dtw import dtw_jpe, rigid_align  # noqa: E402
from vlt.metrics.dtw_pa import rigid_align_batch  # noqa: E402
from vlt.metrics.sign_production import apply_soke_protocol, score_clip  # noqa: E402

RTOL = 1e-6  # float32 torch: BLAS builds differ in the last bits


@pytest.mark.parametrize("name", list(synthetic.JOINT_CLIPS))
def test_score_clip_pa_columns(name):
    dataset, clip = synthetic.joint_clips()[name]
    for group, scored in (("col", clip), ("proto", apply_soke_protocol(clip, dataset, 25.0))):
        ours = score_clip(scored, pa=True)
        for key, value in EXPECTED["clips"][name][group].items():
            if "PAJPE" in key:
                assert ours[key] == pytest.approx(value, rel=RTOL), (group, key)


def test_batched_procrustes_matches_numpy_on_reflected_and_degenerate_input():
    rng = np.random.default_rng(5)
    source = rng.normal(size=(8, 30, 3))
    target = source * np.array([1.0, -1.0, 1.0]) + 0.05 * rng.normal(size=source.shape)
    ours = rigid_align_batch(torch.from_numpy(source), torch.from_numpy(target)).numpy()
    for i in range(len(source)):
        np.testing.assert_allclose(ours[i], rigid_align(source[i], target[i]), atol=1e-5)
    zeros = torch.zeros(2, 5, 3)
    assert torch.equal(rigid_align_batch(zeros, zeros), zeros)
    assert dtw_jpe(np.zeros((4, 5, 3)), np.zeros((3, 5, 3)), procrustes=True) == 0


@pytest.mark.integration
@pytest.mark.parametrize("index", range(3))
def test_real_clip_pa_columns_match_soke(index):
    from tests import _soke_reference as real

    ref = real.load()
    clip = real.joints(ref, index)
    cropped = apply_soke_protocol(clip, str(ref["clip_datasets"][index]))
    for group, scored in (("col", clip), ("proto", cropped)):
        ours, theirs = score_clip(scored, pa=True), real.columns(ref, index, group)
        for part in real.PARTS:
            assert ours[f"DTW_PAJPE_{part}"] == theirs[f"DTW_PAJPE_{part}"], (group, part)
        if group == "col":
            assert ours["DTW_PAJPE_UBFIT_body"] == real.get(ref, index, "ubfit")
