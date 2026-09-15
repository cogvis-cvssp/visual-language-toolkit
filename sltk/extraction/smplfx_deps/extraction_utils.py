import torch
import numpy as np

from .vision3d import rigidTransformRT
from .utils_smplx import getSMPLXOut


def renderFromSMPLXParams(smplx_kwargs, smplx_params, K, RT, save_folder, img_hw, save_ext='.png', BS_render=64):
    """Render SMPLX params to images. Requires pytorch3d rendering (optional)."""
    try:
        from drawer import render_3d_overlay_pytorch3d_split
    except ImportError:
        raise ImportError("Rendering requires 'drawer' module. This is optional for fitting.")
    assert K.shape == (3, 3)
    with torch.no_grad():
        smplx_out, smplx_model = getSMPLXOut(smplx_kwargs, 'cuda', smplx_params, BS=512, run_with_verts=True)
    if RT is not None:
        assert RT.shape == (3, 4)
        smplx_out['vertices'] = rigidTransformRT(smplx_out['vertices'], RT[None])
    render_3d_overlay_pytorch3d_split(smplx_out['vertices'], smplx_model.faces, K, None, BS_render, False, save_folder, None, save_ext, np.arange(len(smplx_out['vertices'])), img_hw=img_hw)


def replaceKeypointsWeightsWithHandModelSuccess(weights, rhand_idxs, lhand_idxs, success_r, success_l, failed_weight=0.1):
    """Down-weight the 2D hand keypoints on frames where the model-based hand estimate failed.

    Model-based hand pose estimation is usually more robust than the 2D detector, so where it
    succeeded its result should dominate. Where it failed the 2D keypoints are all that is left,
    and zeroing them leaves the hand entirely unconstrained for the length of the failure -- hence
    a small ``failed_weight`` rather than 0. Pass ``failed_weight=0.0`` for the old hard gating.

    Takes the NORMALISED weights (convertMMPoseScores2WeightsOpenPose133's output), shaped
    (N, C, 133[, 1]).
    """
    assert weights.ndim in (3, 4) and weights.shape[2] == 133, f"expected normalised weights of shape (N, C, 133[, 1]), got {tuple(weights.shape)}"
    assert len(success_l) == len(success_r) == weights.shape[0]
    assert success_l.ndim == success_r.ndim == 1
    assert 0.0 <= failed_weight <= 1.0, "failed_weight is a fraction of the detector weight to keep on failed frames"

    for idxs, success in [(rhand_idxs, success_r), (lhand_idxs, success_l)]:
        factor = torch.where(torch.as_tensor(np.asarray(success)).bool(), 1.0, failed_weight).float()
        weights[:, :, idxs] *= factor.view(-1, *([1] * (weights.ndim - 1)))
    return weights