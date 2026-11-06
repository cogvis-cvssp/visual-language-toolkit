"""SMPL-FX bakes its neck and mouth planes into the template and blendshapes at construction.

These check, on random fields (no model files needed), that the baked model equals the per-call
computation it replaced: SMPL optim's anchored linear neck and its bilinear mouth planes.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from sltk.extraction.smplfx_deps.smpl_fx.body_models import (
    _mouth_plane_weights,
    _to_rotmats,
)
from sltk.extraction.smplfx_deps.smpl_fx.neck import bake_linear_neck


def test_linear_neck_bake_matches_per_call_blend():
    gen = torch.Generator().manual_seed(0)
    num_verts, num_betas, num_face = 6000, 4, 5
    rng = np.random.default_rng(0)
    flame_corr = rng.permutation(num_verts)[:5023]
    # 11 disjoint rings of FLAME vertex ids, bottom first (shape of body_models/flame/neck_rings.json)
    ring_ids = rng.permutation(5023)[: 11 * 30].reshape(11, 30)
    neck_rings = {str(i + 1): ids.tolist() for i, ids in enumerate(ring_ids)}
    template = torch.randn(num_verts, 3, generator=gen, dtype=torch.float64)
    shapedirs_native = torch.randn(num_verts, 3, num_betas, generator=gen, dtype=torch.float64)
    shapedirs = shapedirs_native.clone()
    shapedirs[flame_corr] = 0
    expr_dirs = torch.zeros(num_verts, 3, num_face, dtype=torch.float64)
    expr_dirs[flame_corr] = torch.randn(
        len(flame_corr), 3, num_face, generator=gen, dtype=torch.float64
    )
    betas = torch.randn(2, num_betas, generator=gen, dtype=torch.float64)
    face = torch.randn(2, num_face, generator=gen, dtype=torch.float64)

    # Per call, as SMPL optim's SMPLFX.forward: anchor the head on the rings' mean, then lerp ring i of n
    v_flame = template + torch.einsum("bk,vdk->bvd", face, expr_dirs)
    v_smplx = template + torch.einsum("bk,vdk->bvd", betas, shapedirs_native)
    expected = v_flame + torch.einsum("bk,vdk->bvd", betas, shapedirs)
    neck = flame_corr[np.concatenate(list(neck_rings.values()))]
    expected[:, flame_corr] = v_flame[:, flame_corr] + (template[neck] - v_flame[:, neck]).mean(
        1, keepdim=True
    )
    for i, ring in enumerate(neck_rings.values()):
        t, idx = i / len(neck_rings), flame_corr[ring]
        expected[:, idx] = t * v_flame[:, idx] + (1 - t) * v_smplx[:, idx]

    model = SimpleNamespace(flame_corr=flame_corr, expr_dirs=expr_dirs, shapedirs=shapedirs)
    bake_linear_neck(model, shapedirs_native, neck_rings)
    baked = (
        template
        + torch.einsum("bk,vdk->bvd", betas, model.shapedirs)
        + torch.einsum("bk,vdk->bvd", face, model.expr_dirs)
    )
    torch.testing.assert_close(baked, expected)


def test_mouth_plane_weights_match_bilinear_corners():
    res_u, res_v = 10, 20
    corners = torch.randn(6, 3, dtype=torch.float64)  # the 6 mouth-corner vertices
    uu, vv = torch.meshgrid(
        torch.linspace(0, 1, res_u, dtype=torch.float64),
        torch.linspace(0, 1, res_v, dtype=torch.float64),
        indexing="xy",
    )

    def plane(p1, p2, p3, p4):  # SMPL optim's generate_mesh_from_4_points_batch for one mesh
        return (
            ((1 - uu) * (1 - vv))[..., None] * p2
            + (uu * (1 - vv))[..., None] * p1
            + ((1 - uu) * vv)[..., None] * p4
            + (uu * vv)[..., None] * p3
        ).reshape(-1, 3)

    expected = torch.cat(
        [
            plane(corners[0], corners[1], corners[4], corners[5]),
            plane(corners[2], corners[3], corners[4], corners[5]),
        ]
    )
    torch.testing.assert_close(_mouth_plane_weights(res_u, res_v).double() @ corners, expected)


def test_axis_angle_batch_of_three_is_not_read_as_a_rotation():
    """A (3, 3) pose is three axis-angle rows, not one rotation matrix."""
    from smplx.lbs import batch_rodrigues

    pose = 0.3 * torch.randn(3, 3, generator=torch.Generator().manual_seed(0))
    expected = batch_rodrigues(pose).reshape(3, 1, 3, 3)
    torch.testing.assert_close(_to_rotmats(pose, 1, 3, True, None), expected)
    torch.testing.assert_close(_to_rotmats(expected, 1, 3, True, None), expected)
