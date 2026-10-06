"""How the FLAME head joins the SMPL-X body in SMPL-FX, baked into the template and blendshapes.

Every option is affine in the shape and expression coefficients, so it is applied once to the
template, the SMPL-X shapedirs and the FLAME expr_dirs at construction, and posing is plain LBS.
- linear: Maxim Ivashechkin's SMPL optim neck. The head is anchored (FLAME's shape and expression leave the
  mean of the neck rings in place) and each ring lerps from SMPL-X (bottom ring) to FLAME by its index.
- native: SMPL-X's own neck at FLAME's neck boundary, fading into the FLAME head by a smoothstep of
  geodesic distance (anchored as linear). Tuned in optimization_3dgs scripts.render.neck_smooth (band
  roughness vs native SMPL-X): 0.99x Laplacian, 0.91x p99 dihedral; the face mask moves <= 0.71 mm.
- rings: the SMPL-X shape fades over the rings and is cleared above them (the SMPL-FX repo default).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import dijkstra

NECK_RINGS = json.loads(
    (Path(__file__).parent / "neck_rings.json").read_text()
)  # FLAME vertex ids, bottom ring '1'
BLEND_M = 0.11  # geodesic ramp length; ring 10 (under the chin) sits at ~99 mm, the face mask at >= 118 mm
JAW_TAPER_M = 0.02  # jaw LBS weight ramps 0 (neck rings) -> SMPL-X's own; seeding it on the whole ramp moved the chin 6 mm
SMOOTH_ITERS = 40  # Taubin (0.5, -0.53) pairs on the FLAME - SMPL-X displacement over the ramp
JAW_JOINT, HEAD_JOINT = 22, 15


def smoothstep(t: np.ndarray) -> np.ndarray:
    """C1 ramp 3t^2 - 2t^3 of `t` clipped to [0, 1]."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def geodesic_distance(faces: np.ndarray, verts: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Edge-length (Dijkstra) distance (V,) from the `seeds` over the mesh; inf where unreachable."""
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0
    )
    lengths = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    graph = sp.csr_matrix((lengths, (edges[:, 0], edges[:, 1])), shape=(len(verts), len(verts)))
    return dijkstra(graph, directed=False, indices=seeds, min_only=True)


def taubin_operator(
    faces: np.ndarray, num_verts: int, region: np.ndarray, iters: int
) -> tuple[np.ndarray, np.ndarray]:
    """`iters` Taubin (0.5, -0.53) passes of neighbour-mean smoothing on `region` as one linear map.

    Returns (cols, M) with smoothed[region] = M @ x[cols]; neighbours count once per shared face.
    """
    rows = faces[:, [0, 0, 1, 1, 2, 2]].ravel()
    cols = faces[:, [1, 2, 0, 2, 0, 1]].ravel()
    adjacency = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(num_verts, num_verts))
    degree = np.asarray(adjacency.sum(1)).ravel()
    mean = sp.diags(1 / np.maximum(degree, 1)) @ adjacency
    eye = sp.identity(num_verts, format="csr")
    in_region = sp.diags(np.isin(np.arange(num_verts), region).astype(float))
    op = eye
    for _ in range(iters):
        for weight in (0.5, -0.53):
            op = (eye + weight * in_region @ (mean - eye)) @ op
    op = np.asarray(op[region].todense())
    used = np.where((op != 0).any(0))[0]
    return used, op[:, used]


def taper_jaw_weights(
    lbs_weights: torch.Tensor,
    faces: np.ndarray,
    verts: np.ndarray,
    seeds: np.ndarray,
    taper_m: float = JAW_TAPER_M,
) -> torch.Tensor:
    """Ramp the jaw's LBS weight from 0 at `seeds` to its own over `taper_m` of geodesic distance; the
    removed weight goes to the head (the jaw's parent), which scales the jaw displacement exactly.
    """
    dist = geodesic_distance(faces, verts, seeds)
    taper = torch.as_tensor(
        smoothstep(np.nan_to_num(dist / taper_m, nan=1.0, posinf=1.0)), dtype=lbs_weights.dtype
    )
    weights = lbs_weights.clone()
    moved = weights[:, JAW_JOINT] * (1 - taper)
    weights[:, JAW_JOINT] -= moved
    weights[:, HEAD_JOINT] += moved
    return weights


def _ring_vertices(flame_corr: np.ndarray) -> list[np.ndarray]:
    """SMPL-FX vertex ids of each neck ring, bottom first."""
    return [flame_corr[np.asarray(ring)] for ring in NECK_RINGS.values()]


def anchor_head(expr_dirs: torch.Tensor, flame_corr: np.ndarray) -> torch.Tensor:
    """Shift the FLAME blendshapes on the head so they leave the mean of the neck rings in place."""
    neck = np.concatenate(_ring_vertices(flame_corr))
    out = expr_dirs.clone()
    out[flame_corr] -= expr_dirs[neck].mean(0)
    return out


def bake_linear_neck(model: torch.nn.Module, shapedirs_native: torch.Tensor) -> None:
    """Ring i of n becomes (1 - i/n) SMPL-X + i/n FLAME (un-anchored); the rest of the head is anchored."""
    expr_dirs, shapedirs = anchor_head(model.expr_dirs, model.flame_corr), model.shapedirs.clone()
    rings = _ring_vertices(model.flame_corr)
    for i, ring in enumerate(rings):
        t = i / len(rings)
        expr_dirs[ring] = t * model.expr_dirs[ring]
        shapedirs[ring] = (1 - t) * shapedirs_native[ring]
    model.expr_dirs, model.shapedirs = expr_dirs, shapedirs


def bake_rings_neck(model: torch.nn.Module, shapedirs_native: torch.Tensor) -> None:
    """The SMPL-X shape scales 0.9 -> 0.1 over the rings and is cleared on the rest of the head."""
    shapedirs = model.shapedirs.clone()
    for ratio, ring in zip(
        np.linspace(0.9, 0.1, len(NECK_RINGS)), _ring_vertices(model.flame_corr)
    ):
        shapedirs[ring] = ratio * shapedirs_native[ring]
    model.shapedirs = shapedirs


def bake_native_neck(
    model: torch.nn.Module, v_native: torch.Tensor, shapedirs_native: torch.Tensor
) -> None:
    """Bake the native neck into `model`'s v_template, shapedirs and expr_dirs, and taper its jaw weights.

    The head is anchored first, as in the linear neck.
    `model` is an SMPLFX with the FLAME head in place and the SMPL-X shape cleared on it; `v_native` (V, 3)
    and `shapedirs_native` (V, 3, B) are the SMPL-X template and shapedirs before that. On the band
    within BLEND_M of the bottom ring, every field x becomes native + w * smooth(x - native), w the
    smoothstep of the geodesic distance: native SMPL-X (C1) at the bottom ring, pure FLAME from BLEND_M up.
    Smoothing the displacement keeps FLAME's neck bumps out of the ramp (Laplacian 1.07x native -> 1.00x).
    """
    faces = np.asarray(model.faces, dtype=np.int64)
    verts = model.v_template.detach().cpu().numpy()
    flame_corr = model.flame_corr
    rings = _ring_vertices(flame_corr)
    dist = geodesic_distance(faces, verts, rings[0])
    band = np.unique(
        flame_corr[dist[flame_corr] < BLEND_M]
    )  # the teeth are unreachable: pure FLAME
    cols, smoother = taubin_operator(faces, len(verts), band, SMOOTH_ITERS)
    weight = torch.as_tensor(smoothstep(dist[band] / BLEND_M))
    smoother = torch.as_tensor(smoother)

    def blend(field: torch.Tensor, native: torch.Tensor) -> torch.Tensor:  # (V, 3[, K])
        shape = (-1,) + (1,) * (field.ndim - 1)
        displacement = torch.einsum("rc,c...->r...", smoother.to(field), (field - native)[cols])
        out = field.clone()
        out[band] = native[band] + weight.to(field).reshape(shape) * displacement
        return out

    model.expr_dirs = anchor_head(model.expr_dirs, flame_corr)
    model.v_template = blend(model.v_template, v_native.to(model.v_template))
    model.shapedirs = blend(model.shapedirs, shapedirs_native.to(model.shapedirs))
    model.expr_dirs = blend(model.expr_dirs, torch.zeros_like(model.expr_dirs))
    model.lbs_weights = taper_jaw_weights(
        model.lbs_weights, faces, verts, np.unique(np.concatenate(rings))
    )
