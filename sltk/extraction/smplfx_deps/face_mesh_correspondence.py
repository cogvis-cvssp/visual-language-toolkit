"""MediaPipe FaceMesh landmarks -> points on the SMPL-FX surface.

No rasterization, no rendering. A MediaPipe landmark becomes a fixed barycentric
combination of three SMPL-X vertices, so evaluating all of them is one gather plus one
weighted sum, and it is differentiable in the vertices for free.

Where the correspondence comes from
-----------------------------------
`mediapipe_landmark_embedding.npz` is the canonical asset shipped with the FLAME
tracker family (metrical-tracker / SMIRK / EMOCA / TEASER / GUAVA -- all five copies
present on this machine are byte-identical). It holds, for 105 of the 468 MediaPipe
landmarks:

    landmark_indices (105,)   which MediaPipe landmark each entry refers to
    lmk_face_idx     (105,)   a face index into BASE FLAME topology (9976 faces)
    lmk_b_coords     (105, 3) barycentric weights within that face, summing to 1

Why 105 and not 468: the asset deliberately drops the face oval (jaw contour), which is
driven by head pose and identity rather than expression and is the least reliable to
put in correspondence. What it keeps is exactly what this pipeline is missing --
20/20 eyebrow points and 20/20 inner-lip points, neither of which has ANY supervision
from the 24 COCO-WholeBody face keypoints currently used, plus 20/20 outer lip,
32 eye-contour and 11 nose points.

The FLAME -> SMPL-X hop
-----------------------
`lmk_face_idx` indexes base FLAME topology, so each landmark resolves to three base
FLAME vertex ids, which map to base SMPL-X vertex ids through the standard
`SMPL-X__FLAME_vertex_ids.npy` (5023,) table. SMPL-FX appends teeth and mouth-interior
vertices AFTER the base 10475, so base indices stay valid in the larger mesh --
`buildFaceMeshEmbedding` asserts this rather than assuming it.
"""
import os

import numpy as np
import torch

# The five known copies, in preference order. TEASER is already a dependency of this
# pipeline, so its copy is the natural default.
DEFAULT_EMBEDDING_PATHS = (
    'assets/mediapipe_landmark_embedding.npz',
    '/home/mi00475/methods/TEASER/assets/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz',
    '/home/mi00475/methods/EHM-Tracker/assets/FLAME/mediapipe_landmark_embedding.npz',
    '/home/mi00475/methods/emoca/assets/FLAME/geometry/mediapipe_landmark_embedding.npz',
    '/home/mi00475/methods/GUAVA/assets/FLAME/mediapipe_landmark_embedding.npz',
)


def findEmbeddingFile(explicit_path=None, smplfx_assets_path=None):
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    if smplfx_assets_path:
        candidates += [os.path.join(smplfx_assets_path, 'mediapipe_landmark_embedding.npz'),
                       os.path.join(smplfx_assets_path, 'flame', 'mediapipe_landmark_embedding.npz')]
    candidates += list(DEFAULT_EMBEDDING_PATHS)
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        "mediapipe_landmark_embedding.npz not found. Pass --face_mesh_embedding, or copy it "
        f"into the SMPL-FX assets directory. Looked in: {candidates}")


def buildFaceMeshEmbedding(smplfx_model, smplfx_assets_path, embedding_path=None, verbose=True):
    """-> dict with, all as torch tensors:

        mp_indices (L,)    int64  MediaPipe landmark index for each entry
        vertex_ids (L, 3)  int64  SMPL-X vertex indices of the enclosing triangle
        bary       (L, 3)  float  barycentric weights, rows sum to 1
    """
    emb_path = findEmbeddingFile(embedding_path, smplfx_assets_path)
    emb = np.load(emb_path)
    mp_indices = np.asarray(emb['landmark_indices']).astype(np.int64).reshape(-1)
    lmk_face_idx = np.asarray(emb['lmk_face_idx']).astype(np.int64).reshape(-1)
    bary = np.asarray(emb['lmk_b_coords']).astype(np.float64).reshape(-1, 3)
    assert np.allclose(bary.sum(-1), 1.0, atol=1e-4), "barycentric rows must sum to 1"

    # Base FLAME topology: faces_tensor is the ORIGINAL 9976-face set. `faces` on the same
    # module includes the added teeth, so it must not be used here.
    flame_faces = smplfx_model.FLAME.faces_tensor.detach().cpu().numpy().astype(np.int64)
    assert lmk_face_idx.max() < len(flame_faces), (
        f"embedding references FLAME face {lmk_face_idx.max()} but the model has "
        f"{len(flame_faces)} base faces -- topology mismatch")

    corr_path = os.path.join(smplfx_assets_path, 'SMPL-X__FLAME_vertex_ids.npy')
    flame_to_smplx = np.load(corr_path).astype(np.int64).reshape(-1)   # (5023,) FLAME vid -> SMPL-X vid

    flame_tri = flame_faces[lmk_face_idx]                              # (L, 3) base FLAME vids
    assert flame_tri.max() < len(flame_to_smplx), (
        f"FLAME vertex id {flame_tri.max()} exceeds the correspondence table "
        f"({len(flame_to_smplx)} entries)")
    vertex_ids = flame_to_smplx[flame_tri]                             # (L, 3) SMPL-X vids

    n_verts = smplfx_model.v_template.shape[0]
    assert vertex_ids.max() < n_verts, (
        f"mapped SMPL-X vertex id {vertex_ids.max()} exceeds the model's {n_verts} vertices")

    out = {'mp_indices': torch.from_numpy(mp_indices),
           'vertex_ids': torch.from_numpy(vertex_ids),
           'bary': torch.from_numpy(bary).float(),
           # kept so verifyEmbedding can re-derive the landmarks through FLAME independently
           '_lmk_face_idx': torch.from_numpy(lmk_face_idx)}
    if verbose:
        print(f"FaceMesh embedding: {len(mp_indices)} landmarks from {emb_path}")
    return out


def evaluateFaceMeshLandmarks(vertices, embedding):
    """vertices (B, V, 3) -> (B, L, 3) landmark positions. Differentiable in `vertices`."""
    vid = embedding['vertex_ids'].to(vertices.device)      # (L, 3)
    bary = embedding['bary'].to(vertices.device, vertices.dtype)   # (L, 3)
    tri = vertices[:, vid]                                 # (B, L, 3, 3)
    return (tri * bary[None, :, :, None]).sum(dim=2)


def verifyEmbedding(smplfx_model, embedding, atol=1e-4, verbose=True):
    """Independent check that the FLAME->SMPL-X hop is correct.

    Evaluates the landmarks twice on the neutral template -- once in FLAME space through
    the FLAME vertices directly, once in SMPL-X space through the mapped vertex ids -- and
    compares. A wrong correspondence table, or a wrong assumption about base vertex indices
    surviving the teeth/mouth-interior append, would show up as a large residual.

    The two templates do not share an origin (FLAME's is head-centred, SMPL-X's is rooted at
    the body), so the clouds differ by a rigid translation of ~0.29 m by construction. The
    comparison is therefore made after removing each cloud's centroid: what must match is
    the SHAPE of the landmark configuration, not its absolute placement.
    """
    with torch.no_grad():
        lmk_face_idx = embedding.get('_lmk_face_idx')
        if lmk_face_idx is None:
            if verbose:
                print("verifyEmbedding: skipped ('_lmk_face_idx' not kept in the embedding)")
            return None

        # Run the whole check on the CPU so it works whatever device the model sits on.
        flame_v = smplfx_model.FLAME.v_template[None].detach().cpu().float()
        flame_faces = smplfx_model.FLAME.faces_tensor.detach().cpu().long()
        bary = embedding['bary'][None, :, :, None].cpu().float()

        tri_flame = flame_faces[lmk_face_idx.cpu().long()]
        lmk_flame = (flame_v[:, tri_flame] * bary).sum(dim=2)

        smplx_v = smplfx_model.v_template[None].detach().cpu().float()
        lmk_smplx = (smplx_v[:, embedding['vertex_ids'].cpu().long()] * bary).sum(dim=2)

        offset = (lmk_flame.mean(1) - lmk_smplx.mean(1))
        diff = (lmk_flame - lmk_smplx - offset[:, None]).norm(dim=-1)
        ok = bool(diff.max() < atol)
        if verbose:
            print(f"verifyEmbedding: centroid offset {offset.norm().item():.4f} m (expected, "
                  f"different template origins); residual after removing it: max "
                  f"{diff.max().item():.3e} m, mean {diff.mean().item():.3e} m -> "
                  f"{'OK' if ok else 'MISMATCH'}")
        return diff.max().item()
