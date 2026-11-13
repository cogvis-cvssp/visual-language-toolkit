"""Stitched and EHM-unified 3D avatar rendering from SMPL-X + WiLoR + FLAME.

Two assembly strategies are provided:

**Umeyama-stitched** (:func:`render_stitched_avatar`,
:func:`render_composite_aligned_frame`): SMPL-X body is kept as-is; WiLoR
MANO hands and TEASER FLAME head are rigidly aligned onto the body joints via
Umeyama similarity transform.  Fast and dependency-light but may show visible
seams at the wrist/neck boundary.

**EHM-unified** (:func:`render_stitched_avatar_ehm`,
:func:`render_composite_aligned_frame_ehm`): The EHM PyTorch module is used to
substitute MANO hand vertices and FLAME head vertices directly into the SMPL-X
mesh template before LBS, producing a single seamless whole-body mesh.
Requires ``VLT_SMPLX_ASSETS_DIR`` / ``VLT_FLAME_ASSETS_DIR`` /
``VLT_MANO_DIR`` to be set (same assets as the EHM extractor).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from vlt.io.detections import open_legacy_h5, select_teaser_group
from vlt.visualization.frames._common import _read_exact_frame, _umeyama_align, logger

# ``_get_flame_processor`` / ``_get_mano_model`` are re-imported here (and used by
# the avatar builders) so the package's public surface — which exposed these from
# the old single module — is preserved when imported via ``avatars``.
from vlt.visualization.frames.mesh3d import (  # noqa: F401
    _get_flame_processor,
    _get_mano_model,
    _get_smplx_masked_faces,
    _get_smplx_model,
)

# ---------------------------------------------------------------------------
# EHM model cache
# ---------------------------------------------------------------------------

_EHM_MODEL_CACHE: dict[str, Any] = {}


def _get_ehm_model(hand_mode: str = "mano") -> Any:
    """Load and cache an EHM model.

    Resolves asset directories via :func:`~vlt.extraction.weights.get_weight_path`
    (which checks ``VLT_SMPLX_ASSETS_DIR`` / ``VLT_FLAME_ASSETS_DIR`` /
    ``VLT_MANO_DIR`` env vars and the bundled weights cache).

    Args:
        hand_mode: ``"mano"`` substitutes WiLoR MANO hand vertices into the
            template; ``"smplx"`` keeps SMPL-X body hands.

    Raises:
        RuntimeError: If a required asset directory cannot be resolved.
        ImportError: If ``vlt.extraction.ehm_deps`` is not available.
    """
    cache_key = f"ehm_{hand_mode}"
    if cache_key in _EHM_MODEL_CACHE:
        return _EHM_MODEL_CACHE[cache_key]

    from vlt.extraction.ehm_deps.EHM import EHM
    from vlt.extraction.weights import get_weight_path

    smplx_p = get_weight_path("smplx_assets_dir")
    smplx_dir = str(smplx_p) if smplx_p else None

    flame_p = get_weight_path("flame_assets_dir")
    flame_dir = str(flame_p) if flame_p else smplx_dir

    # Cross-model correspondence files (SMPL-X__FLAME_vertex_ids.npy,
    # SMPLX_to_J14.pkl, MANO_SMPLX_vertex_ids.pkl, …) live in body_models/shared/
    # under the current layout. SMPLX's _shared() falls back to smplx_assets_dir
    # when this is None, which no longer holds those files — so resolve and pass
    # it explicitly, mirroring EHMConfig in vlt.extraction.ehm.
    shared_p = get_weight_path("shared_assets_dir")
    shared_dir = str(shared_p) if shared_p else smplx_dir

    mano_p = get_weight_path("wilor_mano_dir")
    mano_dir = str(mano_p) if mano_p else None

    missing = [
        name
        for name, val in [
            ("smplx_assets_dir", smplx_dir),
            ("flame_assets_dir", flame_dir),
            ("mano_assets_dir", mano_dir),
        ]
        if not val
    ]
    if missing:
        raise RuntimeError(
            f"EHM requires asset directories: {missing}. "
            "Set VLT_SMPLX_ASSETS_DIR / VLT_FLAME_ASSETS_DIR / VLT_MANO_DIR."
        )

    ehm = EHM(
        flame_assets_dir=flame_dir,
        smplx_assets_dir=smplx_dir,
        shared_assets_dir=shared_dir,
        mano_assets_dir=mano_dir,
        hand_mod=hand_mode,
    ).eval()
    _EHM_MODEL_CACHE[cache_key] = ehm
    return ehm


def _read_nlf_frame_for_ehm(
    f,
    frame_num: int,
    n_shape: int = 300,
    n_exp: int = 50,
) -> tuple[dict, np.ndarray] | None:
    """Read NLF SMPL-X params for one frame as an EHM ``body_param_dict``.

    Returns:
        ``(body_params, trans)`` where *trans* is the NLF camera translation
        ``(3,)``, or ``None`` if no detection at this frame.
    """
    import torch

    if "smplx" not in f:
        print(f"NLF file missing 'smplx' group; cannot read frame {frame_num}.")
        return None
    img_idx = f["img_idx"][:]
    mask = img_idx == frame_num
    if not mask.any():
        return None
    idx = int(np.where(mask)[0][0])

    def _r(key: str, fallback: tuple) -> np.ndarray:
        if key in f:
            return np.asarray(f[key][idx : idx + 1], dtype=np.float32)
        return np.zeros((1, *fallback), dtype=np.float32)

    global_orient = torch.from_numpy(_r("smplx/global_orient", (3,)))  # (1, 3)
    body_pose = torch.from_numpy(_r("smplx/body_pose", (63,)))  # (1, 63)
    left_hand_pose = torch.from_numpy(_r("smplx/left_hand_pose", (45,)))  # (1, 45)
    right_hand_pose = torch.from_numpy(_r("smplx/right_hand_pose", (45,)))  # (1, 45)
    jaw_pose = torch.from_numpy(_r("smplx/jaw_pose", (3,)))  # (1, 3)
    betas_raw = torch.from_numpy(_r("smplx/betas", (n_shape,)))  # (1, k)

    # Reshape flat NLF arrays to the (1, N_joints, 3) format EHM.forward expects.
    if global_orient.ndim == 2:
        global_orient = global_orient.unsqueeze(1)  # (1, 1, 3)
    if body_pose.ndim == 2 and body_pose.shape[1] == 63:
        body_pose = body_pose.reshape(1, 21, 3)
    if left_hand_pose.ndim == 2 and left_hand_pose.shape[1] == 45:
        left_hand_pose = left_hand_pose.reshape(1, 15, 3)
    if right_hand_pose.ndim == 2 and right_hand_pose.shape[1] == 45:
        right_hand_pose = right_hand_pose.reshape(1, 15, 3)
    if jaw_pose.ndim == 2:
        jaw_pose = jaw_pose.unsqueeze(1)  # (1, 1, 3)

    n_actual = betas_raw.shape[1]
    if n_actual < n_shape:
        betas = torch.cat([betas_raw, torch.zeros(1, n_shape - n_actual)], dim=1)
    else:
        betas = betas_raw[:, :n_shape]

    trans = np.asarray(f["smplx/trans"][idx], dtype=np.float32)  # (3,)

    body_params = {
        "shape": betas,  # (1, n_shape)
        "global_pose": global_orient,  # (1, 1, 3)
        "body_pose": body_pose,  # (1, 21, 3)
        "jaw_pose": jaw_pose,  # (1, 1, 3)
        "left_hand_pose": left_hand_pose,  # (1, 15, 3)
        "right_hand_pose": right_hand_pose,  # (1, 15, 3)
        "exp": torch.zeros(1, n_exp),  # (1, n_exp)
    }
    return body_params, trans


def _read_wilor_frame_for_ehm(f, frame_num: int) -> dict | None:
    """Read WiLoR MANO params for one frame as an EHM ``mano_param_dict``.

    WiLoR stores rotation matrices (``pose2rot=False``).  Detections are split
    into left/right via the ``right`` flag array and normalised to the shapes
    expected by :class:`~vlt.extraction.ehm_deps.EHM`.

    Returns:
        ``{"right_hand": {...}, "left_hand": {...}}`` or ``None`` if no MANO
        detections exist for this frame.
    """
    import torch

    if "mano" not in f:
        return None
    img_idx = f["img_idx"][:]
    mask = img_idx == frame_num
    if not mask.any():
        return None

    global_orient_all = np.asarray(f["mano/global_orient"][:], dtype=np.float32)[mask]
    hand_pose_all = np.asarray(f["mano/hand_pose"][:], dtype=np.float32)[mask]
    right_flags = np.asarray(f["right"][:], dtype=bool)[mask]

    rh_pose = rh_orient = lh_pose = lh_orient = None

    for i, is_right in enumerate(right_flags):
        h_orient = torch.from_numpy(global_orient_all[i : i + 1])  # (1, ...)
        h_pose = torch.from_numpy(hand_pose_all[i : i + 1])  # (1, ...)

        # WiLoR global_orient is stored as a rotation matrix — normalise to
        # (1, 3, 3) so EHM's remapIndependentHandToBody gets shape (B, 3, 3).
        if h_orient.ndim == 4 and h_orient.shape[1] == 1:
            h_orient = h_orient.squeeze(1)  # (1, 1, 3, 3) → (1, 3, 3)

        if is_right:
            rh_pose, rh_orient = h_pose, h_orient
        else:
            lh_pose, lh_orient = h_pose, h_orient

    if rh_pose is None and lh_pose is None:
        return None

    # Default for whichever hand was not detected: identity rotation + zero pose.
    _eye = torch.eye(3).unsqueeze(0)  # (1, 3, 3)
    _zeros = torch.zeros(1, 15, 3)  # (1, 15, 3) axis-angle zero pose

    if rh_pose is None:
        rh_pose, rh_orient = _zeros.clone(), _eye.clone()
    if lh_pose is None:
        lh_pose, lh_orient = _zeros.clone(), _eye.clone()

    return {
        "right_hand": {"hand_pose": rh_pose, "global_orient": rh_orient},
        "left_hand": {"hand_pose": lh_pose, "global_orient": lh_orient},
    }


def _read_teaser_frame_for_ehm(
    f,
    frame_num: int,
    n_shape: int = 300,
    n_exp: int = 50,
) -> dict | None:
    """Read TEASER FLAME params for one frame as an EHM ``flame_param_dict``.

    Returns:
        EHM ``flame_param_dict`` or ``None`` if no detection at this frame.
    """
    import torch

    f = select_teaser_group(f)
    if "successful_frames" in f:
        successful = np.asarray(f["successful_frames"][:])
        det_mask = successful == frame_num
        if not det_mask.any():
            return None
        idx = int(np.where(det_mask)[0][0])
    elif "frame_idx" in f:
        frame_idx_arr = np.asarray(f["frame_idx"][:])
        if frame_num >= len(frame_idx_arr):
            return None
        start_idx, count = frame_idx_arr[frame_num]
        if start_idx < 0 or count == 0:
            return None
        idx = int(start_idx)
    else:
        return None

    def _r(key: str, fallback: tuple) -> torch.Tensor:
        for candidate in (f"flame/{key}", key):
            if candidate in f:
                return torch.from_numpy(np.asarray(f[candidate][idx : idx + 1], dtype=np.float32))
        return torch.zeros(1, *fallback)

    shape_params = _r("shape", (n_shape,))
    expression_params = _r("expression", (n_exp,))
    # jaw_params must be (1, 3) flat for FLAME's full_pose cat (not unsqueezed).
    jaw_params = _r("jaw_pose", (3,))  # (1, 3)
    eyelid_params = _r("eyelid_params", (2,))
    pose_params = _r("pose_params", (3,))  # head rotation (at root level in H5)

    eye_pose = (
        torch.from_numpy(np.asarray(f["flame/eye_pose"][idx : idx + 1], dtype=np.float32))
        if "flame/eye_pose" in f
        else torch.zeros(1, 6)
    )

    if shape_params.shape[1] < n_shape:
        shape_params = torch.cat(
            [shape_params, torch.zeros(1, n_shape - shape_params.shape[1])], dim=1
        )

    return {
        "shape_params": shape_params,  # (1, n_shape)
        "expression_params": expression_params,  # (1, n_exp)
        "jaw_params": jaw_params,  # (1, 3)  — flat axis-angle
        "eye_pose_params": eye_pose,  # (1, 6)
        "eyelid_params": eyelid_params,  # (1, 2)
        "pose_params": pose_params,  # (1, 3)
    }


def _build_smplx_at_origin(
    nlf_h5_file,
    frame_num: int,
    center_at_pelvis: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Forward NLF SMPL-X and return mesh + joints.

    Args:
        center_at_pelvis: If True (default), subtract joints[0] from both
            verts and joints so the figure stands at the origin — useful for
            the standalone stitched-avatar render. Set to False to keep
            SMPL-X's native pose-dependent pelvis position (~(0, -0.34, 0)),
            which is what NLF's predicted ``trans`` is calibrated for —
            needed when re-projecting the body back onto the source video.

    Returns:
        ``(vertices, faces, joints)`` in body-local frame, or ``None`` if
        no detection.
    """
    import torch

    f = nlf_h5_file
    if "smplx" not in f:
        return None
    img_idx = f["img_idx"][:]
    mask = img_idx == frame_num
    if not mask.any():
        return None
    idx = int(np.where(mask)[0][0])

    # Stitched avatar uses NEUTRAL betas — keep the predicted POSE (joint
    # rotations) but ignore the predicted SHAPE so the body is the canonical
    # SMPL-X reference build, not whatever bulky/thin frame NLF inferred. This
    # keeps proportions consistent across frames and between meshes.
    betas_raw = np.asarray(f["smplx/betas"][idx : idx + 1], dtype=np.float32)
    params = {
        "global_orient": torch.tensor(f["smplx/global_orient"][idx : idx + 1].astype(np.float32)),
        "body_pose": torch.tensor(f["smplx/body_pose"][idx : idx + 1].astype(np.float32)),
        "left_hand_pose": torch.tensor(f["smplx/left_hand_pose"][idx : idx + 1].astype(np.float32)),
        "right_hand_pose": torch.tensor(
            f["smplx/right_hand_pose"][idx : idx + 1].astype(np.float32)
        ),
        "jaw_pose": torch.tensor(f["smplx/jaw_pose"][idx : idx + 1].astype(np.float32)),
        "betas": torch.zeros_like(torch.tensor(betas_raw)),
        "pose2rot": True,
    }
    if "smplx/leye_pose" in f:
        params["leye_pose"] = torch.tensor(f["smplx/leye_pose"][idx : idx + 1].astype(np.float32))
        params["reye_pose"] = torch.tensor(f["smplx/reye_pose"][idx : idx + 1].astype(np.float32))

    model = _get_smplx_model()
    with torch.no_grad():
        out = model(**params)
    verts = out.vertices[0].numpy()
    joints = out.joints[0].numpy()
    faces = model.faces.astype(np.int32)

    if center_at_pelvis:
        pelvis = joints[0].copy()
        return verts - pelvis, faces, joints - pelvis
    return verts, faces, joints


def _build_mano_hands_local(
    wilor_h5_file, frame_num: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Forward WiLoR MANO for each detection and return per-hand (verts, joints, faces, is_right).

    Vertices/joints are in MANO's local frame — wrist near origin, with global_orient
    already applied — so we can translate them onto SMPL-X wrist joints directly.
    """
    import torch

    f = wilor_h5_file
    if "mano" not in f:
        return []
    img_idx = f["img_idx"][:]
    mask = img_idx == frame_num
    if not mask.any():
        return []

    global_orient = f["mano/global_orient"][:][mask].astype(np.float32)
    hand_pose = f["mano/hand_pose"][:][mask].astype(np.float32)
    # Neutral hand shape — drop WiLoR's predicted betas (see _build_smplx_at_origin).
    n_dets = len(global_orient)
    neutral_betas = np.zeros((n_dets, f["mano/betas"].shape[-1]), dtype=np.float32)
    right_flags = f["right"][:][mask]

    results = []
    for i in range(n_dets):
        is_right = bool(right_flags[i])
        model = _get_mano_model(True)
        with torch.no_grad():
            out = model(
                global_orient=torch.tensor(global_orient[i : i + 1]),
                hand_pose=torch.tensor(hand_pose[i : i + 1]),
                betas=torch.tensor(neutral_betas[i : i + 1]),
                pose2rot=False,
            )
        verts = out.vertices[0].numpy().copy()
        joints = out.joints[0].numpy().copy()
        faces = model.faces.astype(np.int32)
        # Left hand is rendered as mirrored right-hand model
        if not is_right:
            verts[:, 0] *= -1
            joints[:, 0] *= -1
            # Flip winding so normals stay outward after the mirror
            faces = faces[:, [0, 2, 1]]
        results.append((verts, joints, faces, is_right))
    return results


def _build_flame_at_origin(
    teaser_h5_file, frame_num: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Forward TEASER FLAME and return vertices, faces, and 5 joint positions.

    Includes pose_params (head rotation) so the head is in its predicted
    orientation. Returns:
        ``(vertices, faces, joints)`` where ``joints`` is a ``(5, 3)`` array
        with FLAME's 5 joints (0=root, 1=head, 2=jaw, 3=L eye, 4=R eye) in
        the same (Y-down, Z-flipped) frame as the vertices.
    """
    f = select_teaser_group(teaser_h5_file)
    if "successful_frames" not in f:
        return None

    successful = f["successful_frames"][:]
    mask = successful == frame_num
    if not mask.any():
        return None
    idx = int(np.where(mask)[0][0])

    flame_params: dict[str, np.ndarray] = {}
    for key in ("expression", "jaw_pose", "eyelid_params"):
        full = f"flame/{key}"
        if full in f:
            flame_params[key] = f[full][idx : idx + 1].astype(np.float32)
    # Neutral face shape — drop TEASER's predicted identity (shape_params).
    # The expression, jaw, eyelid, and head pose are kept so the avatar still
    # reflects the subject's motion, just on a canonical FLAME identity.
    if "pose_params" in f:
        flame_params["pose_params"] = f["pose_params"][idx : idx + 1].astype(np.float32)

    try:
        proc = _get_flame_processor(device="cpu")
        result = proc.reconstruct_from_params(flame_params)
    except FileNotFoundError:
        return None
    verts = result["vertices"][0].cpu().numpy().copy()
    assert proc._flame is not None
    flame_model = proc._flame
    faces = flame_model.faces_tensor.cpu().numpy().astype(np.int32)

    # Recover the 5 FLAME joints (0=root/neck, 1=head, 2=jaw, 3=L eye, 4=R eye)
    # at their posed positions by re-applying J_regressor to the posed vertices.
    # These give us proper keypoints for downstream Umeyama alignment with
    # SMPL-X face joints (15=head, 22=jaw, 23=L eye, 24=R eye).
    j_regressor = flame_model.J_regressor.detach().cpu().numpy()  # (5, 5023)
    joints = j_regressor @ verts  # (5, 3) — posed canonical-shape joints

    # FLAME canonical is +Y up, +Z forward (face protrudes +Z). NLF SMPL-X and
    # WiLoR MANO come out in image-camera frame (+Y down, chest at -Z toward
    # the original camera). Convert FLAME to match by negating BOTH Y and Z —
    # i.e. a 180° rotation around the X axis, which keeps face winding intact.
    # After this conversion the downstream figure_pose (also a 180° X-rotation)
    # brings all three meshes back to a render frame with +Y up and the
    # face/chest pointing toward +Z where the virtual camera sits.
    verts[:, 1] *= -1
    verts[:, 2] *= -1
    joints[:, 1] *= -1
    joints[:, 2] *= -1
    return verts, faces, joints


def _assemble_avatar_meshes(
    nlf_h5: str | Path,
    frame_num: int,
    wilor_h5: str | Path | None,
    teaser_h5: str | Path | None,
    center_at_pelvis: bool,
):
    """Build body + Umeyama-aligned hands + aligned face for one frame.

    Shared core of :func:`render_stitched_avatar` and
    :func:`render_composite_aligned_frame`: forwards the SMPL-X body, masks the
    parts that WiLoR / FLAME replace, then rigidly fits each MANO hand and the
    FLAME face onto the corresponding SMPL-X joints.

    Args:
        center_at_pelvis: Passed through to :func:`_build_smplx_at_origin` —
            ``True`` centres the figure at the pelvis (standalone avatar),
            ``False`` keeps NLF's native frame (video overlay).

    Returns:
        ``(body_verts, body_faces, body_faces_masked, body_joints, hands, face_mesh)``
        where *hands* is a list of ``(verts, faces)`` and *face_mesh* is
        ``(verts, faces)`` or ``None``. Returns ``None`` if there is no SMPL-X
        detection for the frame.
    """
    with open_legacy_h5(nlf_h5) as f:
        smplx_result = _build_smplx_at_origin(f, frame_num, center_at_pelvis=center_at_pelvis)
    if smplx_result is None:
        return None
    body_verts, body_faces, body_joints = smplx_result

    # Decide which SMPL-X parts to mask out (they'll be replaced by WiLoR / FLAME).
    exclude_parts: list[str] = []
    if wilor_h5 is not None:
        exclude_parts.append("hands")
    if teaser_h5 is not None:
        exclude_parts.append("head")
    body_faces_masked = (
        _get_smplx_masked_faces(body_faces, exclude_parts) if exclude_parts else body_faces
    )

    # --- WiLoR hands — align by Umeyama on (wrist + 15 finger joints) ---
    # MANO joints 0..15 correspond directly to SMPL-X (wrist + 15 hand joints).
    # NLF's body_pose already places the arm + wrist correctly; this alignment
    # smoothly fits the WiLoR hand onto the SMPL-X arm while preserving the
    # WiLoR finger pose (the rigid transform doesn't deform fingers, only
    # repositions / rotates / scales the whole hand).
    hands: list[tuple[np.ndarray, np.ndarray]] = []
    if wilor_h5 is not None:
        with open_legacy_h5(wilor_h5) as f:
            mano_hands = _build_mano_hands_local(f, frame_num)
        for verts, joints, faces, is_right in mano_hands:
            smplx_hand_idx = [21] + list(range(40, 55)) if is_right else [20] + list(range(25, 40))
            s, R, t = _umeyama_align(joints[:16], body_joints[smplx_hand_idx])
            verts = (s * (verts @ R.T)) + t
            hands.append((verts, faces))

    # --- FLAME face — align by Umeyama on (head + jaw + 2 eyes) ---
    # FLAME joints 1..4 ↔ SMPL-X joints 15, 22, 23, 24. The FLAME root (joint 0)
    # is at the chin/throat in FLAME's frame and has no clean SMPL-X analog,
    # so we drop it from the correspondence.
    face_mesh: tuple[np.ndarray, np.ndarray] | None = None
    if teaser_h5 is not None:
        with open_legacy_h5(teaser_h5) as f:
            flame_result = _build_flame_at_origin(f, frame_num)
        if flame_result is not None:
            flame_verts, flame_faces, flame_joints = flame_result
            s, R, t = _umeyama_align(flame_joints[1:5], body_joints[[15, 22, 23, 24]])
            flame_verts = (s * (flame_verts @ R.T)) + t
            face_mesh = (flame_verts, flame_faces)

    return body_verts, body_faces, body_faces_masked, body_joints, hands, face_mesh


def _assemble_ehm_mesh(
    nlf_h5: str | Path,
    frame_num: int,
    wilor_h5: str | Path | None,
    teaser_h5: str | Path | None,
    center_at_pelvis: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Assemble a unified EHM whole-body mesh for one frame.

    The EHM module fuses SMPL-X body (NLF), MANO hands (WiLoR), and FLAME
    head (TEASER) via template vertex substitution before LBS — producing a
    single seamless mesh with the full SMPL-X triangle topology and no
    Umeyama stitching seams.

    Compared to :func:`_assemble_avatar_meshes`, the result is a single
    ``(verts, faces)`` pair instead of separate body / hands / face meshes,
    and the wrist / neck boundaries are inherently continuous.

    Args:
        nlf_h5: NLF (SMPL-X) H5. Required.
        frame_num: Zero-based frame index.
        wilor_h5: WiLoR H5. Optional — SMPL-X body hands used when ``None``.
        teaser_h5: TEASER H5. Optional — SMPL-X head used when ``None``.
        center_at_pelvis: Subtract pelvis (joint 0) so the figure sits at the
            origin (standalone avatar). ``False`` keeps NLF's native frame so
            the predicted ``trans`` places the mesh correctly over the image.

    Returns:
        ``(vertices, faces, joints, trans)`` where *trans* is the NLF camera
        translation ``(3,)`` for video overlay (zero vector when
        ``center_at_pelvis=True``), or ``None`` if no SMPL-X detection.
    """
    import torch

    with open_legacy_h5(nlf_h5) as f:
        nlf_result = _read_nlf_frame_for_ehm(f, frame_num)
    if nlf_result is None:
        return None
    body_params, trans = nlf_result

    mano_params: dict | None = None
    if wilor_h5 is not None:
        with open_legacy_h5(wilor_h5) as f:
            mano_params = _read_wilor_frame_for_ehm(f, frame_num)

    flame_params: dict | None = None
    if teaser_h5 is not None:
        with open_legacy_h5(teaser_h5) as f:
            flame_params = _read_teaser_frame_for_ehm(f, frame_num)

    hand_mode = "mano" if mano_params is not None else "smplx"
    ehm = _get_ehm_model(hand_mode=hand_mode)

    with torch.no_grad():
        pred = ehm(
            body_param_dict=body_params,
            flame_param_dict=flame_params,
            mano_param_dict=mano_params,
        )

    verts = pred["vertices"][0].cpu().numpy()  # (V, 3)
    joints = pred["joints"][0].cpu().numpy()  # (J, 3)  — SMPL-X joints + landmarks
    faces = ehm.faces  # (F, 3) int32 — full SMPL-X topology

    if center_at_pelvis:
        pelvis = joints[0].copy()
        verts = verts - pelvis
        joints = joints - pelvis
        trans = np.zeros(3, dtype=np.float32)

    return verts, faces, joints, trans


def render_stitched_avatar(
    frame_num: int,
    nlf_h5: str | Path,
    wilor_h5: str | Path | None = None,
    teaser_h5: str | Path | None = None,
    output_size: tuple[int, int] = (640, 720),
    bg_color: tuple[float, float, float, float] = (0.94, 0.94, 0.96, 1.0),
    body_color: tuple[float, float, float] = (0.75, 0.75, 0.85),
    hand_color: tuple[float, float, float] = (0.95, 0.85, 0.75),
    face_color: tuple[float, float, float] = (0.90, 0.80, 0.70),
    camera_distance: float = 2.2,
    camera_elevation: float = 0.05,
) -> np.ndarray:
    """Render SMPL-X body + WiLoR hands + FLAME face stitched into one 3D figure.

    Unlike :func:`render_composite_mesh_frame`, this does **not** overlay on the
    original video frame. The reconstructed 3D figure is rendered from a fixed
    front-facing virtual camera against a flat background — useful when the
    per-extractor camera alignment to the source video is unreliable (e.g.,
    when MediaPipe's face bbox jumps), or when you just want a clean view of
    the underlying 3D pose.

    Anchoring strategy
    ------------------
    The SMPL-X body provides the global pose and is centred at its pelvis
    joint. Its hand and head triangles are masked out so the more accurate
    WiLoR / FLAME meshes can take over.

    - **Hands** — MANO meshes are translated so that the MANO wrist joint
      sits at the corresponding SMPL-X wrist (joints 20 = left, 21 = right).
      WiLoR's own hand rotation is preserved (more accurate for fine finger
      motion than SMPL-X's hand pose).
    - **Face** — the FLAME mesh is translated so its canonical centre sits
      at the SMPL-X head joint (15). TEASER's predicted head rotation
      remains applied.

    The hands and face are positioned by translation only — no rigid
    alignment to the SMPL-X arm/neck orientations — so there may be a small
    visible "seam" where each extractor's frame disagrees with the body.

    Args:
        frame_num: Zero-based frame index.
        nlf_h5: Path to the NLF (SMPL-X) H5. **Required** — supplies the body.
        wilor_h5: Path to the WiLoR H5. Optional — without it, SMPL-X's own
            hands are rendered.
        teaser_h5: Path to the TEASER H5. Optional — without it, SMPL-X's own
            head is rendered.
        output_size: ``(width, height)`` of the rendered image.
        bg_color: RGBA background colour, 0–1 scale.
        body_color, hand_color, face_color: RGB mesh colours, 0–1 scale.
        camera_distance: Virtual camera distance from the figure, in metres.
        camera_elevation: Camera Y offset, in metres (small positive = look
            slightly down at the upper body).

    Returns:
        BGR ``(H, W, 3)`` uint8 image.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import pyrender
    import trimesh

    from vlt.visualization.mesh import _create_raymond_lights, has_mesh_deps

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'visual-language-toolkit[mesh-viz]'"
        )

    # --- 1. SMPL-X body + aligned WiLoR hands + aligned FLAME face ---
    assembled = _assemble_avatar_meshes(
        nlf_h5, frame_num, wilor_h5, teaser_h5, center_at_pelvis=True
    )
    if assembled is None:
        raise ValueError(f"No SMPL-X detection at frame {frame_num} in {nlf_h5}")
    body_verts, _body_faces, body_faces_masked, body_joints, hands, face_mesh = assembled

    # --- 4. Build scene ---
    out_w, out_h = output_size
    scene = pyrender.Scene(bg_color=list(bg_color), ambient_light=(0.45, 0.45, 0.45))

    # NLF outputs SMPL-X in image-camera frame: +Y is DOWN (head at negative Y
    # below pelvis), +Z forward. WiLoR and TEASER share that convention. To
    # match pyrender's OpenGL camera (+Y up, looking down -Z), rotate the figure
    # 180° around X — this flips Y (head goes up) and Z (so chest now points to
    # -Z, toward the camera placed at +Z).
    figure_pose = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    def _add(verts: np.ndarray, faces: np.ndarray, color: tuple[float, float, float]) -> None:
        if len(faces) == 0:
            return
        vc = np.tile(np.array([*color, 1.0]), (verts.shape[0], 1))
        m = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vc, process=False)
        m.apply_transform(figure_pose)
        scene.add(pyrender.Mesh.from_trimesh(m))

    _add(body_verts, body_faces_masked, body_color)
    for verts, faces in hands:
        _add(verts, faces, hand_color)
    if face_mesh is not None:
        _add(face_mesh[0], face_mesh[1], face_color)

    # --- 5. Camera & lights ---
    # Frame the upper body: aim a bit above the pelvis. After the 180° X
    # rotation the head sits at +Y (above pelvis at origin).
    head_y_after_flip = -float(body_joints[15][1])  # Y was negated by figure_pose
    look_at_y = head_y_after_flip * 0.5  # halfway up from pelvis to head
    camera_pos = np.array([0.0, look_at_y + camera_elevation, camera_distance])

    camera_pose = np.eye(4)
    camera_pose[:3, 3] = camera_pos

    # Use a perspective camera with a wide enough FOV to fit a torso+head shot.
    fov = np.radians(35.0)
    fy = 0.5 * out_h / np.tan(fov / 2.0)
    fx = fy  # square pixels
    camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=out_w / 2.0, cy=out_h / 2.0, zfar=1e4)
    scene.add(camera, pose=camera_pose)
    for node in _create_raymond_lights():
        scene.add_node(node)

    renderer = pyrender.OffscreenRenderer(
        viewport_width=out_w, viewport_height=out_h, point_size=1.0
    )
    # try/finally so the EGL/GL context is always released even if render() raises.
    try:
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    finally:
        renderer.delete()

    # RGBA float → BGR uint8
    rgb = color[:, :, :3]
    return rgb[:, :, ::-1].astype(np.uint8)


def render_composite_aligned_frame(
    video_path: str | Path,
    frame_num: int,
    nlf_h5: str | Path,
    wilor_h5: str | Path | None = None,
    teaser_h5: str | Path | None = None,
    fov: float = 60.0,
    body_color: tuple[float, float, float] = (0.75, 0.75, 0.85),
    hand_color: tuple[float, float, float] = (0.95, 0.85, 0.75),
    face_color: tuple[float, float, float] = (0.90, 0.80, 0.70),
    camera_distance: float = 2.2,
    camera_elevation: float = 0.05,
    opacity: float = 1.0,
) -> np.ndarray:
    """Overlay the stitched 3D figure on the source video frame.

    Uses NLF's predicted ``trans`` + ``fov`` as the single shared camera for
    all mesh layers.  WiLoR hands and FLAME face are first Umeyama-aligned onto
    the SMPL-X body joints so they sit at the correct body-relative position,
    then all three layers are composited sequentially via
    :func:`~vlt.visualization.mesh.render_smplx_body` (body → face → hands).

    Args:
        video_path: Source video.
        frame_num: Zero-based frame index.
        nlf_h5: NLF (SMPL-X) H5. Required.
        wilor_h5: WiLoR H5. Optional.
        teaser_h5: TEASER H5. Optional.
        fov: Field of view in degrees used to compute the focal length.
            When the NLF H5 stores a ``fov`` attribute (written by the
            extractor), that value is used instead and this parameter is
            ignored.
        body_color, hand_color, face_color: RGB mesh colours, 0–1 scale.
        camera_distance: Unused (kept for API compatibility).
        camera_elevation: Unused (kept for API compatibility).
        opacity: Unused (kept for API compatibility; layers are fully opaque).

    Returns:
        BGR ``(H, W, 3)`` uint8 array with the composite drawn on the frame.
    """
    import cv2

    from vlt.visualization.mesh import has_mesh_deps, render_smplx_body

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'visual-language-toolkit[mesh-viz]'"
        )

    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = _read_exact_frame(cap, frame_num)
        if not ok:
            raise ValueError(f"Could not read frame {frame_num} from {video_path}")
    finally:
        cap.release()
    h, w = frame.shape[:2]

    # Assemble Umeyama-aligned body + hands + face in NLF camera space.
    assembled = _assemble_avatar_meshes(
        nlf_h5, frame_num, wilor_h5, teaser_h5, center_at_pelvis=False
    )
    if assembled is None:
        logger.warning("No SMPL-X detection at frame %d; returning raw frame.", frame_num)
        return frame
    body_verts, _body_faces, body_faces_masked, _body_joints, hands, face_aligned = assembled

    # Read NLF's predicted camera translation and fov from H5.
    with open_legacy_h5(nlf_h5) as f:
        img_idx = f["img_idx"][:]
        idx = int(np.where(img_idx == frame_num)[0][0])
        nlf_cam_t = np.asarray(f["smplx/trans"][idx], dtype=np.float32)
        nlf_fov = float(f.attrs.get("fov", fov))

    focal_length = w / (2.0 * np.tan(np.radians(nlf_fov) / 2.0))

    # Layer 1: body (back).
    frame = render_smplx_body(
        frame,
        body_verts,
        body_faces_masked,
        nlf_cam_t,
        focal_length=focal_length,
        mesh_color=body_color,
    )
    # Layer 2: face (middle) — aligned FLAME verts are in NLF body convention.
    if face_aligned is not None:
        frame = render_smplx_body(
            frame,
            face_aligned[0],
            face_aligned[1],
            nlf_cam_t,
            focal_length=focal_length,
            mesh_color=face_color,
        )
    # Layer 3: hands (front).
    for verts, faces in hands:
        frame = render_smplx_body(
            frame,
            verts,
            faces,
            nlf_cam_t,
            focal_length=focal_length,
            mesh_color=hand_color,
        )

    return frame


# ---------------------------------------------------------------------------
# EHM-based render helpers
# ---------------------------------------------------------------------------


def _ehm_vertex_colors(
    n_verts: int,
    body_color: tuple[float, float, float],
    hand_color: tuple[float, float, float],
    face_color: tuple[float, float, float],
) -> np.ndarray:
    """Build a ``(n_verts, 4)`` RGBA colour array with per-region tinting.

    Body vertices default to *body_color*; hand and face regions are looked
    up from the most recently loaded EHM model in :data:`_EHM_MODEL_CACHE`.
    Falls back to uniform *body_color* if the model is not available.
    """
    vc = np.tile(np.array([*body_color, 1.0], dtype=np.float32), (n_verts, 1))
    ehm = _EHM_MODEL_CACHE.get("ehm_mano") or _EHM_MODEL_CACHE.get("ehm_smplx")
    if ehm is None:
        return vc
    try:
        smplx_mod = ehm.smplx
        face_idx = np.asarray(smplx_mod.smplx2flame_ind)
        vc[face_idx] = [*face_color, 1.0]
        for side in ("left_hand", "right_hand"):
            vc[np.asarray(smplx_mod.smplx2mano_ind[side])] = [*hand_color, 1.0]
    except (AttributeError, KeyError):
        pass
    return vc


def render_stitched_avatar_ehm(
    frame_num: int,
    nlf_h5: str | Path,
    wilor_h5: str | Path | None = None,
    teaser_h5: str | Path | None = None,
    output_size: tuple[int, int] = (640, 720),
    bg_color: tuple[float, float, float, float] = (0.94, 0.94, 0.96, 1.0),
    body_color: tuple[float, float, float] = (0.75, 0.75, 0.85),
    hand_color: tuple[float, float, float] = (0.95, 0.85, 0.75),
    face_color: tuple[float, float, float] = (0.90, 0.80, 0.70),
    camera_distance: float = 2.2,
    camera_elevation: float = 0.05,
) -> np.ndarray:
    """Render a unified EHM whole-body mesh as a standalone 3D figure.

    EHM counterpart of :func:`render_stitched_avatar`.  Rather than rigidly
    stitching three separate meshes together, the EHM module substitutes MANO
    hand vertices and FLAME head vertices directly into the SMPL-X template
    before LBS — yielding a single seamless mesh with no wrist or neck seams.

    Vertex colours are assigned per body region (body / hands / face) using
    the SMPL-X ↔ MANO / FLAME vertex index mappings from the EHM model.

    Args:
        frame_num: Zero-based frame index.
        nlf_h5: NLF (SMPL-X) H5. Required.
        wilor_h5: WiLoR H5. Optional — SMPL-X hands used when absent.
        teaser_h5: TEASER H5. Optional — SMPL-X head used when absent.
        output_size: ``(width, height)`` of the rendered image.
        bg_color: RGBA background colour, 0–1 scale.
        body_color, hand_color, face_color: Per-region RGB vertex colours.
        camera_distance: Virtual camera distance from the figure (metres).
        camera_elevation: Camera Y offset (metres).

    Returns:
        BGR ``(H, W, 3)`` uint8 image.

    Raises:
        ValueError: If no SMPL-X detection exists at *frame_num*.
        RuntimeError: If EHM asset directories are not configured.
        ImportError: If ``pyrender`` / ``trimesh`` are not installed.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import pyrender
    import trimesh

    from vlt.visualization.mesh import _create_raymond_lights, has_mesh_deps

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'visual-language-toolkit[mesh-viz]'"
        )

    assembled = _assemble_ehm_mesh(nlf_h5, frame_num, wilor_h5, teaser_h5, center_at_pelvis=True)
    if assembled is None:
        raise ValueError(f"No SMPL-X detection at frame {frame_num} in {nlf_h5}")
    verts, faces, joints, _trans = assembled

    vertex_colors = _ehm_vertex_colors(verts.shape[0], body_color, hand_color, face_color)

    out_w, out_h = output_size
    scene = pyrender.Scene(bg_color=list(bg_color), ambient_light=(0.45, 0.45, 0.45))

    # NLF / WiLoR / TEASER share +Y-down, +Z-forward image-camera convention.
    # Rotate 180° around X to match pyrender's +Y-up, -Z-forward OpenGL frame.
    figure_pose = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])
    m = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vertex_colors, process=False)
    m.apply_transform(figure_pose)
    scene.add(pyrender.Mesh.from_trimesh(m))

    # After the 180° X-flip, SMPL-X joint 15 (head) sits at +Y.
    head_y = -float(joints[15, 1]) if joints.shape[0] > 15 else 0.8
    look_at_y = head_y * 0.5  # frame halfway between pelvis and head
    camera_pos = np.array([0.0, look_at_y + camera_elevation, camera_distance])
    camera_pose = np.eye(4)
    camera_pose[:3, 3] = camera_pos

    fov = np.radians(35.0)
    fy = 0.5 * out_h / np.tan(fov / 2.0)
    camera = pyrender.IntrinsicsCamera(fx=fy, fy=fy, cx=out_w / 2.0, cy=out_h / 2.0, zfar=1e4)
    scene.add(camera, pose=camera_pose)
    for node in _create_raymond_lights():
        scene.add_node(node)

    renderer = pyrender.OffscreenRenderer(
        viewport_width=out_w, viewport_height=out_h, point_size=1.0
    )
    try:
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    finally:
        renderer.delete()

    rgb = color[:, :, :3]
    return rgb[:, :, ::-1].astype(np.uint8)


def render_composite_aligned_frame_ehm(
    frame_num: int,
    nlf_h5: str | Path,
    wilor_h5: str | Path | None = None,
    teaser_h5: str | Path | None = None,
    video_path: str | Path | None = None,
    fov: float = 60.0,
    body_color: tuple[float, float, float] = (0.75, 0.75, 0.85),
    hand_color: tuple[float, float, float] = (0.95, 0.85, 0.75),
    face_color: tuple[float, float, float] = (0.90, 0.80, 0.70),
    camera_distance: float = 2.2,
    camera_elevation: float = 0.05,
    opacity: float = 1.0,
    frames_path: str | Path | None = None,
) -> np.ndarray:
    """Overlay a unified EHM whole-body mesh on the source video frame.

    EHM counterpart of :func:`render_composite_aligned_frame`.  A single
    seamless mesh is projected onto the frame using NLF's predicted ``trans``
    and ``fov`` (read from the NLF H5 attrs when available).  Hand and face
    regions are coloured distinctly via per-vertex colours from
    :func:`_ehm_vertex_colors`.  The camera is placed at the origin (identity
    pose) so NLF's ``trans`` alone positions the mesh in image space — matching
    the projection used by :func:`~vlt.visualization.mesh.render_smplx_body`.

    Args:
        video_path: Source video file.  Either this or *frames_path* must be
            provided.
        frame_num: Zero-based frame index.
        nlf_h5: NLF (SMPL-X) H5. Required.
        wilor_h5: WiLoR H5. Optional.
        teaser_h5: TEASER H5. Optional.
        fov: Field of view in degrees.  Overridden by the ``fov`` attr stored
            in the NLF H5 when present.
        body_color, hand_color, face_color: Per-region RGB vertex colours.
        camera_distance: Unused (kept for API compatibility).
        camera_elevation: Unused (kept for API compatibility).
        opacity: Unused (kept for API compatibility; overlay is fully opaque).
        frames_path: Directory of image frames.  Used when *video_path* is
            ``None``; files are sorted and the entry at *frame_num* is loaded.

    Returns:
        BGR ``(H, W, 3)`` uint8 array with the composite drawn on the frame.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import cv2
    import pyrender
    import trimesh

    from vlt.visualization.mesh import _create_raymond_lights, has_mesh_deps

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'visual-language-toolkit[mesh-viz]'"
        )

    if video_path is not None:
        cap = cv2.VideoCapture(str(video_path))
        try:
            ok, frame = _read_exact_frame(cap, frame_num)
            if not ok:
                raise ValueError(f"Could not read frame {frame_num} from {video_path}")
        finally:
            cap.release()
    elif frames_path is not None:
        frame_files = sorted(os.listdir(str(frames_path)))
        if frame_num >= len(frame_files):
            raise ValueError(
                f"Frame index {frame_num} out of range — {len(frame_files)} files in {frames_path}"
            )
        frame = cv2.imread(str(Path(frames_path) / frame_files[frame_num]))
        if frame is None:
            raise ValueError(f"Could not read image {frame_files[frame_num]} from {frames_path}")
    else:
        raise ValueError("Either video_path or frames_path must be provided.")
    h, w = frame.shape[:2]

    assembled = _assemble_ehm_mesh(nlf_h5, frame_num, wilor_h5, teaser_h5, center_at_pelvis=False)
    if assembled is None:
        logger.warning("No SMPL-X detection at frame %d; returning raw frame.", frame_num)
        return frame
    verts, faces, _joints, trans = assembled

    vertex_colors = _ehm_vertex_colors(verts.shape[0], body_color, hand_color, face_color)

    # Read fov from NLF H5 attrs when available (written by the extractor).
    with open_legacy_h5(nlf_h5) as f:
        nlf_fov = float(f.attrs.get("fov", fov))
    focal_length = w / (2.0 * np.tan(np.radians(nlf_fov) / 2.0))

    scene = pyrender.Scene(bg_color=[0, 0, 0, 0.0], ambient_light=(0.3, 0.3, 0.3))
    figure_pose = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    m = trimesh.Trimesh(
        vertices=verts + trans, faces=faces, vertex_colors=vertex_colors, process=False
    )
    m.apply_transform(figure_pose)
    scene.add(pyrender.Mesh.from_trimesh(m))

    # Camera at origin — NLF's trans already places the mesh in image space.
    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length, cx=w / 2.0, cy=h / 2.0, zfar=1e12
    )
    scene.add(camera, pose=np.eye(4))
    for node in _create_raymond_lights():
        scene.add_node(node)

    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h, point_size=1.0)
    try:
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    finally:
        renderer.delete()

    color = color.astype(np.float32) / 255.0
    image_rgb = frame[:, :, ::-1].astype(np.float32) / 255.0
    valid_mask = color[:, :, 3:4]
    out_rgb = color[:, :, :3] * valid_mask + (1 - valid_mask) * image_rgb
    return (out_rgb[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)
