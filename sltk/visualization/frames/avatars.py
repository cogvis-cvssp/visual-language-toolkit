"""Stitched 3D avatar rendering from SMPL-X + WiLoR + FLAME.

Reconstructs a single 3D figure (body + hands + face) by Umeyama-aligning the
per-extractor hand and face meshes onto the SMPL-X body joints, then renders it
either against a flat background (:func:`render_stitched_avatar`) or composited
onto the source video frame (:func:`render_composite_aligned_frame`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from sltk.visualization.frames._common import _read_exact_frame, _umeyama_align, logger

# ``_get_flame_processor`` / ``_get_mano_model`` are re-imported here (and used by
# the avatar builders) so the package's public surface — which exposed these from
# the old single module — is preserved when imported via ``avatars``.
from sltk.visualization.frames.mesh3d import (  # noqa: F401
    _get_flame_processor,
    _get_mano_model,
    _get_smplx_masked_faces,
    _get_smplx_model,
)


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
    f = teaser_h5_file
    # Locate this frame's detection row via the per-detection frame index.
    # Canonical files (served through ``open_legacy_h5``) expose
    # ``successful_frames`` / ``img_idx`` but NOT the older ``frame_idx`` table,
    # so prefer those and do not require ``frame_idx`` — requiring it silently
    # dropped every face once TEASER moved to the canonical schema.
    if "successful_frames" in f:
        index = f["successful_frames"][:]
    elif "img_idx" in f:
        index = f["img_idx"][:]
    else:
        return None
    mask = index == frame_num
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
    from sltk.io.detections import open_legacy_h5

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
    WiLoR / FLAME meshes can take over. Each replacement mesh is then fitted
    onto the body's own joints with a closed-form Umeyama similarity transform
    (scale + rotation + translation), so it lands on the SMPL-X arm/neck
    regardless of the per-extractor camera:

    - **Hands** — each MANO hand is aligned by its wrist + 15 finger joints
      onto the matching SMPL-X joints (left = 20 + 25..39, right = 21 + 40..54).
      The rigid+scale fit repositions the whole hand without deforming
      fingers, so WiLoR's fine finger pose is preserved.
    - **Face** — the FLAME mesh is aligned by its head/jaw/eye joints onto
      SMPL-X joints 15, 22, 23, 24. TEASER's predicted head rotation and
      expression remain applied.

    Because every part is anchored on shared SMPL-X joints (not each
    extractor's independent camera), the hands and face stay attached to the
    body — see :func:`render_composite_mesh_frame` for the alternative where
    each mesh keeps its own camera and can drift.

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

    from sltk.visualization.mesh import _create_raymond_lights, has_mesh_deps

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'signlangtk[mesh-viz]'"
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
) -> np.ndarray:
    """Overlay the stitched 3D figure on the source video frame.

    This is the video-overlay counterpart of :func:`render_stitched_avatar`.
    The whole composite is anchored on NLF's SMPL-X body (positioned in the
    image via NLF's predicted ``trans``); WiLoR hands and FLAME face are
    fitted onto the body's hand and face joints using Umeyama similarity
    alignment. Unlike :func:`render_composite_mesh_frame`, no separate
    per-extractor ``cam_t`` is used — so the hands and face stay attached
    to wherever NLF placed the body, instead of drifting off whenever
    WiLoR or TEASER's own camera calibration disagrees.

    Args:
        video_path: Source video.
        frame_num: Zero-based frame index.
        nlf_h5: NLF (SMPL-X) H5. Required.
        wilor_h5: WiLoR H5. Optional.
        teaser_h5: TEASER H5. Optional.
        fov: Field of view in degrees (matches the existing composite path).
        body_color, hand_color, face_color: RGB mesh colours, 0–1 scale.

    Returns:
        BGR ``(H, W, 3)`` uint8 array with the composite drawn on the frame.
    """
    if "PYOPENGL_PLATFORM" not in os.environ:
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    import cv2
    import pyrender
    import trimesh

    from sltk.io.detections import open_legacy_h5
    from sltk.visualization.mesh import _create_raymond_lights, has_mesh_deps

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'signlangtk[mesh-viz]'"
        )

    # --- Read frame (frame-accurate; guards against codec seek snapping) ---
    cap = cv2.VideoCapture(str(video_path))
    try:
        ok, frame = _read_exact_frame(cap, frame_num)
        if not ok:
            raise ValueError(f"Could not read frame {frame_num} from {video_path}")
    finally:
        cap.release()
    h, w = frame.shape[:2]

    # --- SMPL-X body (native pose-dependent frame — pelvis NOT centred so
    # NLF's ``trans`` adds to the right place over the source image) + aligned
    # WiLoR hands + aligned FLAME face. ---
    assembled = _assemble_avatar_meshes(
        nlf_h5, frame_num, wilor_h5, teaser_h5, center_at_pelvis=False
    )
    if assembled is None:
        logger.warning("No SMPL-X detection at frame %d; returning raw frame.", frame_num)
        return frame
    body_verts, _body_faces, body_faces_masked, _body_joints, hands, face_aligned = assembled

    # NLF's predicted body translation in image-camera space.
    with open_legacy_h5(nlf_h5) as f:
        img_idx = f["img_idx"][:]
        idx = int(np.where(img_idx == frame_num)[0][0])
        trans = np.asarray(f["smplx/trans"][idx], dtype=np.float32)  # (3,)

    # --- Render with NLF camera + standard 180°X overlay rotation ---
    focal_length = w / (2.0 * np.tan(np.radians(fov) / 2.0))
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0.0], ambient_light=(0.3, 0.3, 0.3))
    figure_pose = trimesh.transformations.rotation_matrix(np.radians(180), [1, 0, 0])

    def _add(verts: np.ndarray, faces: np.ndarray, color: tuple[float, float, float]) -> None:
        if len(faces) == 0:
            return
        vc = np.tile(np.array([*color, 1.0]), (verts.shape[0], 1))
        # SMPL-X verts are kept in their native (non-pelvis-centred) frame, so
        # NLF's predicted ``trans`` lands them correctly in image-camera space.
        # The figure_pose then flips them into pyrender's convention.
        m = trimesh.Trimesh(vertices=verts + trans, faces=faces, vertex_colors=vc, process=False)
        m.apply_transform(figure_pose)
        scene.add(pyrender.Mesh.from_trimesh(m))

    _add(body_verts, body_faces_masked, body_color)
    for verts, faces in hands:
        _add(verts, faces, hand_color)
    if face_aligned is not None:
        _add(face_aligned[0], face_aligned[1], face_color)

    camera = pyrender.IntrinsicsCamera(
        fx=focal_length, fy=focal_length, cx=w / 2.0, cy=h / 2.0, zfar=1e12
    )
    scene.add(camera, pose=np.eye(4))
    for node in _create_raymond_lights():
        scene.add_node(node)

    renderer = pyrender.OffscreenRenderer(viewport_width=w, viewport_height=h, point_size=1.0)
    # try/finally so the EGL/GL context is always released even if render() raises.
    try:
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    finally:
        renderer.delete()
    color = color.astype(np.float32) / 255.0
    image_rgb = frame[:, :, ::-1].astype(np.float32) / 255.0
    mask = color[:, :, 3:4]
    out_rgb = color[:, :, :3] * mask + (1 - mask) * image_rgb
    return (out_rgb[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)
