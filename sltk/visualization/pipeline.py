"""Video overlay generation pipeline.

Reads original video frames, draws skeleton overlays from H5 data,
and writes a composited MP4 at the same resolution/fps.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

# Register hdf5plugin filters (LZ4 etc.) and pin HDF5_PLUGIN_PATH to its
# directory so HDF5 never falls back to the compiled-in default
# /usr/local/lib/plugin (absent on most conda/venv setups).
# hdf5plugin is a base dependency of signlangtk; this import should always
# succeed in a correctly installed environment.
try:
    import hdf5plugin

    if "HDF5_PLUGIN_PATH" not in os.environ:
        _plugin_path = getattr(hdf5plugin, "PLUGIN_PATH", "")
        if _plugin_path:
            os.environ["HDF5_PLUGIN_PATH"] = _plugin_path
except ImportError:
    pass

logger = logging.getLogger(__name__)


def generate_overlay_video(
    video_path: Path,
    h5_path: Path,
    output_path: Path,
    viz_type: str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    """Generate a skeleton overlay video from pose H5 data.

    Args:
        video_path: Path to the original video file.
        h5_path: Path to H5 file containing pose detections.
        output_path: Where to write the overlay MP4.
        viz_type: One of "mediapipe", "wilor", "nlf", "teaser", "rtmpose",
            "smplfx". ``smplfx`` renders the fitted SMPL-X mesh (falling back
            to a 2-D joint overlay when mesh dependencies are unavailable).
        progress_callback: Called with (current_frame, total_frames) during processing.

    Returns:
        Path to the generated overlay video.

    Raises:
        FileNotFoundError: If video or H5 file doesn't exist.
        ValueError: If viz_type is not recognized.
    """
    import cv2
    import h5py

    video_path = Path(video_path)
    h5_path = Path(h5_path)
    output_path = Path(output_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")
    if viz_type not in ("mediapipe", "wilor", "nlf", "teaser", "rtmpose", "smplfx"):
        raise ValueError(
            f"Unknown viz_type: {viz_type!r}. "
            f"Expected 'mediapipe', 'wilor', 'nlf', 'teaser', 'rtmpose', or 'smplfx'."
        )

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Prepare output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create video writer for: {output_path}")

    try:
        with h5py.File(h5_path, "r") as f:
            frame_idx = f["frame_idx"][:] if "frame_idx" in f else None

            if viz_type == "mediapipe":
                _render_mediapipe(cap, writer, f, frame_idx, total_frames, progress_callback)
            elif viz_type == "wilor":
                _render_wilor(cap, writer, f, frame_idx, total_frames, progress_callback)
            elif viz_type == "nlf":
                _render_nlf(cap, writer, f, frame_idx, total_frames, progress_callback)
            elif viz_type == "teaser":
                _render_teaser(cap, writer, f, frame_idx, total_frames, progress_callback)
            elif viz_type == "rtmpose":
                _render_rtmpose(cap, writer, f, total_frames, progress_callback)
            elif viz_type == "smplfx":
                _render_smplfx(cap, writer, f, total_frames, progress_callback)
    finally:
        cap.release()
        writer.release()

    # Re-encode to H.264 for browser compatibility if ffmpeg is available
    _reencode_h264(output_path)

    logger.info("Overlay video written to %s (%d frames)", output_path, total_frames)
    return output_path


def _render_mediapipe(
    cap,
    writer,
    f,
    frame_idx: np.ndarray | None,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Render MediaPipe skeleton overlay."""
    from sltk.io.h5 import get_frame_detections
    from sltk.visualization.skeleton import draw_mediapipe_skeleton

    poses = f["poses"][:] if "poses" in f else None
    confidence = f["confidence"][:] if "confidence" in f else None
    left_hand = f["left_hand"][:] if "left_hand" in f else None
    right_hand = f["right_hand"][:] if "right_hand" in f else None

    if poses is None:
        logger.warning("No 'poses' dataset found in H5 file")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    # Detect dense vs sparse format
    is_sparse = (
        frame_idx is not None and len(poses) < total_frames and len(frame_idx) >= total_frames
    )

    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            print(f"Warning: video ended early at frame {frame_num}/{total_frames}")
            break

        if is_sparse:
            assert frame_idx is not None
            start, end = get_frame_detections(f, frame_num, frame_idx)
            if start >= 0 and start < len(poses):
                for det_i in range(start, min(end, len(poses))):
                    kpts = poses[det_i]
                    conf = (
                        confidence[det_i]
                        if confidence is not None and det_i < len(confidence)
                        else None
                    )
                    lh = (
                        left_hand[det_i]
                        if left_hand is not None and det_i < len(left_hand)
                        else None
                    )
                    rh = (
                        right_hand[det_i]
                        if right_hand is not None and det_i < len(right_hand)
                        else None
                    )
                    draw_mediapipe_skeleton(frame, kpts, conf, lh, rh)
        elif frame_num < len(poses):
            kpts = poses[frame_num]
            conf = (
                confidence[frame_num]
                if confidence is not None and frame_num < len(confidence)
                else None
            )
            lh = (
                left_hand[frame_num]
                if left_hand is not None and frame_num < len(left_hand)
                else None
            )
            rh = (
                right_hand[frame_num]
                if right_hand is not None and frame_num < len(right_hand)
                else None
            )
            draw_mediapipe_skeleton(frame, kpts, conf, lh, rh)

        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _wilor_ndc_to_pixels(
    kpts_ndc: np.ndarray,
    bboxes: np.ndarray,
    rescale_factor: float,
    bbox_shape,
    is_right: np.ndarray | None = None,
    cam: np.ndarray | None = None,
) -> np.ndarray:
    """Unproject WiLoR v1.x NDC keypoints to absolute pixel coordinates.

    Older WiLoR extractors stored kpts_2d as the raw perspective-projection
    output using the non-negated camera translation (pred_cam_t_orig path).
    For left hands the input crop was horizontally flipped, so the stored NDC
    has a large positive x-offset equal to 2 * ndc_center = cam_tx * cam_s.

    Correct formula (derived from vitdet_gpu affine-grid inversion):
        right hand:  pixel_x = ndc_x                        * box_size + cx
        left hand:   pixel_x = (ndc_x - cam_tx * cam_s)     * box_size + cx
        both hands:  pixel_y = ndc_y                        * box_size + cy

    The box_size / box_center computation mirrors vitdet_gpu._compute_bbox_geometry.
    When cam is not available (older files lacking the cam dataset), falls back
    to the naive x-flip (less accurate but still usable).
    """
    w = bboxes[:, 2] - bboxes[:, 0]
    h = bboxes[:, 3] - bboxes[:, 1]
    cx = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
    cy = (bboxes[:, 1] + bboxes[:, 3]) * 0.5

    sw = rescale_factor * w
    sh = rescale_factor * h

    if bbox_shape is not None:
        target_ratio = float(bbox_shape[0]) / float(bbox_shape[1])
        ratio = sw / (sh + 1e-8)
        needs_w = ratio < target_ratio
        sw_adj = np.where(needs_w, sh * target_ratio, sw)
        sh_adj = np.where(~needs_w, sw / target_ratio, sh)
        box_size = np.maximum(sw_adj, sh_adj)
    else:
        box_size = np.maximum(sw, sh)

    kpts_x = kpts_ndc[:, :, 0].copy()

    if cam is not None and is_right is not None:
        # cam[:, 0] = s (scale/depth proxy), cam[:, 1] = tx (x-translation in model space)
        # correction = cam_tx * cam_s ≈ 2 * ndc_center_x (the x-offset baked into stored NDC)
        correction = (cam[:, 1] * cam[:, 0]).astype(np.float32)  # (N,)
        left_mask = ~is_right.astype(bool)
        kpts_x[left_mask] -= correction[left_mask, None]
    elif is_right is not None:
        # Fallback when cam not available: simple x-flip (less accurate)
        x_sign = np.where(is_right.astype(bool), 1.0, -1.0).astype(np.float32)
        kpts_x *= x_sign[:, None]

    kpts_px = kpts_ndc.copy()
    kpts_px[:, :, 0] = kpts_x * box_size[:, None] + cx[:, None]
    kpts_px[:, :, 1] = kpts_ndc[:, :, 1] * box_size[:, None] + cy[:, None]

    # The model always processes hands as right hands (left-hand crops are
    # horizontally flipped before inference).  After converting NDC → pixels
    # the joint positions are still in mirrored-right-hand chirality relative
    # to the crop center.  Reflect left-hand x about cx to restore the correct
    # left-hand joint layout.
    if is_right is not None:
        left_mask = ~is_right.astype(bool)
        kpts_px[left_mask, :, 0] = 2.0 * cx[left_mask, None] - kpts_px[left_mask, :, 0]

    return kpts_px


def _render_wilor(
    cap,
    writer,
    f,
    frame_idx: np.ndarray | None,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Render WiLoR hand overlay.

    Supports three H5 storage formats:
    - Canonical (schema_version >= 2): dense ``keypoints_2d (T, D, 21, 2)``,
      ``handedness (T, D)``, ``valid (T, D)``.
    - Sparse: ``frame_idx (T, 2)`` with ``[start_idx, count]`` per frame.
    - Flat: ``img_idx (N,)`` with per-detection absolute frame number.
    """
    from sltk.visualization.skeleton import draw_wilor_hands

    # ── Canonical dense schema (schema_version >= 2) ──────────────────────
    if float(f.attrs.get("schema_version", 0)) >= 2:
        kpts_2d = f["keypoints_2d"][:] if "keypoints_2d" in f else None
        handedness = f["handedness"][:] if "handedness" in f else None
        valid = f["valid"][:] if "valid" in f else None

        if kpts_2d is None:
            logger.warning("No 'keypoints_2d' in canonical WiLoR H5 file")
            _copy_video(cap, writer, total_frames, progress_callback)
            return

        for frame_num in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num < len(kpts_2d):
                frame_valid = (
                    valid[frame_num].astype(bool)
                    if valid is not None
                    else np.ones(kpts_2d.shape[1], dtype=bool)
                )
                det_kpts = kpts_2d[frame_num][frame_valid].astype(np.float32)
                if len(det_kpts) > 0:
                    det_right = None
                    if handedness is not None:
                        det_right = handedness[frame_num][frame_valid] == 1
                    draw_wilor_hands(frame, det_kpts, det_right)

            writer.write(frame)
            if progress_callback:
                progress_callback(frame_num + 1, total_frames)
        return

    # ── Legacy sparse / flat schema ───────────────────────────────────────
    kpts_2d = f["kpts_2d"][:] if "kpts_2d" in f else None
    right_flags = f["right"][:] if "right" in f else None

    if kpts_2d is None:
        logger.warning("No 'kpts_2d' in H5 file for WiLoR")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    # Older extractors stored kpts_2d in crop-relative NDC space (values
    # roughly in [-1, 1]) instead of absolute pixel coordinates.  Detect by
    # range and unproject to pixels using the stored bboxes if needed.
    bboxes_arr = f["bboxes"][:].astype(np.float32) if "bboxes" in f else None
    kpts_are_ndc = bboxes_arr is not None and float(np.abs(kpts_2d).max()) < 5.0
    cam_arr = None
    if kpts_are_ndc:
        rescale_factor = float(f.attrs.get("rescale_factor", 2.0))
        bbox_shape = f.attrs.get("bbox_shape", None)
        cam_arr = f["cam"][:].astype(np.float32) if "cam" in f else None

    use_sparse = frame_idx is not None
    img_idx = f["img_idx"][:] if (not use_sparse and "img_idx" in f) else None

    if not use_sparse and img_idx is None:
        logger.warning("No 'frame_idx' or 'img_idx' in H5 file for WiLoR")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    if use_sparse:
        from sltk.io.h5 import get_frame_detections

    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if use_sparse:
            assert frame_idx is not None
            start, end = get_frame_detections(f, frame_num, frame_idx)
        else:
            mask = np.nonzero(np.asarray(img_idx == frame_num))[0]
            if len(mask) > 0:
                start, end = int(mask[0]), int(mask[-1]) + 1
            else:
                start, end = -1, -1

        if start >= 0:
            det_kpts = np.array(kpts_2d[start:end], dtype=np.float32)
            det_right = right_flags[start:end] if right_flags is not None else None
            if kpts_are_ndc and bboxes_arr is not None:
                det_kpts = _wilor_ndc_to_pixels(
                    det_kpts,
                    bboxes_arr[start:end],
                    rescale_factor,
                    bbox_shape,
                    is_right=det_right,
                    cam=cam_arr[start:end] if cam_arr is not None else None,
                )
            draw_wilor_hands(frame, det_kpts, det_right)

        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _render_nlf(
    cap,
    writer,
    f,
    frame_idx: np.ndarray | None,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Render NLF/SMPL-X body overlay.

    Supports two H5 storage formats:
    - Canonical (schema_version >= 2): dense ``keypoints_2d (T, D, 55, 2)``,
      ``valid (T, D)``.
    - Legacy sparse/flat: ``joints2d (N, 55, 2)`` with ``frame_idx`` or ``img_idx``.
    """
    from sltk.visualization.skeleton import draw_nlf_body

    # ── Canonical dense schema (schema_version >= 2) ──────────────────────
    if float(f.attrs.get("schema_version", 0)) >= 2:
        kpts_2d = f["keypoints_2d"][:] if "keypoints_2d" in f else None
        valid = f["valid"][:] if "valid" in f else None

        if kpts_2d is None:
            logger.warning("No 'keypoints_2d' in canonical NLF H5 file")
            _copy_video(cap, writer, total_frames, progress_callback)
            return

        for frame_num in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num < len(kpts_2d):
                frame_valid = (
                    valid[frame_num].astype(bool)
                    if valid is not None
                    else np.ones(kpts_2d.shape[1], dtype=bool)
                )
                det_joints = kpts_2d[frame_num][frame_valid].astype(np.float32)
                if len(det_joints) > 0:
                    draw_nlf_body(frame, det_joints)

            writer.write(frame)
            if progress_callback:
                progress_callback(frame_num + 1, total_frames)
        return

    # ── Legacy sparse / flat schema ───────────────────────────────────────
    joints2d = f["joints2d"][:] if "joints2d" in f else None

    if joints2d is None:
        logger.warning("No 'joints2d' or 'keypoints_2d' in H5 file for NLF")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    use_sparse = frame_idx is not None
    img_idx = f["img_idx"][:] if (not use_sparse and "img_idx" in f) else None

    if not use_sparse and img_idx is None:
        logger.warning("No 'frame_idx' or 'img_idx' in H5 file for NLF")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    if use_sparse:
        from sltk.io.h5 import get_frame_detections

    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if use_sparse:
            assert frame_idx is not None
            start, end = get_frame_detections(f, frame_num, frame_idx)
        else:
            mask = np.nonzero(np.asarray(img_idx == frame_num))[0]
            if len(mask) > 0:
                start, end = int(mask[0]), int(mask[-1]) + 1
            else:
                start, end = -1, -1

        if start >= 0:
            det_joints = joints2d[start:end]  # (N, 55, 2)
            draw_nlf_body(frame, det_joints)

        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _render_teaser(
    cap,
    writer,
    f,
    frame_idx: np.ndarray | None,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Render TEASER face detection + FLAME parameter overlay.

    H5 layout expected:
    - ``boxes (M, 4)`` xyxy bounding boxes
    - ``boxes_scores (M,)`` detection confidences
    - ``flame/jaw_pose (M, 3)``
    - ``flame/expression (M, 50)``
    - ``flame/eyelid_params (M, 2)``
    - ``frame_idx (T, 2)`` sparse index
    """
    from sltk.visualization.skeleton import draw_teaser_face, draw_teaser_landmarks

    boxes = f["boxes"][:] if "boxes" in f else None
    scores = f["boxes_scores"][:] if "boxes_scores" in f else None

    # FLAME params (in group)
    jaw_pose = f["flame/jaw_pose"][:] if "flame/jaw_pose" in f else None
    expression = f["flame/expression"][:] if "flame/expression" in f else None
    eyelid = f["flame/eyelid_params"][:] if "flame/eyelid_params" in f else None

    # Optional FLAME landmarks (computed by FLAMEProcessor)
    landmarks_2d = f["landmarks_2d"][:] if "landmarks_2d" in f else None

    if boxes is None:
        logger.warning("No 'boxes' dataset in H5 file for TEASER")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    use_sparse = frame_idx is not None
    if use_sparse:
        from sltk.io.h5 import get_frame_detections

    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if use_sparse:
            assert frame_idx is not None
            start, end = get_frame_detections(f, frame_num, frame_idx)
        else:
            start, end = -1, -1

        if start >= 0:
            det_boxes = np.array(boxes[start:end], dtype=np.float32)
            det_scores = (
                np.array(scores[start:end], dtype=np.float32) if scores is not None else None
            )
            det_jaw = (
                np.array(jaw_pose[start:end], dtype=np.float32) if jaw_pose is not None else None
            )
            det_expr = (
                np.array(expression[start:end], dtype=np.float32)
                if expression is not None
                else None
            )
            det_eyelid = (
                np.array(eyelid[start:end], dtype=np.float32) if eyelid is not None else None
            )
            draw_teaser_face(frame, det_boxes, det_scores, det_jaw, det_expr, det_eyelid)
            if landmarks_2d is not None:
                det_lmk = np.array(landmarks_2d[start:end], dtype=np.float32)
                draw_teaser_landmarks(frame, det_lmk)

        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _render_rtmpose(
    cap,
    writer,
    f,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Render RTMPose whole-body skeleton overlay.

    RTMPose H5 stores dense aligned arrays (filtered mode):
    ``keypoints (T, N, 133, 3)`` where N = number of people.
    """
    from sltk.visualization.skeleton import draw_rtmpose_wholebody

    keypoints = f["keypoints"][:] if "keypoints" in f else None

    if keypoints is None:
        logger.warning("No 'keypoints' dataset in H5 file for RTMPose")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num < len(keypoints):
            frame_kpts = np.array(keypoints[frame_num], dtype=np.float32)
            # Filter out all-NaN persons
            valid = ~np.isnan(frame_kpts[:, :, 0]).all(axis=1)
            if valid.any():
                draw_rtmpose_wholebody(frame, frame_kpts[valid])

        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _smplfx_focal_length(f, width: int) -> float:
    """Resolve the render focal length for an SMPLFX H5.

    Prefers the optimised intrinsics stored under ``camera/K``; otherwise
    derives it from the ``fov`` attribute (defaulting to 60°).
    """
    if "camera/K" in f:
        return float(f["camera/K"][0, 0])
    fov = float(f.attrs.get("fov", 60.0))
    return (width / 2.0) / np.tan(np.radians(fov) / 2.0)


def _smplfx_forward_all(f):
    """Run one batched SMPL-X forward pass over every frame in an SMPLFX H5.

    Reads the optimised parameters stored under ``params/smplx/*`` and returns
    ``(all_vertices (T, V, 3), faces (F, 3))`` with the stored ``transl`` already
    baked into the vertices.  Raises if no SMPL-X pose params are present.
    """
    import torch

    from sltk.extraction import SMPLFXFitter
    from sltk.extraction.smplfx_deps.utils_smplx import getSMPLXOut

    def _all(key: str):
        ds = f.get(f"params/smplx/{key}")
        if ds is None:
            return None
        arr = np.asarray(ds[:], dtype=np.float32)  # (T, 1, ...)
        if arr.ndim >= 2 and arr.shape[1] == 1:
            arr = arr[:, 0]  # drop the singleton detection axis -> (T, ...)
        return torch.from_numpy(arr)

    smplx_params: dict = {}
    # Shape params are constant across the sequence — keep a single (1, ...) row.
    for key in ("betas", "shape"):
        v = _all(key)
        if v is not None:
            smplx_params[key] = v[:1]
    # Everything else varies per frame.
    for key in (
        "expression",
        "body_pose",
        "global_orient",
        "transl",
        "jaw_pose",
        "left_hand_pose",
        "right_hand_pose",
        "leye_pose",
        "reye_pose",
        "eyelid_params",
    ):
        v = _all(key)
        if v is not None:
            smplx_params[key] = v

    if "body_pose" not in smplx_params and "global_orient" not in smplx_params:
        raise ValueError("SMPLFX H5 has no SMPL-X params under 'params/smplx/'")

    fitter = SMPLFXFitter()
    smplx_kwargs = fitter._build_smplx_kwargs_from_params(smplx_params)
    with torch.no_grad():
        out, model = getSMPLXOut(
            smplx_kwargs,
            fitter.config.device,
            smplx_params,
            BS=64,
            run_with_verts=True,
        )
    all_verts = out["vertices"].cpu().numpy()  # (T, V, 3) — transl already applied

    # Move the vertices into the camera frame with the optimised extrinsics. The
    # fit pins global_orient (x=0, z=pi) and parks the real root tilt in
    # camera/RTs (see smplfx_fitting root-tilt-to-camera), so without applying RT
    # the overlaid mesh is rotated wrong (e.g. missing a ~37 deg in-plane roll)
    # and will not align with the video. Mirrors reference renderFromSMPLXParams.
    rts = f.get("camera/RTs")
    if rts is not None:
        from sltk.extraction.smplfx_deps.vision3d import rigidTransformRT

        rt = np.asarray(rts[:], dtype=np.float32)  # (T, 3, 4) or (1, 3, 4)
        if rt.ndim == 2:
            rt = rt[None]
        if rt.shape[0] == 1 and all_verts.shape[0] > 1:
            rt = np.broadcast_to(rt, (all_verts.shape[0], 3, 4))
        all_verts = rigidTransformRT(
            torch.from_numpy(all_verts), torch.from_numpy(rt.copy())
        ).numpy()

    faces = getattr(model, "faces_original", model.faces)
    return all_verts, faces


def _render_smplfx(
    cap,
    writer,
    f,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Render an SMPLFX overlay.

    Reconstructs the fitted SMPL-X body mesh from the parameters stored in the
    canonical schema-2 H5 and composites it onto each frame.  A single batched
    forward pass produces every frame's vertices, and one offscreen renderer is
    reused across all frames.  When mesh dependencies are unavailable (or mesh
    reconstruction fails) it falls back to a fast 2-D joint overlay drawn from
    the stored ``keypoints_3d``.
    """
    import cv2

    from sltk.visualization.mesh import has_mesh_deps

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    focal_length = _smplfx_focal_length(f, width)

    # Try to build all mesh vertices up front (before consuming any frames) so a
    # failure can cleanly fall back to the 2-D path with the video untouched.
    all_verts = faces = None
    if has_mesh_deps():
        try:
            all_verts, faces = _smplfx_forward_all(f)
        except Exception as exc:
            logger.warning(
                "SMPLFX mesh reconstruction failed (%s); using 2-D joint overlay", exc
            )

    if all_verts is not None:
        _render_smplfx_mesh(
            cap, writer, all_verts, faces, focal_length, total_frames, progress_callback
        )
    else:
        _render_smplfx_joints(cap, writer, f, focal_length, total_frames, progress_callback)


def _render_smplfx_mesh(
    cap,
    writer,
    all_verts: np.ndarray,
    faces: np.ndarray,
    focal_length: float,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Composite the pre-computed SMPL-X mesh onto each frame with one renderer."""
    import cv2

    from sltk.visualization.mesh import make_offscreen_renderer, render_smplx_body

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # getSMPLXOut bakes smplx/transl into the vertices, so no extra translation.
    cam_t = np.zeros(3, dtype=np.float32)

    renderer = make_offscreen_renderer(width, height)
    try:
        for frame_num in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if frame_num < len(all_verts):
                frame = render_smplx_body(
                    frame,
                    all_verts[frame_num],
                    faces,
                    cam_t,
                    focal_length=focal_length,
                    renderer=renderer,
                )
            writer.write(frame)
            if progress_callback:
                progress_callback(frame_num + 1, total_frames)
    finally:
        renderer.delete()


def _render_smplfx_joints(
    cap,
    writer,
    f,
    focal_length: float,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Fallback 2-D overlay: project stored SMPL-X joints and draw the body skeleton."""
    import cv2

    from sltk.visualization.skeleton import draw_nlf_body

    kpts_3d = f["keypoints_3d"][:] if "keypoints_3d" in f else None
    if kpts_3d is None:
        logger.warning("No 'keypoints_3d' dataset in SMPLFX H5 file")
        _copy_video(cap, writer, total_frames, progress_callback)
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cx, cy = width / 2.0, height / 2.0

    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num < len(kpts_3d):
            j3d = kpts_3d[frame_num, 0].astype(np.float32)  # (J, 3)
            valid = j3d[:, 2] > 0
            kpts_px = np.zeros((j3d.shape[0], 2), dtype=np.float32)
            kpts_px[valid, 0] = focal_length * j3d[valid, 0] / j3d[valid, 2] + cx
            kpts_px[valid, 1] = focal_length * j3d[valid, 1] / j3d[valid, 2] + cy
            draw_nlf_body(frame, kpts_px[None])  # (1, J, 2)

        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _copy_video(
    cap,
    writer,
    total_frames: int,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Copy video frames unchanged (fallback when no pose data found)."""
    for frame_num in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
        if progress_callback:
            progress_callback(frame_num + 1, total_frames)


def _reencode_h264(path: Path) -> None:
    """Re-encode from mp4v to H.264 for browser playback compatibility."""
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        logger.debug("ffmpeg not found, skipping H.264 re-encode")
        return

    tmp = path.with_suffix(".tmp.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-movflags",
                "+faststart",
                "-an",  # No audio needed for overlay
                str(tmp),
            ],
            capture_output=True,
            timeout=600,
            check=True,
        )
        tmp.replace(path)
    except Exception as exc:
        logger.warning("H.264 re-encode failed (%s), keeping mp4v version", exc)
        tmp.unlink(missing_ok=True)
        if not isinstance(
            exc,
            (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError),
        ):
            raise
