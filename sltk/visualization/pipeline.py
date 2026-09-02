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
        viz_type: One of "mediapipe", "wilor", "nlf".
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
    if viz_type not in ("mediapipe", "wilor", "nlf", "teaser", "rtmpose"):
        raise ValueError(
            f"Unknown viz_type: {viz_type!r}. "
            f"Expected 'mediapipe', 'wilor', 'nlf', 'teaser', or 'rtmpose'."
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
