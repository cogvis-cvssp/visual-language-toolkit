"""2D skeleton overlay rendering on individual video frames.

Reads per-backend pose detections from an H5 file and draws them onto BGR
frames, with single-frame and frame-range batch helpers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vlt.visualization.frames._common import _read_exact_frame, logger


def render_frame(
    video_path: str | Path,
    h5_path: str | Path,
    frame_num: int,
    viz_type: str,
) -> np.ndarray:
    """Render a single video frame with pose overlay.

    For WiLoR H5 files, renders the 3D MANO hand mesh (requires the
    ``mesh-viz`` extras: ``pip install 'visual-language-toolkit[mesh-viz]'``).  When mesh
    deps are unavailable, falls back to bounding-box outlines.  All other
    backends draw their 2D skeleton overlays.

    Args:
        video_path: Path to source video.
        h5_path: Path to H5 pose file.
        frame_num: Zero-based frame index to render.
        viz_type: Backend name (``"wilor"``, ``"nlf"``, ``"teaser"``).

    Returns:
        BGR numpy array ``(H, W, 3)`` with overlay drawn.
    """
    # WiLoR: use the 3D MANO mesh renderer — the extractor stores MANO params
    # and 3-D keypoints but NOT 2-D keypoints, so the 2-D skeleton path would
    # produce a blank frame.
    if viz_type == "wilor":
        return _render_wilor_frame(video_path, h5_path, frame_num)

    import cv2
    import h5py

    # Read the video frame (frame-accurate; guards against codec seek snapping)
    cap = cv2.VideoCapture(str(video_path))
    try:
        ret, frame = _read_exact_frame(cap, frame_num)
        if not ret:
            raise ValueError(f"Could not read frame {frame_num} from {video_path}")
    finally:
        cap.release()

    # Draw detections from H5
    with h5py.File(str(h5_path), "r") as f:
        dets = _get_detections_for_frame(f, frame_num, viz_type)
        _draw_detections(frame, dets, viz_type)

    return frame


def _render_wilor_frame(
    video_path: str | Path,
    h5_path: str | Path,
    frame_num: int,
) -> np.ndarray:
    """Render a WiLoR frame: 3-D mesh when deps available, bbox fallback otherwise."""
    from vlt.visualization.frames.mesh3d import render_mesh_frame
    from vlt.visualization.mesh import has_mesh_deps

    if has_mesh_deps():
        return render_mesh_frame(video_path, h5_path, frame_num)

    # Mesh deps missing: draw bounding boxes as a lightweight fallback.
    import cv2

    from vlt.visualization.frames._common import _read_exact_frame

    cap = cv2.VideoCapture(str(video_path))
    try:
        ret, frame = _read_exact_frame(cap, frame_num)
        if not ret:
            raise ValueError(f"Could not read frame {frame_num} from {video_path}")
    finally:
        cap.release()

    try:
        from vlt.io.detections import open_legacy_h5

        with open_legacy_h5(h5_path) as f:
            if "bboxes" in f or "boxes" in f:
                key = "bboxes" if "bboxes" in f else "boxes"
                if "img_idx" in f:
                    img_idx = np.asarray(f["img_idx"][:])
                    mask = img_idx == frame_num
                    boxes = np.asarray(f[key][:])[mask]
                else:
                    boxes = np.asarray(f[key][:])
                h, w = frame.shape[:2]
                for box in boxes:
                    if box.shape == (2, 2):
                        x1, y1 = int(box[0][0]), int(box[0][1])
                        x2, y2 = int(box[1][0]), int(box[1][1])
                    else:
                        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    except Exception:
        pass

    return frame


def render_frames(
    video_path: str | Path,
    h5_path: str | Path,
    frame_range: range,
    viz_type: str,
    output_dir: str | Path,
) -> list[Path]:
    """Render multiple frames with pose overlay and save as PNGs.

    For WiLoR H5 files, renders 3-D MANO hand meshes (see :func:`render_frame`).
    All other backends draw their 2-D skeleton overlays.

    Args:
        video_path: Path to source video.
        h5_path: Path to H5 pose file.
        frame_range: Range of frame indices to render.
        viz_type: Backend name (``"wilor"``, ``"nlf"``, ``"teaser"``).
        output_dir: Directory to write PNG files into.

    Returns:
        List of paths to saved PNG files.
    """
    import cv2

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # WiLoR: per-frame 3-D mesh rendering (no fast sequential path — each frame
    # needs the full mesh reconstruction pipeline).
    if viz_type == "wilor":
        for frame_num in frame_range:
            try:
                annotated = _render_wilor_frame(video_path, h5_path, frame_num)
            except Exception as exc:
                logger.warning("Could not render wilor frame %d: %s", frame_num, exc)
                continue
            out_path = output_dir / f"frame_{frame_num:06d}.png"
            cv2.imwrite(str(out_path), annotated)
            saved.append(out_path)
        return saved

    import h5py

    # For a contiguous (step==1) range, seek once to the start and read forward
    # sequentially: sequential decode is both reliable and faster than re-seeking
    # every frame, and per-frame CAP_PROP_POS_FRAMES seeks can land on the wrong
    # frame for inter-frame-compressed codecs (desyncing overlay from pose).
    sequential = frame_range.step == 1 and len(frame_range) > 0

    cap = cv2.VideoCapture(str(video_path))
    try:
        with h5py.File(str(h5_path), "r") as f:
            if sequential:
                # Seek once to the first frame, then advance with plain reads.
                ret, frame = _read_exact_frame(cap, frame_range.start)
                for frame_num in frame_range:
                    if frame_num != frame_range.start:
                        ret, frame = cap.read()
                    if not ret:
                        logger.warning("Could not read frame %d, skipping", frame_num)
                        continue

                    dets = _get_detections_for_frame(f, frame_num, viz_type)
                    _draw_detections(frame, dets, viz_type)

                    out_path = output_dir / f"frame_{frame_num:06d}.png"
                    cv2.imwrite(str(out_path), frame)
                    saved.append(out_path)
            else:
                # Non-unit step: frame-accurate seek per requested index.
                for frame_num in frame_range:
                    ret, frame = _read_exact_frame(cap, frame_num)
                    if not ret:
                        logger.warning("Could not read frame %d, skipping", frame_num)
                        continue

                    dets = _get_detections_for_frame(f, frame_num, viz_type)
                    _draw_detections(frame, dets, viz_type)

                    out_path = output_dir / f"frame_{frame_num:06d}.png"
                    cv2.imwrite(str(out_path), frame)
                    saved.append(out_path)
    finally:
        cap.release()

    return saved


def _get_detections_for_frame(
    f,
    frame_num: int,
    viz_type: str,
) -> dict[str, np.ndarray | None]:
    """Extract detection arrays for a single frame from an open H5 file.

    Handles the canonical dense schema as well as the legacy sparse
    (``frame_idx``) and flat (``img_idx``) storage.
    """
    if float(f.attrs.get("schema_version", 0)) >= 2:
        return _get_canonical_frame(_canonical_detseq(f), frame_num, viz_type)

    frame_idx = f["frame_idx"][:] if "frame_idx" in f else None

    if viz_type == "wilor":
        return _get_wilor_frame(f, frame_num, frame_idx)
    elif viz_type == "nlf":
        return _get_nlf_frame(f, frame_num, frame_idx)
    elif viz_type == "teaser":
        return _get_teaser_frame(f, frame_num, frame_idx)
    elif viz_type == "mediapipe":
        return _get_mediapipe_frame(f, frame_num, frame_idx)
    elif viz_type == "rtmpose":
        return _get_rtmpose_frame(f, frame_num)
    else:
        logger.warning("Unknown viz_type %r, returning empty detections", viz_type)
        return {}


def _resolve_sparse_range(
    frame_num: int,
    frame_idx: np.ndarray | None,
) -> tuple[int, int]:
    """Resolve a frame number to a (start, end) slice using sparse frame_idx."""
    if frame_idx is None or frame_num >= len(frame_idx):
        return (-1, -1)
    start_idx, count = frame_idx[frame_num]
    if start_idx < 0 or count == 0:
        return (-1, -1)
    return (int(start_idx), int(start_idx + count))


def _resolve_flat_range(
    f,
    frame_num: int,
) -> tuple[int, int]:
    """Resolve a frame number using flat img_idx array."""
    if "img_idx" not in f:
        return (-1, -1)
    img_idx = f["img_idx"][:]
    mask = np.where(img_idx == frame_num)[0]
    if len(mask) == 0:
        return (-1, -1)
    return (int(mask[0]), int(mask[-1]) + 1)


def _get_wilor_frame(f, frame_num, frame_idx):
    kpts_2d = f["kpts_2d"][:] if "kpts_2d" in f else None
    if kpts_2d is None:
        return {}

    if frame_idx is not None:
        start, end = _resolve_sparse_range(frame_num, frame_idx)
    else:
        start, end = _resolve_flat_range(f, frame_num)

    if start < 0:
        return {"kpts_2d": np.empty((0, 21, 2)), "right": np.empty((0,), dtype=bool)}

    right_flags = f["right"][start:end] if "right" in f else None
    return {
        "kpts_2d": np.array(kpts_2d[start:end], dtype=np.float32),
        "right": right_flags,
    }


def _get_nlf_frame(f, frame_num, frame_idx):
    joints2d = f["joints2d"][:] if "joints2d" in f else None
    if joints2d is None:
        return {}

    if frame_idx is not None:
        start, end = _resolve_sparse_range(frame_num, frame_idx)
    else:
        start, end = _resolve_flat_range(f, frame_num)

    if start < 0:
        return {"joints2d": np.empty((0, 55, 2))}

    return {"joints2d": np.array(joints2d[start:end], dtype=np.float32)}


def _get_teaser_frame(f, frame_num, frame_idx):
    boxes = f["boxes"][:] if "boxes" in f else None
    if boxes is None:
        return {}

    start, end = _resolve_sparse_range(frame_num, frame_idx)
    if start < 0:
        return {"boxes": np.empty((0, 4))}

    result: dict[str, np.ndarray | None] = {
        "boxes": np.array(boxes[start:end], dtype=np.float32),
        "scores": (
            np.array(f["boxes_scores"][start:end], dtype=np.float32)
            if "boxes_scores" in f
            else None
        ),
        "jaw_pose": (
            np.array(f["flame/jaw_pose"][start:end], dtype=np.float32)
            if "flame/jaw_pose" in f
            else None
        ),
        "expression": (
            np.array(f["flame/expression"][start:end], dtype=np.float32)
            if "flame/expression" in f
            else None
        ),
        "eyelid_params": (
            np.array(f["flame/eyelid_params"][start:end], dtype=np.float32)
            if "flame/eyelid_params" in f
            else None
        ),
        "landmarks_2d": (
            np.array(f["landmarks_2d"][start:end], dtype=np.float32)
            if "landmarks_2d" in f
            else None
        ),
    }
    return result


def _get_mediapipe_frame(f, frame_num, frame_idx):
    poses = f["poses"][:] if "poses" in f else None
    if poses is None:
        return {}

    total_frames = len(frame_idx) if frame_idx is not None else len(poses)
    is_sparse = frame_idx is not None and len(poses) < total_frames

    if is_sparse:
        start, end = _resolve_sparse_range(frame_num, frame_idx)
        if start < 0 or start >= len(poses):
            return {"poses": None}
        return {
            "poses": poses[start],
            "confidence": f["confidence"][start] if "confidence" in f else None,
            "left_hand": f["left_hand"][start] if "left_hand" in f else None,
            "right_hand": f["right_hand"][start] if "right_hand" in f else None,
        }
    elif frame_num < len(poses):
        return {
            "poses": poses[frame_num],
            "confidence": (f["confidence"][frame_num] if "confidence" in f else None),
            "left_hand": (f["left_hand"][frame_num] if "left_hand" in f else None),
            "right_hand": (f["right_hand"][frame_num] if "right_hand" in f else None),
        }
    return {"poses": None}


_DETSEQ_CACHE: dict = {}


def _canonical_detseq(f):
    """Load (and cache by filename) the canonical DetectionSequence for ``f``."""
    key = getattr(f, "filename", None) or id(f)
    if key not in _DETSEQ_CACHE:
        from vlt.io.detections import load_detections

        _DETSEQ_CACHE[key] = load_detections(key)
    return _DETSEQ_CACHE[key]


def _get_canonical_frame(det, t, viz_type):
    """Produce the per-format per-frame drawer dict from a canonical DetectionSequence."""
    slots = [d for d in range(det.num_detections) if det.valid[t, d]] if t < det.num_frames else []

    def stack(arr, empty_shape):
        if arr is None:
            return None
        if not slots:
            return np.empty(empty_shape, dtype=np.float32)
        return np.stack([arr[t, d] for d in slots]).astype(np.float32)

    if viz_type == "wilor":
        right = None
        if det.handedness is not None and slots:
            right = np.array([det.handedness[t, d] == 1 for d in slots], dtype=bool)
        return {"kpts_2d": stack(det.keypoints_2d, (0, 21, 2)), "right": right}
    if viz_type == "nlf":
        return {"joints2d": stack(det.keypoints_2d, (0, 55, 2))}
    if viz_type == "teaser":
        P = det.params
        scores = (
            np.array([det.box_scores[t, d] for d in slots], dtype=np.float32)
            if det.box_scores is not None and slots
            else None
        )
        return {
            "boxes": stack(det.boxes, (0, 4)),
            "scores": scores,
            "jaw_pose": stack(P.get("flame/jaw_pose"), (0, 3)),
            "expression": stack(P.get("flame/expression"), (0, 50)),
            "eyelid_params": stack(P.get("flame/eyelid_params"), (0, 2)),
            "landmarks_2d": stack(P.get("landmarks_2d"), (0, 0, 2)),
        }
    if viz_type == "mediapipe":
        kp = det.keypoints_3d if det.keypoints_3d is not None else det.keypoints_2d
        if not slots or kp is None:
            return {"poses": None}
        conf = det.keypoint_scores[t, slots[0]] if det.keypoint_scores is not None else None
        return {"poses": kp[t, slots[0]], "confidence": conf, "left_hand": None, "right_hand": None}
    if viz_type == "rtmpose":
        kp = det.keypoints_2d if det.keypoints_2d is not None else det.keypoints_3d
        return {"keypoints": stack(kp, (0, 133, 3))}
    return {}


def _get_rtmpose_frame(f, frame_num):
    keypoints = f["keypoints"][:] if "keypoints" in f else None
    if keypoints is None or frame_num >= len(keypoints):
        return {}
    frame_kpts = np.array(keypoints[frame_num], dtype=np.float32)
    valid = ~np.isnan(frame_kpts[:, :, 0]).all(axis=1)
    if valid.any():
        return {"keypoints": frame_kpts[valid]}
    return {"keypoints": np.empty((0, 133, 3))}


def _draw_detections(frame: np.ndarray, dets: dict, viz_type: str) -> None:
    """Draw detections onto a BGR frame in-place."""
    if not dets:
        return

    if viz_type == "wilor":
        kpts_2d = dets.get("kpts_2d")
        if kpts_2d is not None and len(kpts_2d) > 0:
            from vlt.visualization.skeleton import draw_wilor_hands

            draw_wilor_hands(frame, kpts_2d, dets.get("right"))

    elif viz_type == "nlf":
        joints2d = dets.get("joints2d")
        if joints2d is not None and len(joints2d) > 0:
            from vlt.visualization.skeleton import draw_nlf_body

            draw_nlf_body(frame, joints2d)

    elif viz_type == "teaser":
        boxes = dets.get("boxes")
        if boxes is not None and len(boxes) > 0:
            from vlt.visualization.skeleton import (
                draw_teaser_face,
                draw_teaser_landmarks,
            )

            draw_teaser_face(
                frame,
                boxes,
                dets.get("scores"),
                dets.get("jaw_pose"),
                dets.get("expression"),
                dets.get("eyelid_params"),
            )
            landmarks_2d = dets.get("landmarks_2d")
            if landmarks_2d is not None:
                draw_teaser_landmarks(frame, landmarks_2d)

    elif viz_type == "mediapipe":
        poses = dets.get("poses")
        if poses is not None:
            from vlt.visualization.skeleton import draw_mediapipe_skeleton

            draw_mediapipe_skeleton(
                frame,
                poses,
                dets.get("confidence"),
                dets.get("left_hand"),
                dets.get("right_hand"),
            )

    elif viz_type == "rtmpose":
        keypoints = dets.get("keypoints")
        if keypoints is not None and len(keypoints) > 0:
            from vlt.visualization.skeleton import draw_rtmpose_wholebody

            draw_rtmpose_wholebody(frame, keypoints)
