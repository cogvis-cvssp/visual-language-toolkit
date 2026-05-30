"""Frame-level visualization: render skeleton overlays on individual video frames.

Supports single-frame PNG output and frame-range batch rendering.
Uses the same skeleton drawing functions as the video overlay pipeline.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

# Register hdf5plugin filters (LZ4 etc.) so we can read H5 files written by
# the extractors. Without this, h5py raises a confusing
# "Can't open directory /usr/local/hdf5/lib/plugin" on dataset reads.
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

logger = logging.getLogger(__name__)


def _read_exact_frame(cap, frame_num: int):
    """Seek to *frame_num* and return ``(ret, frame)`` for that exact index.

    OpenCV's ``cap.set(CAP_PROP_POS_FRAMES, n)`` is unreliable on
    inter-frame-compressed codecs (H.264/H.265 etc.): the decoder may land on
    the nearest keyframe and ``read()`` then returns a *different* frame than
    requested. Because pose detections are looked up by the exact ``frame_num``
    into the H5, that silently desyncs the overlay from the pose.

    To stay frame-accurate we seek, then check the decoder's reported position
    via ``CAP_PROP_POS_FRAMES`` after the read. If it overshot we cannot
    recover that frame, but if it landed *before* the target (typical: snapped
    back to a keyframe) we decode forward until we reach ``frame_num``.

    Args:
        cap: An open ``cv2.VideoCapture``.
        frame_num: Zero-based frame index to return.

    Returns:
        ``(ret, frame)`` exactly as ``cap.read()`` would, but for the requested
        index. ``ret`` is ``False`` if the frame could not be reached.
    """
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret:
        return ret, frame
    # POS_FRAMES reports the index of the *next* frame to be read, so after a
    # successful read of index i it equals i + 1.
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    while ret and pos < frame_num:
        ret, frame = cap.read()
        pos += 1
    if pos != frame_num:
        # Seek overshot the target (only possible with a broken/under-seekable
        # source); the requested frame is unreachable from here.
        return False, frame
    return ret, frame


def parse_viz_spec(spec: str) -> tuple[str, int, int]:
    """Parse a ``--viz`` CLI argument into a mode and frame range.

    Args:
        spec: One of ``"video"``, a single frame number (``"50"``),
            or a colon-separated range (``"10:20"``).

    Returns:
        ``(mode, start, end)`` where *mode* is ``"video"``, ``"frame"``,
        or ``"range"``.  For ``"video"`` mode, *start* and *end* are both 0.
    """
    if spec.strip().lower() == "video":
        return ("video", 0, 0)
    if ":" in spec:
        parts = spec.split(":")
        return ("range", int(parts[0]), int(parts[1]))
    return ("frame", int(spec), int(spec) + 1)


def render_frame(
    video_path: str | Path,
    h5_path: str | Path,
    frame_num: int,
    viz_type: str,
) -> np.ndarray:
    """Render a single video frame with skeleton overlay.

    Args:
        video_path: Path to source video.
        h5_path: Path to H5 pose file.
        frame_num: Zero-based frame index to render.
        viz_type: Backend name (``"wilor"``, ``"nlf"``, ``"teaser"``).

    Returns:
        BGR numpy array ``(H, W, 3)`` with overlay drawn.
    """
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


def render_frames(
    video_path: str | Path,
    h5_path: str | Path,
    frame_range: range,
    viz_type: str,
    output_dir: str | Path,
) -> list[Path]:
    """Render multiple frames with skeleton overlay and save as PNGs.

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
    import h5py

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []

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

    Handles both sparse (``frame_idx``) and flat (``img_idx``) storage.
    """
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
            from sltk.visualization.skeleton import draw_wilor_hands

            draw_wilor_hands(frame, kpts_2d, dets.get("right"))

    elif viz_type == "nlf":
        joints2d = dets.get("joints2d")
        if joints2d is not None and len(joints2d) > 0:
            from sltk.visualization.skeleton import draw_nlf_body

            draw_nlf_body(frame, joints2d)

    elif viz_type == "teaser":
        boxes = dets.get("boxes")
        if boxes is not None and len(boxes) > 0:
            from sltk.visualization.skeleton import (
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
            from sltk.visualization.skeleton import draw_mediapipe_skeleton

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
            from sltk.visualization.skeleton import draw_rtmpose_wholebody

            draw_rtmpose_wholebody(frame, keypoints)


# ---------------------------------------------------------------------------
# MANO mesh rendering from H5 params
# ---------------------------------------------------------------------------

_MANO_MODEL_CACHE: dict[str, object] = {}
_SMPLX_MODEL_CACHE: dict[str, object] = {}
_SMPLX_MASKED_FACES_CACHE: dict[str, np.ndarray] = {}
_FLAME_PROCESSOR_CACHE: dict[str, object] = {}


def _get_mano_model(is_right: bool = True):
    """Load and cache a MANO model for vertex reconstruction.

    Uses ``smplx.MANOLayer`` (not ``smplx.MANO``) to match WiLoR's custom
    wrapper, which avoids the ``pose_mean`` axis-angle/rotation-matrix shape
    mismatch when calling ``forward(pose2rot=False)``.

    Searches for MANO data in the same locations as the WiLoR extractor:
    ``sltk/weights/wilor/mano_data/`` or ``~/.cache/sltk/weights/wilor/mano_data/``.
    """
    key = "right" if is_right else "left"
    if key in _MANO_MODEL_CACHE:
        return _MANO_MODEL_CACHE[key]

    from smplx import MANOLayer

    # Find mano_data directory
    candidates = [
        Path(__file__).resolve().parent.parent / "weights" / "wilor" / "mano_data",
        Path.home() / ".cache" / "sltk" / "weights" / "wilor" / "mano_data",
    ]
    mano_dir = None
    for c in candidates:
        if c.exists():
            mano_dir = c
            break
    if mano_dir is None:
        raise FileNotFoundError(
            "MANO model data not found. Run a WiLoR extraction first to "
            "download weights, or place MANO_RIGHT.pkl in "
            "~/.cache/sltk/weights/wilor/mano_data/"
        )

    model = MANOLayer(
        model_path=str(mano_dir) + "/",
        is_rhand=is_right,
        num_hand_joints=15,
    )
    model.eval()
    _MANO_MODEL_CACHE[key] = model
    return model


def _compute_box_size(
    bbox_w: float,
    bbox_h: float,
    rescale_factor: float = 2.5,
    bbox_shape: tuple[int, int] = (192, 256),
) -> float:
    """Compute box_size from bounding box dimensions.

    Replicates the bbox geometry computation from ``vitdet_gpu.py`` so that
    ``cam_crop_to_full`` produces correct camera translations at viz time.
    Default ``rescale_factor=2.5`` matches official WiLoR and ``WiLoRConfig``.
    """
    target_ratio = bbox_shape[0] / bbox_shape[1]
    sw = rescale_factor * bbox_w
    sh = rescale_factor * bbox_h
    current_ratio = sw / (sh + 1e-8)
    if current_ratio < target_ratio:
        sw = sh * target_ratio
    else:
        sh = sw / target_ratio
    return max(sw, sh)


def _get_smplx_model():
    """Load and cache a neutral SMPL-X model for vertex reconstruction."""
    if "neutral" in _SMPLX_MODEL_CACHE:
        return _SMPLX_MODEL_CACHE["neutral"]

    import smplx as smplx_lib

    from sltk.extraction.weights import get_weight_path

    smplx_path = get_weight_path("nlf_smplx")
    if smplx_path is None:
        raise FileNotFoundError(
            "SMPLX_NEUTRAL.npz not found. Run an NLF extraction first to "
            "download weights, or set SLTK_NLF_SMPLX=/path/to/SMPLX_NEUTRAL.npz"
        )

    model = smplx_lib.create(
        model_path=str(smplx_path),
        model_type="smplx",
        gender="neutral",
        num_betas=10,
        use_pca=False,
        flat_hand_mean=True,
        batch_size=1,
    )
    model.eval()
    _SMPLX_MODEL_CACHE["neutral"] = model
    return model


def _get_flame_processor(device: str = "cpu"):
    """Load and cache a FLAME processor for vertex reconstruction."""
    if device in _FLAME_PROCESSOR_CACHE:
        return _FLAME_PROCESSOR_CACHE[device]

    from sltk.extraction.teaser_deps.flame.processor import FLAMEProcessor

    proc = FLAMEProcessor(device=device)
    _FLAME_PROCESSOR_CACHE[device] = proc
    return proc


def _get_smplx_masked_faces(
    faces: np.ndarray,
    exclude_parts: list[str],
) -> np.ndarray:
    """Remove triangles referencing excluded body part vertices.

    Identifies body part vertices from the SMPL-X model's LBS (linear
    blend skinning) weights.  Vertices whose dominant influence comes
    from hand/head joints are classified as belonging to those parts.

    SMPL-X joint layout:
        15=head, 22=jaw, 23=left_eye, 24=right_eye,
        20=left_wrist + 25-39=left_hand, 21=right_wrist + 40-54=right_hand

    Args:
        faces: ``(F, 3)`` original SMPL-X face array.
        exclude_parts: List of parts to exclude (``"hands"``, ``"head"``).

    Returns:
        Filtered ``(F', 3)`` face array with excluded triangles removed.
    """
    if not exclude_parts:
        return faces

    cache_key = ",".join(sorted(exclude_parts))
    if cache_key in _SMPLX_MASKED_FACES_CACHE:
        return _SMPLX_MASKED_FACES_CACHE[cache_key]

    # Derive vertex segmentation from the SMPL-X model's LBS weights
    smplx_model = _get_smplx_model()
    lbs = smplx_model.lbs_weights.detach().cpu().numpy()  # (10475, 55)

    exclude_verts: set[int] = set()
    threshold = 0.5

    if "hands" in exclude_parts:
        # Left hand: wrist(20) + finger joints(25-39)
        lh_joints = [20] + list(range(25, 40))
        lh_weight = lbs[:, lh_joints].sum(axis=1)
        exclude_verts.update(np.where(lh_weight > threshold)[0].tolist())
        # Right hand: wrist(21) + finger joints(40-54)
        rh_joints = [21] + list(range(40, 55))
        rh_weight = lbs[:, rh_joints].sum(axis=1)
        exclude_verts.update(np.where(rh_weight > threshold)[0].tolist())

    if "head" in exclude_parts:
        # Head(15), jaw(22), left_eye(23), right_eye(24)
        head_joints = [15, 22, 23, 24]
        head_weight = lbs[:, head_joints].sum(axis=1)
        exclude_verts.update(np.where(head_weight > threshold)[0].tolist())

    if not exclude_verts:
        return faces

    # Remove all faces that reference any excluded vertex
    exclude_arr = np.array(sorted(exclude_verts))
    mask = np.isin(faces, exclude_arr).any(axis=1)
    masked = faces[~mask]

    _SMPLX_MASKED_FACES_CACHE[cache_key] = masked
    return masked


def _reconstruct_wilor_for_frame(
    h5_file,
    frame_num: int,
    img_w: int,
    img_h: int,
    focal_length: float = 5000.0,
    model_img_size: int = 256,
) -> tuple | None:
    """Reconstruct WiLoR MANO meshes for a single frame from an open H5 file.

    Returns:
        ``(vertices_list, faces, cam_t_list, fl_render, is_right_list)``
        or ``None`` if no detections found.
    """
    import torch

    f = h5_file
    if "mano" not in f:
        return None

    img_idx = f["img_idx"][:]
    mask = img_idx == frame_num
    if not mask.any():
        return None

    global_orient = np.array(f["mano/global_orient"][:], dtype=np.float32)[mask]
    hand_pose = np.array(f["mano/hand_pose"][:], dtype=np.float32)[mask]
    betas = np.array(f["mano/betas"][:], dtype=np.float32)[mask]
    cam = np.array(f["cam"][:], dtype=np.float32)[mask]
    bboxes = np.array(f["bboxes"][:], dtype=np.float32)[mask]
    right_flags = f["right"][:][mask]

    ext_res = f.attrs.get("resolution")
    if ext_res is not None:
        ext_w, ext_h = float(ext_res[0]), float(ext_res[1])
    else:
        ext_w, ext_h = float(img_w), float(img_h)

    fl_ext = focal_length / model_img_size * max(ext_w, ext_h)
    fl_render = focal_length / model_img_size * max(img_w, img_h)

    vertices_list = []
    cam_t_list = []
    is_right_list = []
    faces = None

    for i in range(len(global_orient)):
        is_right = bool(right_flags[i])
        mano_model = _get_mano_model(True)

        with torch.no_grad():
            mano_out = mano_model(
                global_orient=torch.tensor(global_orient[i : i + 1]),
                hand_pose=torch.tensor(hand_pose[i : i + 1]),
                betas=torch.tensor(betas[i : i + 1]),
                pose2rot=False,
            )

        verts = mano_out.vertices[0].numpy()
        faces = mano_model.faces

        if not is_right:
            verts = verts.copy()
            verts[:, 0] *= -1

        x1, y1, x2, y2 = bboxes[i]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        box_size = _compute_box_size(x2 - x1, y2 - y1)

        cam_s, cam_tx, cam_ty = cam[i]
        bs = box_size * cam_s + 1e-9
        cam_tz = 2 * fl_ext / bs
        cam_tx_full = (2 * (cx - ext_w / 2.0) / bs) + cam_tx
        cam_ty_full = (2 * (cy - ext_h / 2.0) / bs) + cam_ty
        cam_t = np.array([cam_tx_full, cam_ty_full, cam_tz], dtype=np.float32)

        vertices_list.append(verts)
        cam_t_list.append(cam_t)
        is_right_list.append(is_right)

    return (vertices_list, faces, cam_t_list, fl_render, is_right_list)


def _reconstruct_smplx_for_frame(
    h5_file,
    frame_num: int,
    img_w: int,
    img_h: int,
    fov: float = 60.0,
) -> tuple | None:
    """Reconstruct SMPL-X body mesh for a single frame from an open NLF H5 file.

    Returns:
        ``(vertices, faces, cam_t, focal_length)`` or ``None`` if no detection.
    """
    import torch

    f = h5_file
    if "smplx" not in f:
        return None

    img_idx = f["img_idx"][:]
    mask = img_idx == frame_num
    if not mask.any():
        return None

    # Take the first detection for this frame
    idx = np.where(mask)[0][0]

    global_orient = np.array(f["smplx/global_orient"][idx : idx + 1], dtype=np.float32)
    body_pose = np.array(f["smplx/body_pose"][idx : idx + 1], dtype=np.float32)
    left_hand_pose = np.array(f["smplx/left_hand_pose"][idx : idx + 1], dtype=np.float32)
    right_hand_pose = np.array(f["smplx/right_hand_pose"][idx : idx + 1], dtype=np.float32)
    jaw_pose = np.array(f["smplx/jaw_pose"][idx : idx + 1], dtype=np.float32)
    betas = np.array(f["smplx/betas"][idx : idx + 1], dtype=np.float32)
    trans = np.array(f["smplx/trans"][idx : idx + 1], dtype=np.float32)

    # Eye poses may not be stored
    if "smplx/leye_pose" in f:
        leye_pose = np.array(f["smplx/leye_pose"][idx : idx + 1], dtype=np.float32)
        reye_pose = np.array(f["smplx/reye_pose"][idx : idx + 1], dtype=np.float32)
    else:
        leye_pose = np.zeros((1, 3), dtype=np.float32)
        reye_pose = np.zeros((1, 3), dtype=np.float32)

    smplx_model = _get_smplx_model()

    with torch.no_grad():
        out = smplx_model(
            global_orient=torch.tensor(global_orient),
            body_pose=torch.tensor(body_pose),
            left_hand_pose=torch.tensor(left_hand_pose),
            right_hand_pose=torch.tensor(right_hand_pose),
            jaw_pose=torch.tensor(jaw_pose),
            leye_pose=torch.tensor(leye_pose),
            reye_pose=torch.tensor(reye_pose),
            betas=torch.tensor(betas),
            pose2rot=True,
        )

    verts = out.vertices[0].numpy()  # (10475, 3)
    faces = smplx_model.faces  # (F, 3)

    fov_rad = np.radians(fov)
    focal_length = img_w / (2.0 * np.tan(fov_rad / 2.0))
    cam_t = trans[0]  # (3,) — NLF translation is already full-image camera space

    return (verts, faces, cam_t, focal_length)


def _reconstruct_teaser_for_frame(
    h5_file,
    frame_num: int,
    img_w: int,
    img_h: int,
    focal_length: float = 5000.0,
) -> tuple | None:
    """Reconstruct FLAME face mesh for a single frame from a TEASER H5 file.

    Returns:
        ``(vertices, faces, cam_t, focal_length)`` or ``None`` if no detection.
    """
    f = h5_file

    # TEASER uses frame_idx for sparse indexing
    if "frame_idx" not in f:
        return None

    frame_idx = f["frame_idx"][:]

    # Find detection for this frame
    if "successful_frames" in f:
        successful = f["successful_frames"][:]
        det_mask = successful == frame_num
        if not det_mask.any():
            return None
        idx = int(np.where(det_mask)[0][0])
    else:
        # Use frame_idx sparse indexing
        if frame_num >= len(frame_idx):
            return None
        start_idx, count = frame_idx[frame_num]
        if start_idx < 0 or count == 0:
            return None
        idx = int(start_idx)

    # Read FLAME params for this detection
    flame_params = {}
    if "flame/jaw_pose" in f:
        flame_params["jaw_pose"] = np.array(f["flame/jaw_pose"][idx : idx + 1], dtype=np.float32)
    if "flame/expression" in f:
        flame_params["expression"] = np.array(
            f["flame/expression"][idx : idx + 1], dtype=np.float32
        )
    if "flame/eyelid_params" in f:
        flame_params["eyelid_params"] = np.array(
            f["flame/eyelid_params"][idx : idx + 1], dtype=np.float32
        )
    if "flame/shape" in f:
        flame_params["shape_params"] = np.array(f["flame/shape"][idx : idx + 1], dtype=np.float32)

    # Read pose_params (head rotation) and cam
    if "pose_params" in f:
        flame_params["pose_params"] = np.array(f["pose_params"][idx : idx + 1], dtype=np.float32)

    cam = np.array(f["cam"][idx], dtype=np.float32)  # (3,) [scale, tx, ty]
    boxes = np.array(f["boxes"][idx], dtype=np.float32)  # (4,) [x1, y1, x2, y2]

    # Reconstruct vertices via FLAMEProcessor
    try:
        proc = _get_flame_processor(device="cpu")
        result = proc.reconstruct_from_params(flame_params)
    except FileNotFoundError:
        logger.warning(
            "FLAME model weights not found — cannot reconstruct face mesh. "
            "Run a TEASER extraction with weights downloaded to enable face viz."
        )
        return None
    verts = result["vertices"][0].cpu().numpy()  # (5023, 3)
    flame_faces = proc._flame.faces_tensor.cpu().numpy()  # (F, 3)

    # Camera conversion: TEASER crop geometry → full-image camera
    # From teaser_processor.py crop_face_batched():
    #   old_size = (right - left + bottom - top) / 2.0
    #   size = old_size * crop_scale (1.4)
    x1, y1, x2, y2 = boxes
    box_w = x2 - x1
    box_h = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    old_size = (box_w + box_h) / 2.0
    box_size = old_size * 1.4  # TEASER crop_scale

    # TEASER's `cam` is weak-perspective `[s, tx, ty]` in normalized crop NDC:
    #   proj_x_in_crop_ndc = s * vx + tx
    # Converting to a perspective camera in the FULL image:
    #   cam_tz = 2 * fl / (s * box_size)
    #   cam_tx_full = 2*(cx - W/2)/bs + tx/s   (NOT + tx — that's WiLoR's
    #                                            per-detection convention,
    #                                            which is different)
    scaled_fl = focal_length / 224.0 * max(img_w, img_h)  # TEASER input_image_size=224
    cam_s, cam_tx, cam_ty = cam
    bs = box_size * cam_s + 1e-9
    cam_tz = 2 * scaled_fl / bs
    cam_tx_full = (2 * (cx - img_w / 2.0) / bs) + cam_tx / cam_s
    cam_ty_full = (2 * (cy - img_h / 2.0) / bs) + cam_ty / cam_s
    cam_t = np.array([cam_tx_full, cam_ty_full, cam_tz], dtype=np.float32)

    return (verts, flame_faces, cam_t, scaled_fl)


_VALID_MODES = {"wilor", "smplx", "teaser", "smplx+wilor", "smplx+teaser", "all"}


def render_composite_mesh_frame(
    video_path: str | Path,
    frame_num: int,
    mode: str = "all",
    wilor_h5: str | Path | None = None,
    nlf_h5: str | Path | None = None,
    teaser_h5: str | Path | None = None,
    fov: float = 60.0,
    wilor_focal_length: float = 5000.0,
    wilor_model_img_size: int = 256,
) -> np.ndarray:
    """Render composite 3D mesh overlays on a video frame.

    Supports rendering SMPL-X body, FLAME face, and MANO hands individually
    or in combination with proper body-part masking.

    Args:
        video_path: Path to source video.
        frame_num: Zero-based frame index.
        mode: Rendering mode. One of ``'wilor'``, ``'smplx'``, ``'teaser'``,
            ``'smplx+wilor'``, ``'smplx+teaser'``, or ``'all'``.
        wilor_h5: Path to WiLoR H5 file (required for wilor/smplx+wilor/all).
        nlf_h5: Path to NLF H5 file (required for smplx/smplx+wilor/smplx+teaser/all).
        teaser_h5: Path to TEASER H5 file (required for teaser/smplx+teaser/all).
        fov: Field of view in degrees for NLF camera (default 60).
        wilor_focal_length: Base focal length for WiLoR (default 5000).
        wilor_model_img_size: WiLoR crop size (default 256).

    Returns:
        BGR ``(H, W, 3)`` uint8 array with mesh overlay.
    """
    import cv2
    import h5py

    from sltk.visualization.mesh import (
        has_mesh_deps,
        render_flame_face,
        render_mano_hands,
        render_smplx_body,
    )

    if mode not in _VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}. Must be one of {_VALID_MODES}")

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'signlangtk[mesh-viz]'"
        )

    need_smplx = mode in ("smplx", "smplx+wilor", "smplx+teaser", "all")
    need_wilor = mode in ("wilor", "smplx+wilor", "all")
    need_teaser = mode in ("teaser", "smplx+teaser", "all")

    if need_wilor and wilor_h5 is None:
        raise ValueError(f"wilor_h5 is required for mode {mode!r}")
    if need_smplx and nlf_h5 is None:
        raise ValueError(f"nlf_h5 is required for mode {mode!r}")
    if need_teaser and teaser_h5 is None:
        raise ValueError(f"teaser_h5 is required for mode {mode!r}")

    # Read video frame (frame-accurate; guards against codec seek snapping)
    cap = cv2.VideoCapture(str(video_path))
    try:
        ret, frame = _read_exact_frame(cap, frame_num)
        if not ret:
            raise ValueError(f"Could not read frame {frame_num} from {video_path}")
    finally:
        cap.release()

    h, w = frame.shape[:2]

    # Layer 1: SMPL-X body (back)
    if need_smplx:
        with h5py.File(str(nlf_h5), "r") as f:
            smplx_result = _reconstruct_smplx_for_frame(f, frame_num, w, h, fov)
        if smplx_result is not None:
            verts, faces, cam_t, fl = smplx_result
            # Determine which parts to mask
            exclude = []
            if need_wilor:
                exclude.append("hands")
            if need_teaser:
                exclude.append("head")
            if exclude:
                faces = _get_smplx_masked_faces(faces, exclude)
            frame = render_smplx_body(frame, verts, faces, cam_t, focal_length=fl)

    # Layer 2: FLAME face (middle)
    if need_teaser:
        with h5py.File(str(teaser_h5), "r") as f:
            teaser_result = _reconstruct_teaser_for_frame(f, frame_num, w, h)
        if teaser_result is not None:
            verts, faces, cam_t, fl = teaser_result
            frame = render_flame_face(frame, [verts], faces, [cam_t], focal_length=fl)

    # Layer 3: MANO hands (front)
    if need_wilor:
        with h5py.File(str(wilor_h5), "r") as f:
            wilor_result = _reconstruct_wilor_for_frame(
                f, frame_num, w, h, wilor_focal_length, wilor_model_img_size
            )
        if wilor_result is not None:
            verts_list, faces, cam_t_list, fl, is_right_list = wilor_result
            frame = render_mano_hands(
                frame,
                verts_list,
                faces,
                cam_t_list,
                focal_length=fl,
                is_right_list=is_right_list,
            )

    return frame


# ---------------------------------------------------------------------------
# Stitched avatar — single 3D figure from SMPL-X + WiLoR + FLAME
# ---------------------------------------------------------------------------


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
    if "frame_idx" not in f or "successful_frames" not in f:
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

    import h5py
    import pyrender
    import trimesh

    from sltk.visualization.mesh import _create_raymond_lights, has_mesh_deps

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'signlangtk[mesh-viz]'"
        )

    # --- 1. SMPL-X body (always required) ---
    with h5py.File(str(nlf_h5), "r") as f:
        smplx_result = _build_smplx_at_origin(f, frame_num)
    if smplx_result is None:
        raise ValueError(f"No SMPL-X detection at frame {frame_num} in {nlf_h5}")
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

    def _umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Closed-form similarity transform: find ``s, R, t`` minimising
        ``|| s * R @ src_i + t  -  dst_i ||²`` (Umeyama 1991).

        Works with reflections: if the optimal rotation is improper, we flip
        the smallest singular axis so we always return a proper rotation.
        """
        assert src.shape == dst.shape and src.shape[1] == 3
        n = src.shape[0]
        src_mu = src.mean(axis=0)
        dst_mu = dst.mean(axis=0)
        src_c = src - src_mu
        dst_c = dst - dst_mu
        sigma2 = (src_c**2).sum() / n
        H = (dst_c.T @ src_c) / n  # (3,3)
        U, D, Vt = np.linalg.svd(H)
        S = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[2, 2] = -1
        R = U @ S @ Vt
        s = float((D * np.diag(S)).sum() / max(sigma2, 1e-12))
        t = dst_mu - s * (R @ src_mu)
        return s, R, t

    def _apply_sim(pts: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
        return (s * (pts @ R.T)) + t

    # --- 2. WiLoR hands — align by Umeyama on (wrist + 15 finger joints) ---
    # MANO joints 0..15 correspond directly to SMPL-X (wrist + 15 hand joints).
    # NLF's body_pose already places the arm + wrist correctly; this alignment
    # smoothly fits the WiLoR hand onto the SMPL-X arm while preserving the
    # WiLoR finger pose (the rigid transform doesn't deform fingers, only
    # repositions / rotates / scales the whole hand).
    hands: list[tuple[np.ndarray, np.ndarray]] = []
    if wilor_h5 is not None:
        with h5py.File(str(wilor_h5), "r") as f:
            mano_hands = _build_mano_hands_local(f, frame_num)
        for verts, joints, faces, is_right in mano_hands:
            smplx_hand_idx = [21] + list(range(40, 55)) if is_right else [20] + list(range(25, 40))
            dst = body_joints[smplx_hand_idx]  # (16, 3) SMPL-X target
            src = joints[:16]  # (16, 3) MANO source
            s, R, t = _umeyama(src, dst)
            verts = _apply_sim(verts, s, R, t)
            hands.append((verts, faces))

    # --- 3. FLAME face — align by Umeyama on (head + jaw + 2 eyes) ---
    # FLAME joints 1..4 ↔ SMPL-X joints 15, 22, 23, 24. The FLAME root (joint 0)
    # is at the chin/throat in FLAME's frame and has no clean SMPL-X analog,
    # so we drop it from the correspondence.
    face_mesh: tuple[np.ndarray, np.ndarray] | None = None
    if teaser_h5 is not None:
        with h5py.File(str(teaser_h5), "r") as f:
            flame_result = _build_flame_at_origin(f, frame_num)
        if flame_result is not None:
            flame_verts, flame_faces, flame_joints = flame_result
            src = flame_joints[1:5]  # (4, 3)
            dst = body_joints[[15, 22, 23, 24]]  # (4, 3)
            s, R, t = _umeyama(src, dst)
            flame_verts = _apply_sim(flame_verts, s, R, t)
            face_mesh = (flame_verts, flame_faces)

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


def _umeyama_align(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form similarity transform (Umeyama 1991) — module-level helper.

    Finds ``s, R, t`` minimising ``|| s * R @ src_i + t  -  dst_i ||²``.
    Returns a proper rotation (handles reflections).
    """
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    src_mu = src.mean(axis=0)
    dst_mu = dst.mean(axis=0)
    src_c = src - src_mu
    dst_c = dst - dst_mu
    sigma2 = (src_c**2).sum() / n
    H = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float((D * np.diag(S)).sum() / max(sigma2, 1e-12))
    t = dst_mu - s * (R @ src_mu)
    return s, R, t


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
    import h5py
    import pyrender
    import trimesh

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
    # NLF's ``trans`` adds to the right place over the source image) ---
    with h5py.File(str(nlf_h5), "r") as f:
        smplx_result = _build_smplx_at_origin(f, frame_num, center_at_pelvis=False)
        if smplx_result is None:
            logger.warning("No SMPL-X detection at frame %d; returning raw frame.", frame_num)
            return frame
        img_idx = f["img_idx"][:]
        idx = int(np.where(img_idx == frame_num)[0][0])
        # NLF's predicted body translation in image-camera space.
        trans = np.asarray(f["smplx/trans"][idx], dtype=np.float32)  # (3,)
    body_verts, body_faces, body_joints = smplx_result

    # Decide which SMPL-X parts to mask out.
    exclude_parts: list[str] = []
    if wilor_h5 is not None:
        exclude_parts.append("hands")
    if teaser_h5 is not None:
        exclude_parts.append("head")
    body_faces_masked = (
        _get_smplx_masked_faces(body_faces, exclude_parts) if exclude_parts else body_faces
    )

    # --- WiLoR hands aligned to SMPL-X wrist + finger joints ---
    hands_aligned: list[np.ndarray] = []
    mano_face_per_hand: list[np.ndarray] = []
    if wilor_h5 is not None:
        with h5py.File(str(wilor_h5), "r") as f:
            for verts, joints, faces, is_right in _build_mano_hands_local(f, frame_num):
                smplx_hand_idx = (
                    [21] + list(range(40, 55)) if is_right else [20] + list(range(25, 40))
                )
                s, R, t = _umeyama_align(joints[:16], body_joints[smplx_hand_idx])
                hands_aligned.append((s * (verts @ R.T)) + t)
                mano_face_per_hand.append(faces)

    # --- FLAME face aligned to SMPL-X head/jaw/eye joints ---
    face_aligned: tuple[np.ndarray, np.ndarray] | None = None
    if teaser_h5 is not None:
        with h5py.File(str(teaser_h5), "r") as f:
            flame_result = _build_flame_at_origin(f, frame_num)
        if flame_result is not None:
            flame_verts, flame_faces, flame_joints = flame_result
            s, R, t = _umeyama_align(flame_joints[1:5], body_joints[[15, 22, 23, 24]])
            face_aligned = ((s * (flame_verts @ R.T)) + t, flame_faces)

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
    for verts, faces in zip(hands_aligned, mano_face_per_hand):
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


def render_mesh_frame(
    video_path: str | Path,
    h5_path: str | Path,
    frame_num: int,
    focal_length: float = 5000.0,
    model_img_size: int = 256,
) -> np.ndarray:
    """Render a video frame with MANO mesh hand overlays.

    Reconstructs hand mesh vertices from the MANO parameters stored in the
    WiLoR H5 file, then renders them with pyrender/trimesh.  Follows the
    same pipeline as ``signmunculus/wilor_extract/viz_wilor.py``.

    Args:
        video_path: Path to source video.
        h5_path: Path to WiLoR H5 file (must contain ``mano/`` group).
        frame_num: Zero-based frame index.
        focal_length: Base focal length (default 5000, matching WiLoR config).
        model_img_size: WiLoR model crop size (default 256).

    Returns:
        BGR ``(H, W, 3)`` uint8 array with mesh overlay.

    Raises:
        ImportError: If pyrender, trimesh, or smplx is not installed.
        FileNotFoundError: If MANO model data is not found.
    """
    import cv2
    import h5py

    from sltk.visualization.mesh import has_mesh_deps, render_mano_hands

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'signlangtk[mesh-viz]'"
        )

    # Read the video frame (frame-accurate; guards against codec seek snapping)
    cap = cv2.VideoCapture(str(video_path))
    try:
        ret, frame = _read_exact_frame(cap, frame_num)
        if not ret:
            raise ValueError(f"Could not read frame {frame_num} from {video_path}")
    finally:
        cap.release()

    h, w = frame.shape[:2]

    with h5py.File(str(h5_path), "r") as f:
        if "mano" not in f:
            logger.warning("No 'mano' group in H5 — falling back to skeleton overlay")
            dets = _get_detections_for_frame(f, frame_num, "wilor")
            _draw_detections(frame, dets, "wilor")
            return frame

        result = _reconstruct_wilor_for_frame(f, frame_num, w, h, focal_length, model_img_size)

    if result is None:
        return frame

    vertices_list, faces, cam_t_list, fl_render, is_right_list = result
    frame = render_mano_hands(
        frame,
        vertices_list,
        faces,
        cam_t_list,
        focal_length=fl_render,
        is_right_list=is_right_list,
    )
    return frame
