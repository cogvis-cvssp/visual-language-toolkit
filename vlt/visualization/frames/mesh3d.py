"""3D mesh reconstruction and composite overlay rendering on video frames.

Loads and caches MANO / SMPL-X / FLAME models, reconstructs per-frame meshes
from extractor H5 params, and overlays them on the source video frame
(individually or layered with body-part masking).
"""

from __future__ import annotations

import inspect

# chumpy uses inspect.getargspec (removed in Python 3.12) AND deprecated NumPy type
# aliases (removed in NumPy 1.24), so the real package cannot be imported on modern
# environments.  Pre-register our stub in sys.modules so that when smplx triggers a
# pickle.load of a MANO .pkl file, Python resolves 'chumpy' to the stub instead of
# trying (and failing) to import the installed-but-broken real package.
import sys as _sys
from collections import namedtuple
from pathlib import Path

import numpy as np

from vlt.visualization.frames._common import _read_exact_frame, logger
from vlt.visualization.frames.overlay import _draw_detections, _get_detections_for_frame

if "chumpy" not in _sys.modules:
    try:
        import chumpy as _chumpy  # noqa: F401
    except (ImportError, AttributeError):
        from vlt.extraction.wilor_deps import chumpy_stub as _chumpy_stub

        _sys.modules["chumpy"] = _chumpy_stub

# Keep the inspect shim as a belt-and-suspenders guard for any code path where
# chumpy is imported before this module is loaded.
if not hasattr(inspect, "getargspec"):
    _ArgSpec = namedtuple("_ArgSpec", ["args", "varargs", "keywords", "defaults"])

    def _getargspec(func):
        s = inspect.getfullargspec(func)
        return _ArgSpec(s.args, s.varargs, s.varkw, s.defaults)

    inspect.getargspec = _getargspec  # type: ignore[attr-defined]


def _open_legacy_h5(path):
    """Lazy indirection to avoid an import cycle (vlt.io <-> vlt.visualization)."""
    from vlt.io.detections import open_legacy_h5

    return open_legacy_h5(path)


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
    ``vlt/weights/body_models/mano/`` or ``~/.cache/vlt/weights/body_models/mano/``
    (with the legacy ``wilor/mano_data/`` layout as a fallback), and honours
    the ``VLT_MANO_DIR`` environment variable.
    """
    key = "right" if is_right else "left"
    if key in _MANO_MODEL_CACHE:
        return _MANO_MODEL_CACHE[key]

    import os

    from smplx import MANOLayer

    # Find the MANO data directory. Canonical layout is body_models/mano/;
    # the legacy wilor/mano_data/ layout is kept as a fallback.
    _bundled = Path(__file__).resolve().parent.parent.parent / "weights"
    _cache = Path.home() / ".cache" / "vlt" / "weights"
    _env_mano = os.environ.get("VLT_MANO_DIR")
    candidates = [
        Path(_env_mano) if _env_mano else None,
        _bundled / "body_models" / "mano",
        _cache / "body_models" / "mano",
        _bundled / "wilor" / "mano_data",
        _cache / "wilor" / "mano_data",
    ]
    # The gated MANO model file we actually need (smplx asserts on its presence
    # with a cryptic message). Select the first candidate dir that *contains*
    # it, not merely one that exists — the dir may hold only the non-gated
    # extras (mano_mean_params.npz / selected_hand_ver.npy) that auto-download.
    mano_pkl = "MANO_RIGHT.pkl" if is_right else "MANO_LEFT.pkl"
    mano_dir = None
    for c in candidates:
        if c is not None and (c / mano_pkl).exists():
            mano_dir = c
            break
    if mano_dir is None:
        target = _cache / "body_models" / "mano"
        raise FileNotFoundError(
            f"MANO model files ({mano_pkl}) not found. The MANO hand model is "
            "license-gated and cannot be auto-downloaded.\n"
            "\n"
            "To download:\n"
            "  1. Register and sign in at https://mano.is.tue.mpg.de\n"
            "  2. Download 'Models & Code' and extract MANO_LEFT.pkl and "
            "MANO_RIGHT.pkl\n"
            f"  3. Place both files in: {target}\n"
            "     (or set VLT_MANO_DIR=/path/to/dir containing the .pkl files)\n"
            "\n"
            "The non-gated extras (mano_mean_params.npz, selected_hand_ver.npy) "
            "download automatically; only the two .pkl models need this manual step."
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

    from vlt.extraction.weights import get_weight_path

    smplx_path = get_weight_path("nlf_smplx")
    if smplx_path is None:
        raise FileNotFoundError(
            "SMPL-X neutral model not found (SMPLX_NEUTRAL.npz).\n"
            "\n"
            "Download steps:\n"
            "  1. Register at https://smpl-x.is.tue.mpg.de\n"
            "  2. Download 'SMPL-X Models' and extract SMPLX_NEUTRAL.npz\n"
            "  3. Place the file at:\n"
            "       ~/.cache/vlt/weights/body_models/smplx/SMPLX_NEUTRAL.npz\n"
            "     or point to it via:\n"
            "       export VLT_NLF_SMPLX=/path/to/SMPLX_NEUTRAL.npz\n"
            "\n"
        )

    # The external smplx lib resolves its auxiliary files (SMPLX_to_J14.pkl,
    # smplx_vert_segmentation.json) relative to the model dir as
    # ``<models_root>/<NAME>`` — i.e. one level above the ``smplx/`` folder. Pass
    # the models-root dir (parent of ``smplx/``) so those files, replicated there
    # by the weights-cache migration, are found and the J14 regressor / vertex
    # mask load without warnings. Fall back to the raw file path for a
    # non-standard layout (e.g. a custom VLT_NLF_SMPLX outside a smplx/ dir).
    smplx_path = Path(smplx_path)
    if smplx_path.parent.name == "smplx":
        model_path = str(smplx_path.parent.parent)
    else:
        model_path = str(smplx_path)

    model = smplx_lib.create(
        model_path=model_path,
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

    from vlt.extraction.teaser_deps.flame.processor import FLAMEProcessor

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
    person_id: int | None = None,
) -> tuple | None:
    """Reconstruct WiLoR MANO meshes for a single frame from an open H5 file.

    When ``person_id`` is given (or ``primary_person_id`` is stored in H5
    attrs), only hands assigned to that person are rendered.  If no tracking
    data is present all hands for the frame are rendered (original behaviour).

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

    # When a specific person_id is requested, filter to only their hands.
    # person_id=None means show all hands (default for single-extractor viz).
    if person_id is not None and "person_id" in f:
        pid_arr = np.asarray(f["person_id"][:])
        mask = mask & (pid_arr == person_id)
        if not mask.any():
            return None  # requested person has no hands this frame

    global_orient = np.array(f["mano/global_orient"][:], dtype=np.float32)[mask]
    hand_pose = np.array(f["mano/hand_pose"][:], dtype=np.float32)[mask]
    betas = np.array(f["mano/betas"][:], dtype=np.float32)[mask]
    cam = np.array(f["cam"][:], dtype=np.float32)[mask]
    bboxes = np.array(f["bboxes"][:], dtype=np.float32)[mask]
    right_flags = f["right"][:][mask]

    # Extraction resolution — used to map stored pixel coordinates into render
    # space.  Two conventions exist in H5 files:
    #   - New canonical files (schema_version=2): stored as (H, W)
    #   - Old legacy files (schema_version<2): stored as (W, H)
    # We resolve the ambiguity by matching the orientation of the render frame:
    # the larger stored value is assigned to whichever render axis is larger.
    ext_res = f.attrs.get("resolution")
    if ext_res is not None:
        r0, r1 = float(ext_res[0]), float(ext_res[1])
        if img_w >= img_h:
            ext_w, ext_h = max(r0, r1), min(r0, r1)  # landscape render
        else:
            ext_w, ext_h = min(r0, r1), max(r0, r1)  # portrait render
    else:
        ext_w, ext_h = float(img_w), float(img_h)

    # Scale factors for mapping extraction-space pixel coords to render space.
    scale_x = img_w / ext_w if ext_w > 0 else 1.0
    scale_y = img_h / ext_h if ext_h > 0 else 1.0

    # Use a single focal length computed from the render frame size; the camera
    # model is expressed relative to the render image, not the extraction image.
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
        # Map bbox from extraction pixel space to render pixel space.
        cx = (x1 + x2) / 2.0 * scale_x
        cy = (y1 + y2) / 2.0 * scale_y
        box_size = _compute_box_size((x2 - x1) * scale_x, (y2 - y1) * scale_y)

        cam_s, cam_tx, cam_ty = cam[i]
        bs = box_size * cam_s + 1e-9
        cam_tz = 2 * fl_render / bs
        cam_tx_full = (2 * (cx - img_w / 2.0) / bs) + cam_tx
        cam_ty_full = (2 * (cy - img_h / 2.0) / bs) + cam_ty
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
    person_id: int | None = None,
) -> tuple | None:
    """Reconstruct SMPL-X body mesh for a single frame from an open NLF H5 file.

    When ``person_id`` is given, selects the detection whose ``person_id``
    matches — useful after person tracking has been run.  Falls back to the
    first detection when no match is found or ``person_id`` is not provided.
    If the H5 has a ``primary_person_id`` attribute and ``person_id`` is None,
    the primary person is selected automatically.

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

    # When a specific person_id is requested, select that person's detection.
    # person_id=None means take the first detection (default for single-extractor viz).
    if person_id is not None and "person_id" in f:
        pid_arr = np.asarray(f["person_id"][:])
        frame_pids = pid_arr[mask]
        matches = np.where(frame_pids == person_id)[0]
        if len(matches) > 0:
            idx = int(np.where(mask)[0][matches[0]])
        else:
            return None  # requested person not visible this frame
    else:
        # Fallback: first detection for this frame.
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
    from vlt.io.detections import select_teaser_group

    f = select_teaser_group(h5_file)

    # Locate this frame's detection row. Prefer the per-detection frame-number
    # index (``successful_frames`` / ``img_idx``): this is what BOTH the legacy
    # TEASER layout and the canonical schema (served through ``open_legacy_h5``)
    # expose. Only the older legacy files also carry the ``frame_idx`` (T, 2)
    # ``[start, count]`` sparse table, so fall back to it but do not require it —
    # requiring it silently dropped faces once TEASER moved to the canonical
    # schema (which has no ``frame_idx``).
    if "successful_frames" in f:
        successful = f["successful_frames"][:]
        det_mask = successful == frame_num
        if not det_mask.any():
            return None
        idx = int(np.where(det_mask)[0][0])
    elif "frame_idx" in f:
        frame_idx = f["frame_idx"][:]
        if frame_num >= len(frame_idx):
            return None
        start_idx, count = frame_idx[frame_num]
        if start_idx < 0 or count == 0:
            return None
        idx = int(start_idx)
    else:
        print(
            "Warning: TEASER H5 file has no 'successful_frames' or 'frame_idx'; cannot locate frame."
        )
        return None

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

    if "cam" not in f or "boxes" not in f:
        raise KeyError(
            "TEASER H5 is missing 'cam' or 'boxes'.  This happens when the file was extracted "
            "with an older version of VLT that had a frame_idx count=1 bug for multi-face frames, "
            "causing these arrays to be dropped from the canonical schema.  "
            "Re-extract the video with the current version of VLT to fix this."
        )

    cam = np.array(f["cam"][idx], dtype=np.float32)  # (3,) [scale, tx, ty]
    boxes = np.array(f["boxes"][idx], dtype=np.float32)  # (4,) [x1, y1, x2, y2]

    # Reconstruct vertices via FLAMEProcessor
    try:
        proc = _get_flame_processor(device="cpu")
        result = proc.reconstruct_from_params(flame_params)
    except FileNotFoundError:
        raise ValueError(
            "FLAME model weights not found — cannot reconstruct face mesh.\n"
            "\n"
            "The FLAME generic model (generic_model.pkl) requires registration:\n"
            "  1. Register at https://flame.is.tue.mpg.de\n"
            "  2. Download the FLAME 2020 model archive and extract generic_model.pkl\n"
            "  3. Download the FLAME Vertex Masks archive and extract FLAME_masks.pkl\n"
            "  4. Place both files at:\n"
            "       ~/.cache/vlt/weights/body_models/flame/generic_model.pkl\n"
            "       ~/.cache/vlt/weights/body_models/flame/FLAME_masks.pkl\n"
            "     or point to the containing directory via:\n"
            "       export VLT_FLAME_ASSETS_DIR=/path/to/flame/\n"
            "\n"
            "The eyelid/landmark files (l_eyelid.npy etc.) auto-download with:\n"
            "       vlt extract teaser video.mp4 -o face.h5"
        )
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
    person_id: int | None = None,
) -> np.ndarray:
    """Render composite 3D mesh overlays on a video frame.

    Supports rendering SMPL-X body, FLAME face, and MANO hands individually
    or in combination with proper body-part masking.

    When person tracking has been run (``write_person_ids`` was called after
    extraction), the H5 files carry a ``primary_person_id`` attribute that is
    used automatically to select which person to render.  Pass ``person_id``
    explicitly to override this, or to select a specific non-primary person.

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
        person_id: Explicit person ID to render.  If ``None``, reads
            ``primary_person_id`` from H5 attrs (set by person tracking).
            If neither is available, renders all persons / first detection.

    Returns:
        BGR ``(H, W, 3)`` uint8 array with mesh overlay.
    """
    import cv2

    from vlt.visualization.mesh import (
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
            "Install with: pip install 'visual-language-toolkit[mesh-viz]'"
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

    # Resolve effective person_id: explicit arg > primary_person_id from H5 attrs.
    # We read attrs from the NLF H5 (most reliable source after tracking).
    effective_pid = person_id
    if effective_pid is None and nlf_h5 is not None:
        try:
            import h5py as _h5py

            with _h5py.File(str(nlf_h5), "r") as _hf:
                if "primary_person_id" in _hf.attrs:
                    effective_pid = int(_hf.attrs["primary_person_id"])
        except Exception:
            pass

    # Layer 1: SMPL-X body (back)
    if need_smplx:
        with _open_legacy_h5(nlf_h5) as f:
            smplx_result = _reconstruct_smplx_for_frame(
                f, frame_num, w, h, fov, person_id=effective_pid
            )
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
        with _open_legacy_h5(teaser_h5) as f:
            teaser_result = _reconstruct_teaser_for_frame(f, frame_num, w, h)
        if teaser_result is not None:
            verts, faces, cam_t, fl = teaser_result
            frame = render_flame_face(frame, [verts], faces, [cam_t], focal_length=fl)

    # Layer 3: MANO hands (front)
    if need_wilor:
        with _open_legacy_h5(wilor_h5) as f:
            wilor_result = _reconstruct_wilor_for_frame(
                f,
                frame_num,
                w,
                h,
                wilor_focal_length,
                wilor_model_img_size,
                person_id=effective_pid,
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

    from vlt.visualization.mesh import has_mesh_deps, render_mano_hands

    if not has_mesh_deps():
        raise ImportError(
            "Mesh rendering requires pyrender and trimesh. "
            "Install with: pip install 'visual-language-toolkit[mesh-viz]'"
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

    with _open_legacy_h5(h5_path) as f:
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
