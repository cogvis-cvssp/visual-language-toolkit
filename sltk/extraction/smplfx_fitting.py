"""SMPLFX fitting wrapper for SLTK.

Runs SMPLFX body-model optimisation using outputs from NLF, WiLoR, TEASER,
RTMPose, and (optionally) Video Depth Anything.  Produces optimised SMPL-X
parameters and 3D keypoints that can be consumed by downstream classifiers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _append_h5_datasets(path: Path, datasets: dict[str, np.ndarray]) -> None:
    """Open an existing H5 file and append datasets (creates nested groups as needed)."""
    import h5py

    ck = {"compression": "gzip", "compression_opts": 4}
    with h5py.File(path, "a") as f:
        for name, arr in datasets.items():
            if name in f:
                del f[name]
            parts = name.split("/")
            grp = f
            for part in parts[:-1]:
                grp = grp.require_group(part)
            grp.create_dataset(parts[-1], data=arr.astype(np.float32), **ck)


def _align_smpl_translation(
    transl: torch.Tensor,
    K_old: torch.Tensor,
    K_new: torch.Tensor,
) -> torch.Tensor:
    """Analytically re-align SMPL-X translation from K_old to K_new camera space.

    Ensures the projected body position remains visually consistent when the
    intrinsic matrix is replaced (e.g. by MoGe-estimated intrinsics).

    Args:
        transl: ``(N, 3)`` tensor of original translations.
        K_old: ``(3, 3)`` original intrinsic matrix.
        K_new: ``(3, 3)`` new intrinsic matrix.

    Returns:
        ``(N, 3)`` updated translation tensor.
    """
    fx1, fy1, cx1, cy1 = K_old[0, 0], K_old[1, 1], K_old[0, 2], K_old[1, 2]
    fx2, _fy2, cx2, cy2 = K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]
    t1x, t1y, t1z = transl[:, 0], transl[:, 1], transl[:, 2]
    t2z = t1z * (fx2 / fx1)
    t2x = t1x + (t1z / fx1) * (cx1 - cx2)
    t2y = t1y + (t1z / fy1) * (cy1 - cy2)
    return torch.stack((t2x, t2y, t2z), dim=1)


def _clip_first_dim(x, n: int):
    """Clip the leading (time/frame) dimension of a tensor or array to ``n``."""
    if torch.is_tensor(x):
        return x[:n] if x.ndim >= 1 and x.shape[0] > n else x
    arr = np.asarray(x)
    return arr[:n] if arr.ndim >= 1 and arr.shape[0] > n else x


@dataclass
class SMPLFXFittingConfig:
    """Configuration for SMPLFX optimisation."""

    device: str = "auto"
    max_iters: int = 350
    depth_weight_loss: float = 20.0
    mesh_intersection_weight: float = 20.0
    # SMPL-X / FLAME asset paths. These point at the smplx_optimization
    # smplfx_assets bundle (the authoritative source). model_path is the
    # directory whose smplx/ sub-folder holds SMPLX_NEUTRAL.npz; body_models.py
    # derives the FLAME dir as dirname(model_path)/flame/FLAME_NEUTRAL.pkl, so
    # the trailing slash is required. Leave any of these None to fall back to the
    # bundled-weights / HF-cache resolution below.
    _SMPLFX_ASSETS: ClassVar[str] = (
        "/home/ks0085/Documents/libraries/smplx_optimization/smplfx_assets"
    )
    model_path: str | None = _SMPLFX_ASSETS + "/"
    gender: str = "neutral"  # "neutral", "male", or "female"
    segmentation_path: str | None = _SMPLFX_ASSETS + "/smplx_vert_segmentation.json"
    flame_masks_path: str | None = _SMPLFX_ASSETS + "/FLAME_masks.pkl"
    flame_corr_path: str | None = _SMPLFX_ASSETS + "/SMPL-X__FLAME_vertex_ids.npy"
    # Gently refine the WiLoR hand poses during fitting. The original pipeline
    # does this by default (optimize_hands_lr=1e-5) with MANO anatomical
    # constraints. Set False to freeze hands at the WiLoR init.
    optimize_hands: bool = True
    # Learning rate for hand-pose refinement (kept very small; larger values can
    # degrade the WiLoR hand reconstruction). Also gates hand optimisation in
    # the original (optimize_hands = lr > 0).
    optimize_hands_lr: float = 1e-5
    # Apply MANO anatomical joint-limit constraints during hand refinement.
    hand_constraints: bool = True
    optimize_shape: bool = False
    # Learning rate for SMPL-X betas (body shape); only used when
    # optimize_shape=True.
    betas_lr: float = 1e-4
    optimize_faces: bool = True
    optimize_body_pose: bool = True
    # Per-parameter learning rates for the face (used when optimize_faces=True).
    # Defaults match the original smplx_optimization pipeline.
    jaw_pose_lr: float = 1e-4
    eyelid_params_lr: float = 1e-5
    expression_lr: float = 1e-6
    # Body-shape (betas / FLAME shape) regularisation weight; only active when
    # shape optimisation is enabled. Matches the original's shape_reg_weight.
    shape_reg_weight: float = 1e-2
    # Which NLF-detected person to fit when more than one is found:
    # "largest" (default), "confidence", or an int track index (largest-first).
    # See sltk.extraction.smplfx_deps.h5_adapters.summarize_nlf_persons.
    nlf_person: str | int = "largest"
    chunk_size: int = 700
    lr: float = 1e-2
    min_lr: float = 1e-5
    # ReduceLROnPlateau patience. Matches the original smplx_optimization
    # pipeline (--patience default 5): the LR is only reduced after 5 consecutive
    # non-improving steps. patience=0 collapses the LR to min_lr within ~40-50
    # iters (0.8^50 ~= 1.4e-5), freezing the optimiser far from the optimum.
    scheduler_patience: int = 5
    print_every: int = 15
    verbose: bool = True
    # Warmup: triangulate 3D joints from 2D keypoints (using the SMPL-X depth
    # prior) and run a short 3D-supervised pass to align the body before the main
    # optimisation. Essential for long videos — it locks the gross body pose
    # quickly. Set warmup_iters=0 to disable.
    warmup_iters: int = 50
    # Confidence threshold (RTMPose scores are in [0, 1]) above which a 2D
    # keypoint is triangulated; below it the SMPL-X prior joint is kept.
    warmup_kpt_conf_thr: float = 0.3
    # Loose body-angle regularisation weight (the warmup uses max(0.5, this)).
    angles_reg_weight: float = 0.2
    # Up-weight face keypoints in the 2D reprojection loss (1.0 disables).
    face_weight: float = 2.0
    # Confidence thresholds used to normalise the RTMPose body/hand keypoint
    # weights (normalize_min_{body,hand} in convertMMPoseScores2WeightsOpenPose133)
    # and to gate detection failure. RTMPose scores are in [0, 1]; this matches the
    # reference reoptimize_smplfx run (--body_kpt_thr/--hand_kpt_thr 0.5).
    body_kpt_thr: float = 0.5
    hand_kpt_thr: float = 0.5
    # Border offset (pixels) below which RTM keypoints near the frame edge are
    # zero-weighted (likely out of frame). Matches the reference defaults.
    kpt_border_offset_h: float = 10.0
    kpt_border_offset_w: float = 10.0
    # Drop TEASER face frames whose expression norm exceeds this (matches ref).
    max_expression_norm_teaser: float = 30.0
    # FLAME shape learning rate; only used when OPTIMIZE_FLAME_SHAPE is enabled
    # (off by default, matching the reference).
    flame_shape_lr: float = 1e-4
    # Mesh-intersection speedup: evaluate the (expensive) intersection loss only
    # every K-th iteration after mesh_intersection_warmup_iters. 1 = every
    # iteration (original behaviour, matches the reference reoptimize_smplfx
    # default); higher K is faster with negligible quality loss because
    # penetrations collapse within the first few iterations.
    mesh_intersection_every_k: int = 1
    mesh_intersection_warmup_iters: int = 0

    def __post_init__(self):
        from sltk.utils.device import resolve_device

        self.device = resolve_device(self.device)


class FittingResult(NamedTuple):
    """Result from SMPLFX fitting."""

    smplfx_h5: Path
    num_frames: int


class SMPLFXFitter:
    """Post-processing fitter that optimises SMPLFX from multi-source H5 inputs."""

    name = "smplfx_fitting"

    def __init__(self, config: SMPLFXFittingConfig | None = None) -> None:
        self.config = config or SMPLFXFittingConfig()
        self._resolve_weight_paths()

    def _build_smplx_kwargs_from_params(self, smplx_params: dict) -> dict:
        """Construct SMPLFX kwargs from stored SMPLX params."""
        from .smplfx_deps.utils_smplx import convertSMPLX2SMPLFXKwargs

        cfg = self.config
        betas = smplx_params.get("betas")
        shape = smplx_params.get("shape")
        expression = smplx_params.get("expression")

        num_betas = int(betas.shape[-1]) if isinstance(betas, torch.Tensor) else 10
        num_betas_flame = int(shape.shape[-1]) if isinstance(shape, torch.Tensor) else num_betas
        num_expression = int(expression.shape[-1]) if isinstance(expression, torch.Tensor) else 50

        return convertSMPLX2SMPLFXKwargs(
            {
                "model_path": cfg.model_path,
                "model_type": "smplx",
                "gender": cfg.gender,
                "use_face_contour": False,
                "num_betas": num_betas,
                "num_expression_coeffs": num_expression,
                "use_pca": False,
                "ext": "npz",
                "batch_size": 1,
                "flat_hand_mean": True,
                "use_euler_angles": True,
                "gender_flame": "generic",
                "ext_flame": "pkl",
            },
            num_betas_flame=num_betas_flame,
            # v_mask_path_flame=cfg.flame_masks_path,
            # corr_fname=cfg.flame_corr_path,
        )

    @staticmethod
    def _infer_num_frames(smplx_params: dict) -> int:
        """Infer temporal length from SMPLX parameter tensors."""
        for key in (
            "body_pose",
            "transl",
            "global_orient",
            "expression",
            "jaw_pose",
            "left_hand_pose",
            "right_hand_pose",
        ):
            value = smplx_params.get(key)
            if isinstance(value, torch.Tensor) and value.ndim >= 1:
                return int(value.shape[0])
        return 0

    @staticmethod
    def _body_pose_to_euler(body_pose: torch.Tensor) -> torch.Tensor:
        """Convert a ``(T, 126)`` 6D body pose to ``(T, 63)`` Euler ZYX.

        The optimiser runs in the 6D rotation representation to avoid Euler
        gimbal lock; the rest of the pipeline (arm correction, the
        ``use_euler_angles`` SMPLFX model, the saved H5 schema) expects Euler
        angles. Already-Euler input is passed through unchanged. The conversion
        is exact — every rotation has a ZYX decomposition — so no wrist range is
        lost, unlike optimising directly in Euler.
        """
        if isinstance(body_pose, torch.Tensor) and body_pose.shape[-1] == 21 * 6:
            from .smplfx_deps.maths_utils import six_d_to_euler_pytorch

            return six_d_to_euler_pytorch(body_pose, "ZYX")
        return body_pose

    # ------------------------------------------------------------------
    # Weight resolution
    # ------------------------------------------------------------------

    def _resolve_weight_paths(self) -> None:
        """Auto-resolve model weight paths from the SLTK weights dir."""
        import os

        from sltk.extraction.weights import WEIGHTS_DIR, get_weight_path

        cfg = self.config

        if cfg.model_path is None:
            # Environment variable takes priority (must point to the directory
            # that contains the smplx/ subdirectory, i.e. model_path+'smplx/')
            env_path = os.environ.get("SLTK_SMPLFX_MODEL")
            if env_path:
                cfg.model_path = env_path if env_path.endswith("/") else env_path + "/"
            else:
                # Search bundled weights dir then HF cache for
                # SMPLX_{GENDER}.npz, trying the configured gender first then
                # "neutral" as a universal fallback.
                # Always include the default cache dir (~/.cache/sltk/weights/)
                # so that SLTK_WEIGHTS_DIR overrides for other weights don't
                # hide an SMPLX model the user placed in the standard location.
                from sltk.weights.hub import _DEFAULT_CACHE_DIR, get_cache_dir

                genders_to_try = [cfg.gender]
                if cfg.gender != "neutral":
                    genders_to_try.append("neutral")

                cache_dir = get_cache_dir()
                search_dirs = [WEIGHTS_DIR, cache_dir]
                if cache_dir != _DEFAULT_CACHE_DIR:
                    search_dirs.append(_DEFAULT_CACHE_DIR)

                # Search the canonical body_models/smplx/ layout first, then the
                # legacy smplfx/smplx/ cache layout, for each candidate gender.
                subdirs = [("body_models", "smplx"), ("smplfx", "smplx")]
                resolved = None
                for search_dir in search_dirs:
                    for g in genders_to_try:
                        for parent, child in subdirs:
                            candidate = search_dir / parent / child / f"SMPLX_{g.upper()}.npz"
                            if candidate.exists():
                                resolved = candidate
                                cfg.gender = g
                                break
                        if resolved is not None:
                            break
                    if resolved is not None:
                        break

                if resolved is not None:
                    # SMPLX body_models.py appends 'smplx/' to model_path, so
                    # we need the directory one level above the smplx/ folder.
                    cfg.model_path = str(resolved.parent.parent) + "/"
                else:
                    raise FileNotFoundError(
                        "SMPLX model not found. "
                        "Set SLTK_SMPLFX_MODEL=/path/to/dir/ (the directory "
                        "whose smplx/ sub-folder contains SMPLX_NEUTRAL.npz), "
                        "or place the file at "
                        "~/.cache/sltk/weights/smplfx/smplx/SMPLX_NEUTRAL.npz"
                    )

        if cfg.segmentation_path is None:
            resolved = get_weight_path("smplfx_segmentation")
            if resolved is not None:
                cfg.segmentation_path = str(resolved)
            else:
                print(
                    "smplx_vert_segmentation.json not found – mesh intersection "
                    "loss will be disabled."
                )

        if cfg.flame_masks_path is None:
            resolved = get_weight_path("smplfx_flame_masks")
            if resolved is not None:
                cfg.flame_masks_path = str(resolved)

        if cfg.flame_corr_path is None:
            resolved = get_weight_path("smplfx_flame_corr")
            if resolved is not None:
                cfg.flame_corr_path = str(resolved)

    # ------------------------------------------------------------------
    # Core fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        teaser_h5: str | Path,
        rtm_h5: str | Path,
        nlf_h5: str | Path,
        wilor_h5: str | Path,
        depth_h5: str | Path | None = None,
        output_path: str | Path = ".",
    ) -> FittingResult:
        """Run SMPLFX optimisation.

        Args:
            teaser_h5: Path to TEASER face H5.
            rtm_h5: Path to RTMPose wholebody H5.
            nlf_h5: Path to NLF body H5.
            wilor_h5: Path to WiLoR hands H5.
            depth_h5: Path to per-keypoint depth H5 (optional).
            output_path: Path to output directory.

        Returns:
            ``FittingResult`` with paths and frame count.
        """
        cfg = self.config
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        # -- 1. Load data (faithful port of reference reoptimize_smplfx.getData,
        #       no-slicing branch). The loaders are cross-coupled through the RTM
        #       detections: RTM keypoints give the bounding boxes that select and
        #       interpolate the WiLoR hands and match the TEASER face, and the NLF
        #       body is loaded conditioned on the RTM keypoints. This coupling is
        #       what makes the initialisation (and hence the converged fit) match
        #       the reference; loading each modality independently does not. --
        from .smplfx_deps.extraction_utils import (
            replaceKeypointsWeightsWithHandModelSuccess,
        )
        from .smplfx_deps.h5_processing_ref import (
            getBBsFrom2DPoses,
            h5_load_mano,
            h5_load_smpl,
            load_raw_mano,
            readH5FileFLAME,
            readRTMDetections,
        )
        from .smplfx_deps.out_of_frame_arm_correction import correctBodyArms
        from .smplfx_deps.smplx_smoother_optimizer import SMPLXOptimizer
        from .smplfx_deps.utils import (
            convertMMPoseScores2WeightsOpenPose133,
            euler_angles_to_matrix,
            matrix_to_euler_angles,
        )
        from .smplfx_deps.utils_smplx import (
            SMPLX2DJointMapper,
            convertSMPLX2SMPLFXKwargs,
            getSMPLXhandsConstraints,
            remapIndependentHandToBody,
        )
        from .smplfx_deps.vision3d import intrinsic_matrix_from_field_of_view

        logger.info("Loading WiLoR (raw) from %s", wilor_h5)
        data_wilor, _ = load_raw_mano(str(wilor_h5))

        logger.info("Loading RTMPose detections from %s", rtm_h5)
        data_kpts = readRTMDetections(
            str(rtm_h5),
            zero_weights_out_frame=True,
            offset_h=cfg.kpt_border_offset_h,
            offset_w=cfg.kpt_border_offset_w,
        )

        # RTM-derived bounding boxes (full-face mapper, for the wide index set).
        bbox_mapper = SMPLX2DJointMapper(
            detector_name="rtmp", use_face_contour=True, is_full_face=True
        )
        res_h, res_w = int(data_kpts["resolution"][0]), int(data_kpts["resolution"][1])
        kp = data_kpts["people"]["person_0"]["keypoints"]
        rhands_bb, rhands_bb_valid = getBBsFrom2DPoses(
            kp[..., bbox_mapper.rhand_idxs, :2],
            res_w,
            res_h,
            valid_mask=kp[..., bbox_mapper.rhand_idxs, 2] > cfg.hand_kpt_thr,
            pad_left=0.1,
            pad_top=0.1,
            pad_right=0.1,
            pad_bottom=0.1,
            fix_bottom_to_height=False,
            return_valid=True,
        )
        lhands_bb, lhands_bb_valid = getBBsFrom2DPoses(
            kp[..., bbox_mapper.lhand_idxs, :2],
            res_w,
            res_h,
            valid_mask=kp[..., bbox_mapper.lhand_idxs, 2] > cfg.hand_kpt_thr,
            pad_left=0.1,
            pad_top=0.1,
            pad_right=0.1,
            pad_bottom=0.1,
            fix_bottom_to_height=False,
            return_valid=True,
        )
        logger.info("Loading WiLoR MANO (RTM-matched) ...")
        data_wilor = h5_load_mano(
            data_wilor,
            angle_format="mat",
            conv=None,
            to_torch=True,
            rhand_rtm_bbs=rhands_bb,
            lhand_rtm_bbs=lhands_bb,
            rhand_rtm_valid=rhands_bb_valid,
            lhand_rtm_valid=lhands_bb_valid,
        )
        face_bbs = getBBsFrom2DPoses(
            kp[..., bbox_mapper.face_idxs, :2],
            res_w,
            res_h,
            valid_mask=kp[..., bbox_mapper.face_idxs, 2] > cfg.body_kpt_thr,
            pad_left=0.1,
            pad_top=0.2,
            pad_right=0.1,
            pad_bottom=0.1,
            fix_bottom_to_height=False,
        )
        logger.info("Loading TEASER FLAME from %s", teaser_h5)
        data_teaser = readH5FileFLAME(
            str(teaser_h5),
            median_shape=True,
            to_torch=True,
            jaw_pose="euler",
            conv="ZYX",
            max_expression_norm=cfg.max_expression_norm_teaser,
            num_frames=data_wilor.data["_attrs"]["num_frames"],
            rtm_face_bbs=face_bbs,
        )
        logger.info("Loading NLF body (RTM-matched) from %s", nlf_h5)
        data_nlf = h5_load_smpl(
            str(nlf_h5),
            angle_format="euler",
            conv="ZYX",
            to_torch=True,
            rtm_kpts=kp[..., :2],
            rtm_conf=kp[..., 2] > cfg.body_kpt_thr,
        )

        # -- 2. Assemble the SMPL-X init (mirrors reference core_run) --
        num_frames = data_wilor.data["_attrs"]["num_frames"]
        assert (
            data_nlf.num_frames == num_frames
        ), f"NLF frames {data_nlf.num_frames} != WiLoR frames {num_frames}"
        resolution_hw = list(data_kpts["resolution"])
        kpts_2d = torch.from_numpy(data_kpts["people"]["person_0"]["keypoints"]).float()
        assert kpts_2d.shape[0] == num_frames

        mapper = SMPLX2DJointMapper(
            with_hips=False,
            with_legs=False,
            with_top_feet=False,
            with_mp_main_face=False,
            with_hand_palm=False,
            with_shoulders=True,
            detector_name="rtmp",
            use_face_contour=False,
            is_full_face=False,
        )

        smplx_init = data_nlf.data["smplx"]
        # Raw NLF body pose (Euler ZYX) before the WiLoR wrist remap; the fallback
        # for out-of-frame arm correction after optimisation.
        body_pose_nlf_init = smplx_init["body_pose"].clone()
        # readH5FileFLAME returns dense (num_frames) flame params already scattered
        # to their RTM-matched frames, so copy them straight in.
        for key in data_teaser["flame"].keys():
            smplx_init[key] = data_teaser["flame"][key]

        nlf_attrs = data_nlf.data.get("_attrs", getattr(data_nlf, "meta", {}))
        fps = float(nlf_attrs.get("fps", 25.0))
        smplx_init["body_pose"] = remapIndependentHandToBody(
            data_wilor.data["mano"]["global_orient_r"],
            data_wilor.data["mano"]["global_orient_l"],
            smplx_init["body_pose"],
            smplx_init["global_orient"],
            "rot",
            "euler",
            conv="ZYX",
            filter_wrist=True,
            success_r=data_wilor.data["mano"]["success_r"],
            success_l=data_wilor.data["mano"]["success_l"],
        )
        smplx_init["right_hand_pose"] = matrix_to_euler_angles(
            data_wilor.data["mano"]["right_hand_pose"], "ZYX"
        ).flatten(1, -1)
        smplx_init["left_hand_pose"] = matrix_to_euler_angles(
            data_wilor.data["mano"]["left_hand_pose"], "ZYX"
        ).flatten(1, -1)

        # Single global R/T for the whole (signing) sequence.
        for key in ("betas", "shape", "global_orient", "transl"):
            smplx_init[key] = smplx_init[key].median(0).values[None]

        # -- 4. Keypoint weights (matches reference reoptimize_smplfx.core_run) --
        # Body/hand weights are normalised with a min threshold (the kpt confidence
        # thresholds); face uses a quantile floor. Then the 2D hand keypoints are
        # down-weighted (not zeroed) on frames where the WiLoR hand model failed.
        poses_2d_weights_bin = convertMMPoseScores2WeightsOpenPose133(
            kpts_2d[:, None][..., 2].clone(),
            mapper.face_idxs,
            mapper.hand_idxs,
            mapper.body_idxs,
            low_q_face=0.05,
            high_q_face=0.95,
            low_q_body=None,
            high_q_body=0.95,
            low_q_hand=None,
            high_q_hand=0.95,
            normalize_min_body=cfg.body_kpt_thr,
            normalize_min_hand=cfg.hand_kpt_thr,
        )[..., None]
        poses_2d_weights_bin = replaceKeypointsWeightsWithHandModelSuccess(
            poses_2d_weights_bin,
            mapper.rhand_idxs,
            mapper.lhand_idxs,
            data_wilor.data["mano"]["success_r"],
            data_wilor.data["mano"]["success_l"],
            failed_weight=0.1,
        )

        # -- 5. SMPLX kwargs (matches reference: FLAME mask/corr paths are derived
        # from model_path inside convertSMPLX2SMPLFXKwargs) --
        smplx_kwargs = convertSMPLX2SMPLFXKwargs(
            {
                "model_path": cfg.model_path,
                "model_type": "smplx",
                "gender": "neutral",
                "use_face_contour": False,
                "num_betas": smplx_init["betas"].shape[-1],
                "num_expression_coeffs": smplx_init["expression"].shape[-1],
                "use_pca": False,
                "ext": "npz",
                "batch_size": 1,
                "flat_hand_mean": True,
                "use_euler_angles": True,
            },
            num_betas_flame=smplx_init["shape"].shape[-1],
        )

        # -- 6. Camera intrinsics (fov from NLF, resolution from RTM; matches ref) --
        fov = nlf_attrs.get("fov", 55.0)
        ks = intrinsic_matrix_from_field_of_view(fov, resolution_hw, to_torch=True)[None]
        rts = torch.eye(3, 4)[None]

        # -- 6b. Move the root tilt into the camera extrinsics --
        # global_orient's pinned axes (GLOBAL_ORIENT_ZERO_X / GLOBAL_ORIENT_FIX_Z,
        # both on below) hold the canonical standing-square-to-camera pose. A
        # subject who is genuinely tilted relative to the camera — a seated signer,
        # or a clip shot at a roll (BF3n is rolled ~37 deg) — has nowhere to put
        # that tilt: the wrapper overwrites global_orient's x and z, and with an
        # identity extrinsic the tilt is simply lost. From one view a rigid
        # rotation of the body and the opposite rotation of the camera are
        # indistinguishable, and the extrinsic-rotation gradient is nearly flat, so
        # the optimiser never recovers it on its own — the residual shows up as a
        # 2D error that grows with distance from the image centre (peripheral
        # body/hands blow up, the central face stays fine). Parking the tilt in one
        # shared camera rotation up front — exactly as reference reoptimize_smplfx
        # does — keeps the identical pose while making it recoverable. This matters
        # more than intrinsics refinement, which the reference leaves disabled.
        from .smplfx_deps.utils_smplx import getSMPLXOut

        go = smplx_init["global_orient"]
        go_pinned = go.clone()
        go_pinned[:, 0] = 0.0  # GLOBAL_ORIENT_ZERO_X
        go_pinned[:, 2] = np.pi  # GLOBAL_ORIENT_FIX_Z
        r_body = euler_angles_to_matrix(go.median(0).values, "ZYX")
        r_cam = r_body @ euler_angles_to_matrix(go_pinned.median(0).values, "ZYX").transpose(-1, -2)
        # r_cam @ r_pinned == r_body by construction, so the two configs differ by a
        # constant offset; recover the translation from the vertices rather than
        # re-deriving SMPL-X's root-joint convention by hand.
        probe = {k: (v[:1] if v.shape[0] > 1 else v) for k, v in smplx_init.items()}
        with torch.no_grad():
            verts_before, _ = getSMPLXOut(
                smplx_kwargs, cfg.device, probe, BS=1, run_with_verts=True
            )
            probe["global_orient"] = go_pinned[:1] if go_pinned.shape[0] > 1 else go_pinned
            verts_after, _ = getSMPLXOut(smplx_kwargs, cfg.device, probe, BS=1, run_with_verts=True)
        v_before, v_after = verts_before["vertices"][0].cpu(), verts_after["vertices"][0].cpu()
        t_cam = v_before.mean(0) - (r_cam @ v_after.mean(0))
        rts = torch.cat([r_cam, t_cam[:, None]], dim=-1)[None]
        smplx_init["global_orient"] = go_pinned
        residual = (v_before - (r_cam @ v_after.T).T - t_cam).norm(dim=-1).max()
        assert (
            residual < 1e-3
        ), f"root-tilt transfer changed the pose by {residual * 1000:.2f} mm; must be exact"
        tilt = np.degrees(np.asarray(matrix_to_euler_angles(r_cam, "ZYX")))
        logger.info(
            "Root tilt moved into camera: extrinsic ZYX (deg) %s, pose preserved to %.4f mm",
            tilt.round(2).tolist(),
            residual * 1000,
        )

        # -- 7. Fitting kwargs (mirrors reference reoptimize_smplfx.core_run) --
        # Up-weight face keypoints in the 2D reprojection loss.
        keypoint_weights = None
        if cfg.face_weight != 1.0:
            keypoint_weights = torch.ones(len(mapper.idxs))
            keypoint_weights[mapper.face_subidxs] = cfg.face_weight

        # Vertex-acceleration smoothness (reference --acc_loss_weight default 1e2,
        # --jerk_loss_weight default 0).
        smoothness_terms = [("vertices", "acceleration", 1e2)]

        fitting_kwargs: dict = {
            "smplx_kwargs": smplx_kwargs,
            "smplx_params_init": smplx_init,
            "right_hand_constraints": None,
            "left_hand_constraints": None,
            "K": ks,
            "RT": rts,
            "mapper": mapper,
            "poses_2d": kpts_2d[:, None][:, :, mapper.idxs, :2],
            "poses_2d_weights": poses_2d_weights_bin[:, :, mapper.idxs],
            "device": cfg.device,
            "MAX_ITERS": cfg.max_iters,
            "min_lr": cfg.min_lr,
            "chunk_size": cfg.chunk_size,
            "loss_fn": "huber",
            "optimize_shape": cfg.optimize_shape,
            "optimize_hands": cfg.optimize_hands_lr > 0.0,
            "optimize_smplx_rt": True,
            "OPTIMIZE_RT": True,
            "OPTIMIZE_RT_FIX_CAM_0": False,
            "MESH_INTERSECTION_LOSS_WEIGHT": cfg.mesh_intersection_weight,
            "other_params_init": {},
            "lr": cfg.lr,
            "SMOOTHNESS_TERMS": smoothness_terms,
            "is_smplfx": True,
            "keys": np.arange(len(kpts_2d)),
            "PRINT_EVERY": cfg.print_every,
            "SCHEDULER_PATIENCE": cfg.scheduler_patience,
            "GLOBAL_ORIENT_ZERO_X": True,
            "GLOBAL_ORIENT_FIX_Z": True,
            "body_zero_angles_idxs": [0, 1, 3, 4, 6, 7, 9, 10],
            "LRs": {
                "J_regressor": 0.0,
                "expression": cfg.expression_lr,
                "jaw_pose": cfg.jaw_pose_lr,
                "eyelid_params": cfg.eyelid_params_lr,
                "body_pose": cfg.lr,
                "right_hand_pose": cfg.optimize_hands_lr,
                "left_hand_pose": cfg.optimize_hands_lr,
                "shape": cfg.flame_shape_lr,
                "betas": cfg.betas_lr,
            },
            # B-spline control frames (reference default; the copied optimizer
            # pre-fits the decoder so it reproduces the init exactly).
            "are_control_points": True,
            "REG_NORM_EXPRESSION_W": 0,
            "BETA_REG_W": cfg.shape_reg_weight,
            "USE_SIGMOID_ACTIVATION": False,
            "spacing": 3,
            "APPLY_SMOOTHNESS_ON_CP": True,
            "apply_constraints_before_decode": False,
            "ANGLES_REG_W": cfg.angles_reg_weight,
            "body_angles_reg": None,
            "body_angles_reg_weight": 0.0,
            "BODY_ANGLES_REG_JOINT_WEIGHTS": None,
            "ANGLES_REG_IDXS": [2, 5, 8, 11, 12, 13, 14],
            "OPTIMIZE_FLAME_SHAPE": False,
            "body_constraints": None,
            "is_single_smplx_rt": True,
            "poses_3d": None,
            "OPTIMIZE_FACES": cfg.optimize_faces,
            "IS_BODY_POSE_6D": True,
            "OPTIMIZE_BODY_POSE": cfg.optimize_body_pose,
            "depths": None,
            "depths_mask": None,
            "DEPTH_LOSS_WEIGHT": 0.0,
            "z_3d": None,
            "Z_3D_LOSS_WEIGHT": 0.0,
            "MAX_TIME_MINUTES": -1,
            "keypoint_weights": keypoint_weights,
            "FULL_BODY": False,
            "MESH_INTERSECTION_EVERY_K": cfg.mesh_intersection_every_k,
            "MESH_INTERSECTION_WARMUP_ITERS": cfg.mesh_intersection_warmup_iters,
        }

        # -- 7b. Hand refinement constraints --
        # When refining hand poses, add MANO anatomical joint-limit constraints
        # (matches the original). Without them, unconstrained hand optimisation
        # can degrade the WiLoR hand reconstruction.
        if cfg.optimize_hands and cfg.hand_constraints:
            constraints_right_hand, constraints_left_hand = getSMPLXhandsConstraints(
                is_conservative_pinky=False,
                roll_eps=0.0,
                flat_hand_mean=smplx_kwargs["flat_hand_mean"],
                device=cfg.device,
                relaxed=True,
            )
            fitting_kwargs["right_hand_constraints"] = constraints_right_hand
            fitting_kwargs["left_hand_constraints"] = constraints_left_hand

        # -- 8. Depth supervision --
        if depth_h5 is not None and cfg.depth_weight_loss > 0:
            logger.info("Loading depth data from %s", depth_h5)
            from .smplfx_deps.h5_adapters import load_depth_for_fitting

            depths_data = load_depth_for_fitting(depth_h5)
            depths = _clip_first_dim(depths_data["person_0"]["depths"], num_frames)
            depths_mask = _clip_first_dim(depths_data["person_0"]["depths_mask"], num_frames)
            fitting_kwargs["depths"] = depths[:, mapper.idxs][:, None]
            fitting_kwargs["depths_mask"] = depths_mask[:, mapper.idxs][:, None]
            fitting_kwargs["DEPTH_LOSS_WEIGHT"] = cfg.depth_weight_loss

            # Override K with MoGe-estimated intrinsics when available
            attrs = depths_data.get("attrs", {})
            if "focal_x" in attrs:
                logger.info("Using MoGe-estimated camera intrinsics from depth H5.")
                ks_nlf = ks.clone()  # save original FOV-based K
                ks[0, 0, 0] = float(attrs["focal_x"])
                ks[0, 1, 1] = float(attrs["focal_y"])
                ks[0, 0, 2] = float(attrs["pp_x"])
                ks[0, 1, 2] = float(attrs["pp_y"])
                fitting_kwargs["K"] = ks
                smplx_init["transl"] = _align_smpl_translation(
                    smplx_init["transl"], ks_nlf[0], ks[0]
                )

        elif cfg.depth_weight_loss > 0:
            logger.warning("Depth weight > 0 but no depth H5 provided – depth loss disabled.")

        # -- 8b. Warmup: triangulate 3D joints and pre-align the body --
        if cfg.warmup_iters > 0:
            logger.info(
                "Running SMPLFX warmup (%d iters) to pre-align the body...",
                cfg.warmup_iters,
            )
            warmup_lr = self._run_warmup(
                smplx_init=smplx_init,
                smplx_kwargs=smplx_kwargs,
                mapper=mapper,
                kpts_2d=kpts_2d,
                poses_2d_weights_bin=poses_2d_weights_bin,
                ks=fitting_kwargs["K"],
                rts=rts,
                keypoint_weights=keypoint_weights,
                num_frames=num_frames,
            )
            # Continue the main optimisation from the warmup's adapted LR.
            fitting_kwargs["lr"] = warmup_lr
            fitting_kwargs["LRs"]["body_pose"] = warmup_lr

        # -- 9. Run optimisation --
        logger.info("Starting SMPLFX optimisation (%d iters)...", cfg.max_iters)
        fitter = SMPLXOptimizer(**fitting_kwargs)
        optimized_smplx, optimized_others = fitter.optimize()

        # Body pose is optimised in 6D; convert back to Euler ZYX for the arm
        # correction, the SMPLFX forward passes and the saved H5 schema.
        optimized_smplx["body_pose"] = self._body_pose_to_euler(optimized_smplx["body_pose"])

        # -- 9b. Out-of-frame arm correction --
        # Where the hand model and/or 2D keypoints fail (typically arms leaving
        # the camera frame) the optimiser under-constrains the wrist/elbow, so
        # replace those rotations with interpolated / NLF-init values.
        logger.info("Applying out-of-frame arm correction.")
        poses_2d_weights_flat = poses_2d_weights_bin.squeeze(1).squeeze(-1)  # (T, 133)
        optimized_smplx["body_pose"] = correctBodyArms(
            mapper,
            poses_2d_weights_flat,
            optimized_smplx["body_pose"],
            torch.as_tensor(data_wilor.data["mano"]["success_r"], dtype=torch.bool),
            torch.as_tensor(data_wilor.data["mano"]["success_l"], dtype=torch.bool),
            body_pose_init=body_pose_nlf_init.to(optimized_smplx["body_pose"].device),
            conv="ZYX",
        )

        # -- 10. Save everything into one H5 --
        self._save_keypoints_h5(
            smplx_kwargs, optimized_smplx, optimized_others, Path(output_path), cfg.device, fps=fps
        )
        logger.info("Saved SMPLFX results to %s", output_path)

        return FittingResult(
            smplfx_h5=Path(output_path),
            num_frames=num_frames,
        )

    def export_from_optimised(
        self,
        optimised_pt: str | Path,
        output_h5: str | Path,
        fps: float = 25.0,
    ) -> FittingResult:
        """Export SMPLFX keypoints/features from an existing optimised .pt file.

        Args:
            optimised_pt: Path to ``smplfx_optimised.pt``.
            output_h5: Output path for ``body_smplfx.h5``.
            fps: Frame rate to embed in the output H5 attrs.

        Returns:
            ``FittingResult`` with regenerated H5 and optional location features.
        """
        optimised_path = Path(optimised_pt)
        output_h5_path = Path(output_h5)
        output_h5_path.parent.mkdir(parents=True, exist_ok=True)

        if not optimised_path.exists():
            raise FileNotFoundError(f"Optimised SMPLFX file not found: {optimised_path}")

        payload = torch.load(
            str(optimised_path),
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(payload, dict) and "smplx" in payload:
            smplx_params = payload["smplx"]
        elif isinstance(payload, dict):
            smplx_params = payload
        else:
            raise TypeError("Unsupported optimised SMPLFX payload type: " f"{type(payload)}")
        if not isinstance(smplx_params, dict):
            raise TypeError("Expected dict for smplx params, got " f"{type(smplx_params)}")

        smplx_kwargs = self._build_smplx_kwargs_from_params(smplx_params)
        others = payload.get("others", {}) if isinstance(payload, dict) else {}
        self._save_keypoints_h5(
            smplx_kwargs=smplx_kwargs,
            smplx_params=smplx_params,
            others=others,
            output_path=output_h5_path,
            device=self.config.device,
            fps=fps,
        )
        num_frames = self._infer_num_frames(smplx_params)
        return FittingResult(
            smplfx_h5=output_h5_path,
            num_frames=num_frames,
        )

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def _run_warmup(
        self,
        smplx_init: dict,
        smplx_kwargs: dict,
        mapper,
        kpts_2d: torch.Tensor,
        poses_2d_weights_bin: torch.Tensor,
        ks: torch.Tensor,
        rts: torch.Tensor,
        keypoint_weights,
        num_frames: int,
    ) -> float:
        """Triangulate 3D joints and run a short 3D-supervised warmup pass.

        The body pose, global orientation and translation in ``smplx_init`` are
        updated **in place** with the warmup result (Euler body pose, ready for
        the main Euler-based optimisation). Other parameters are left untouched.

        Args:
            smplx_init: SMPL-X init dict (mutated in place for the 3 pose keys).
            smplx_kwargs: SMPL-X model constructor kwargs.
            mapper: ``SMPLX2DJointMapper`` providing joint index mappings.
            kpts_2d: ``(T, 133, 3)`` pixel-space 2D keypoints + confidence.
            poses_2d_weights_bin: ``(T, 1, 133, 1)`` normalised keypoint weights.
            ks: ``(1, 3, 3)`` camera intrinsics.
            rts: ``(1, 3, 4)`` camera extrinsics.
            keypoint_weights: optional per-keypoint reprojection weights.
            num_frames: temporal length ``T``.

        Returns:
            The adapted body-pose learning rate to seed the main optimisation.
        """
        from .smplfx_deps.smplx_smoother_optimizer import SMPLXOptimizer
        from .smplfx_deps.triangulation import triangulate_one_camera

        cfg = self.config
        device = cfg.device

        # Warmup gets its own copy; only the pose keys are copied back afterwards.
        smplx_init_warmup = {k: v.clone() for k, v in smplx_init.items()}

        # Lift 2D keypoints to 3D using the SMPL-X prior for depth.
        P = (ks @ rts).to(device)
        joints_3d = triangulate_one_camera(
            P,
            kpts_2d[:, None, mapper.idxs, :2].to(device),
            kpts_2d[:, None, mapper.idxs, 2].to(device),
            cfg.body_kpt_thr,
            smplx_kwargs,
            smplx_init_warmup,
            mapper.smplx_idxs,
        )

        warmup_kwargs: dict = {
            "smplx_kwargs": smplx_kwargs,
            "smplx_params_init": smplx_init_warmup,
            "right_hand_constraints": None,
            "left_hand_constraints": None,
            "K": ks,
            "RT": rts,
            "mapper": mapper,
            "poses_2d": kpts_2d[:, None][:, :, mapper.idxs, :2],
            "poses_2d_weights": poses_2d_weights_bin[:, :, mapper.idxs],
            "device": device,
            "MAX_ITERS": cfg.warmup_iters,
            "min_lr": cfg.min_lr,
            "chunk_size": 2000,
            "loss_fn": "huber",
            "optimize_shape": False,
            "optimize_hands": False,
            "optimize_smplx_rt": True,
            "OPTIMIZE_RT": False,
            "OPTIMIZE_RT_FIX_CAM_0": False,
            "MESH_INTERSECTION_LOSS_WEIGHT": 0.0,
            "other_params_init": {},
            "lr": cfg.lr,
            "SMOOTHNESS_TERMS": [],
            "is_smplfx": True,
            "keys": np.arange(num_frames),
            "PRINT_EVERY": cfg.print_every,
            "SCHEDULER_PATIENCE": 1,
            "GLOBAL_ORIENT_ZERO_X": True,
            "GLOBAL_ORIENT_FIX_Z": True,
            "body_zero_angles_idxs": [0, 1, 3, 4, 6, 7, 9, 10],
            "LRs": {"body_pose": cfg.lr},
            "are_control_points": True,
            "REG_NORM_EXPRESSION_W": 0,
            "BETA_REG_W": 0.0,
            "USE_SIGMOID_ACTIVATION": False,
            "spacing": 3,
            "APPLY_SMOOTHNESS_ON_CP": True,
            "apply_constraints_before_decode": False,
            "ANGLES_REG_W": max(5e-1, cfg.angles_reg_weight),
            "ANGLES_REG_IDXS": [2, 5, 8, 11, 12, 13, 14],
            "OPTIMIZE_FLAME_SHAPE": False,
            "body_constraints": None,
            "is_single_smplx_rt": True,
            "poses_3d": joints_3d,
            "poses_3d_weights": poses_2d_weights_bin[:, 0, mapper.idxs],
            "OPTIMIZE_FACES": False,
            # 6D rotation to avoid Euler gimbal lock (see main fitting note).
            "IS_BODY_POSE_6D": True,
            "OPTIMIZE_BODY_POSE": True,
            "depths": None,
            "depths_mask": None,
            "DEPTH_LOSS_WEIGHT": 0.0,
            "z_3d": None,
            "Z_3D_LOSS_WEIGHT": 0.0,
            "MAX_TIME_MINUTES": -1,
            "keypoint_weights": keypoint_weights,
        }

        warmup_fitter = SMPLXOptimizer(**warmup_kwargs)
        optimized_smplx, optimized_others = warmup_fitter.optimize()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if optimized_smplx is None:
            logger.warning("Warmup did not converge – using original init and LR.")
            return cfg.lr

        for key in ("body_pose", "global_orient", "transl"):
            if key in optimized_smplx:
                value = optimized_smplx[key]
                if key == "body_pose":
                    # Warmup also optimises in 6D; hand Euler back to the main pass.
                    value = self._body_pose_to_euler(value)
                smplx_init[key] = value.to(smplx_init[key].device)

        final_lr = optimized_others.get("final_lr", {}).get("body_pose", cfg.lr)
        return max(8e-4, float(final_lr))

    # ------------------------------------------------------------------
    # Extract and save 3D joints
    # ------------------------------------------------------------------

    @staticmethod
    def _save_keypoints_h5(
        smplx_kwargs: dict,
        smplx_params: dict,
        others: dict,
        output_path: Path,
        device: str = "auto",
        fps: float = 25.0,
    ) -> None:
        """Run SMPLFX forward passes and save everything into one H5.

        Writes a canonical schema-2 detection H5 (readable via
        ``load_detections``) containing:
        - ``keypoints_3d`` ``(T, 1, J, 3)`` — camera-space SMPL-X joints
        - ``params/smplx/*`` — optimised SMPL-X parameters ``(T, 1, ...)``
        - ``location_features`` ``(T, 1268, 3)`` — 127 joints + 1141 sampled
          vertices for the location classifier (if vertex forward succeeds)
        - ``camera/RTs`` ``(T, 3, 4)`` — optimised camera extrinsics (if present)

        Args:
            smplx_kwargs: Model constructor arguments.
            smplx_params: Optimised parameter dict.
            others: Extra optimiser outputs (``RTs``, etc.).
            output_path: Where to write the H5 file.
            device: Torch device for the forward pass.
            fps: Frame rate to embed in the H5 attrs.
        """
        from sltk.io import save_detections

        from .smplfx_deps.utils_smplx import getSMPLXOut

        with torch.no_grad():
            out_camera, _model = getSMPLXOut(
                smplx_kwargs,
                device,
                smplx_params,
                BS=512,
                run_with_verts=False,
            )

        joints_3d = out_camera["joints"].cpu().numpy()  # (T, J, 3)
        T, J = joints_3d.shape[:2]

        # Reshape each optimised SMPL-X param to (T, 1, ...) for save_detections.
        # Constant params (shape[0]==1, e.g. betas / global_orient / transl after
        # median) are broadcast to T before adding the detection axis.
        params_2d: dict[str, np.ndarray] = {}
        for key, val in smplx_params.items():
            arr = (
                val.detach().cpu().numpy()
                if torch.is_tensor(val)
                else np.asarray(val, dtype=np.float32)
            )
            if arr.ndim == 0:
                continue
            if arr.shape[0] == 1:
                arr = np.broadcast_to(arr, (T, *arr.shape[1:])).copy()
            if arr.shape[0] == T:
                params_2d[f"smplx/{key}"] = arr[:, np.newaxis]  # (T, 1, ...)

        save_detections(
            output_path,
            valid=np.ones((T, 1), dtype=bool),
            fps=fps,
            extractor="smplfx_fitting",
            keypoint_format=f"smplx_{J}",
            keypoints_3d=joints_3d[:, np.newaxis],  # (T, 1, J, 3)
            params=params_2d or None,
            extra_attrs={"num_joints": J},
        )

        # location_features: 127 body-centred joints → (T, 127, 3)
        try:
            body_centred_params = {
                k: v for k, v in smplx_params.items() if k not in {"transl", "global_orient"}
            }
            with torch.no_grad():
                out_body_centred, _ = getSMPLXOut(
                    smplx_kwargs,
                    device,
                    body_centred_params,
                    BS=512,
                    run_with_verts=False,
                )
            joints = out_body_centred.get("joints")
            if joints is None:
                raise ValueError("SMPLFX body-centred output missing joints.")

            n_frames = int(joints.shape[0])
            if int(joints.shape[1]) < 127:
                pad = torch.zeros(
                    n_frames,
                    127 - int(joints.shape[1]),
                    3,
                    device=joints.device,
                    dtype=joints.dtype,
                )
                location_features = torch.cat([joints, pad], dim=1)
            else:
                location_features = joints[:, :127, :]

            _append_h5_datasets(
                output_path,
                {
                    "location_features": location_features.float().cpu().numpy(),
                },
            )
            logger.info(
                "Saved location_features %s into %s", tuple(location_features.shape), output_path
            )
        except Exception as exc:
            logger.warning("location_features not saved (%s).", exc)

        # Camera params from the optimiser (if present)
        cam_datasets = {}
        rts = others.get("RTs")
        if rts is not None:
            try:
                cam_datasets["camera/RTs"] = (
                    rts.detach().float().cpu().numpy()
                    if torch.is_tensor(rts)
                    else np.asarray(rts, dtype=np.float32)
                )
            except Exception as exc:
                logger.warning("camera/RTs not saved (%s).", exc)
        input_kwargs = others.get("input_kwargs", {})
        K = input_kwargs.get("K")
        if K is not None:
            try:
                K_np = (
                    K.detach().float().cpu().numpy()
                    if torch.is_tensor(K)
                    else np.asarray(K, dtype=np.float32)
                )
                # K may be (1, 3, 3) — store as (3, 3)
                cam_datasets["camera/K"] = K_np.squeeze(0) if K_np.ndim == 3 else K_np
            except Exception as exc:
                logger.warning("camera/K not saved (%s).", exc)
        if cam_datasets:
            _append_h5_datasets(output_path, cam_datasets)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release GPU resources."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> SMPLFXFitter:
        return self

    def __exit__(self, *_) -> None:
        self.close()
