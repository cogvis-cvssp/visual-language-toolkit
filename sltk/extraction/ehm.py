"""EHM (Expressive Human Mesh) unified-body assembler.

EHM fuses SMPL-X body parameters (NLF), MANO hand parameters (WiLoR), and
FLAME face parameters (TEASER) into a single cohesive whole-body mesh via the
EHM PyTorch module bundled in ``ehm_deps``.

Unlike inference-based extractors (which operate directly on video frames),
``EHMExtractor`` is a post-processing assembler: it reads pre-extracted H5
files produced by NLF, WiLoR, and TEASER, and writes a unified mesh H5 with
per-frame vertex positions and joint locations.

Usage::

    from sltk.extraction.ehm import EHMExtractor, EHMConfig

    config = EHMConfig(
        smplx_assets_dir="/path/to/smplx_assets",
        mano_assets_dir="/path/to/mano_data",
        flame_assets_dir="/path/to/flame_assets",
        nlf_h5="body.h5",
        wilor_h5="hands.h5",
        teaser_h5="face.h5",
    )
    with EHMExtractor(config) as ext:
        ext.load_model()
        result = ext.extract_from_video("video.mp4", output_path="ehm.h5")
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sltk.data.core import PoseSequence
from sltk.exceptions import ConfigurationError
from sltk.extraction.base import (
    ExtractionConfig,
    ExtractionResult,
    PoseExtractor,
    get_video_info,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class EHMConfig(ExtractionConfig):
    """EHM assembler configuration.

    Attributes:
        smplx_assets_dir: Directory containing SMPL-X model assets
            (``SMPLX_NEUTRAL_2020.npz``, ``flame_generic_model.pkl``,
            ``SMPL-X__FLAME_vertex_ids.npy``, ``MANO_SMPLX_vertex_ids.pkl``,
            ``smplx_extra_joints.yaml``, ``SMPLX_to_J14.pkl``, etc.).
            Resolved from ``SLTK_SMPLX_ASSETS_DIR`` env-var if ``None``.
        flame_assets_dir: Directory for FLAME 2020 model assets.  May be the
            same as ``smplx_assets_dir`` if files are co-located.  Resolved
            from ``SLTK_FLAME_ASSETS_DIR`` if ``None``.
        mano_assets_dir: Directory with MANO model files (``MANO_LEFT.pkl``,
            ``MANO_RIGHT.pkl``, ``mano_mean_params.npz``).  Resolved from
            ``SLTK_MANO_DIR`` if ``None`` (same env-var as WiLoR).
        nlf_h5: Path to the pre-extracted NLF body H5 file.
        wilor_h5: Path to the pre-extracted WiLoR hand H5 file.  Optional —
            when ``None`` the SMPL-X body hands are used (``hand_mode="smplx"``
            is implied automatically).
        teaser_h5: Path to the pre-extracted TEASER face H5 file.  Optional
            — when ``None`` the SMPL-X body head is used as-is.
        n_shape: Number of FLAME / SMPL-X shape coefficients (must match the
            values used during extraction; default 300).
        n_exp: Number of FLAME expression coefficients (default 50).
        hand_mode: ``"mano"`` to substitute WiLoR MANO hand meshes, ``"smplx"``
            to keep the SMPL-X body hands.  Overridden to ``"smplx"`` if no
            ``wilor_h5`` is provided.
    """

    smplx_assets_dir: str | None = None
    flame_assets_dir: str | None = None
    mano_assets_dir: str | None = None
    shared_assets_dir: str | None = None

    nlf_h5: str | None = None
    wilor_h5: str | None = None
    teaser_h5: str | None = None

    n_shape: int = 300
    n_exp: int = 50
    hand_mode: str = "mano"

    def __post_init__(self) -> None:
        super().__post_init__()
        from sltk.extraction.weights import get_weight_path

        if self.smplx_assets_dir is None:
            p = get_weight_path("smplx_assets_dir")
            self.smplx_assets_dir = str(p) if p else None
        if self.flame_assets_dir is None:
            p = get_weight_path("flame_assets_dir")
            self.flame_assets_dir = str(p) if p else self.smplx_assets_dir
        if self.mano_assets_dir is None:
            p = get_weight_path("wilor_mano_dir")
            self.mano_assets_dir = str(p) if p else None
        if self.shared_assets_dir is None:
            p = get_weight_path("shared_assets_dir")
            # Fall back to the SMPL-X asset dir for legacy self-contained
            # layouts where correspondence files sat alongside the model.
            self.shared_assets_dir = str(p) if p else self.smplx_assets_dir
        # Force smplx hands when no WiLoR H5 is provided.
        if self.wilor_h5 is None:
            self.hand_mode = "smplx"


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class EHMExtractor(PoseExtractor):
    """EHM unified whole-body mesh assembler.

    Reads pre-extracted NLF / WiLoR / TEASER H5 files and fuses them into
    a single per-frame SMPL-X mesh enhanced with high-fidelity FLAME head
    and (optionally) MANO hands, using the EHM PyTorch module.
    """

    def __init__(self, config: EHMConfig | None = None) -> None:
        super().__init__(config or EHMConfig())
        self.config: EHMConfig = self.config  # type: ignore[assignment]
        self._ehm: Any = None

    @property
    def name(self) -> str:
        return "ehm"

    @property
    def output_format(self) -> str:
        return "ehm"

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self, **kwargs: Any) -> None:
        """Instantiate the EHM model.

        Requires SMPL-X, FLAME, and MANO model assets.  All three asset
        directories must be set in the config (or the corresponding env-vars)
        before calling this method.
        """
        cfg = self.config

        smplx_dir = kwargs.get("smplx_assets_dir", cfg.smplx_assets_dir)
        flame_dir = kwargs.get("flame_assets_dir", cfg.flame_assets_dir)
        mano_dir = kwargs.get("mano_assets_dir", cfg.mano_assets_dir)
        shared_dir = kwargs.get("shared_assets_dir", cfg.shared_assets_dir)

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
            raise ConfigurationError(
                f"EHM requires the following asset directories to be set: "
                f"{', '.join(missing)}.  "
                f"Pass them via EHMConfig or set SLTK_SMPLX_ASSETS_DIR / "
                f"SLTK_FLAME_ASSETS_DIR / SLTK_MANO_DIR."
            )

        try:
            from sltk.extraction.ehm_deps.EHM import EHM
        except ImportError as exc:
            raise ImportError(
                f"EHM body-model deps not found — internal error.  "
                f"Reinstall with: pip install -e '.[all]'.  Detail: {exc}"
            ) from exc

        import torch

        device = torch.device(cfg.device)

        self._ehm = (
            EHM(
                flame_assets_dir=flame_dir,
                smplx_assets_dir=smplx_dir,
                mano_assets_dir=mano_dir,
                shared_assets_dir=shared_dir,
                n_shape=cfg.n_shape,
                n_exp=cfg.n_exp,
                hand_mod=cfg.hand_mode,
            )
            .to(device)
            .eval()
        )
        self._initialized = True
        logger.info("EHM model loaded (hand_mode=%s, device=%s)", cfg.hand_mode, device)

    # ------------------------------------------------------------------
    # Extraction entry points
    # ------------------------------------------------------------------

    def extract_from_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> ExtractionResult:
        """Assemble a unified EHM mesh from pre-extracted H5 sources.

        The method reads ``config.nlf_h5``, ``config.wilor_h5`` (optional),
        and ``config.teaser_h5`` (optional), runs the EHM forward pass for
        every frame in ``video_path``, and writes a mesh H5 to ``output_path``
        if provided.

        Args:
            video_path: Source video — used only to obtain frame count / fps.
            output_path: Optional path for the output mesh H5.
            start_frame: First frame to process (inclusive, 0-based).
            end_frame: Last frame to process (exclusive). ``None`` means end of video.

        Returns:
            :class:`ExtractionResult` with assembled joint positions.
        """
        if not self._initialized:
            self.load_model()

        cfg = self.config
        if cfg.nlf_h5 is None:
            return ExtractionResult(
                errors=["EHMConfig.nlf_h5 must be set before calling extract_from_video."]
            )

        video_path = Path(video_path)
        try:
            info = get_video_info(video_path)
        except Exception as exc:
            return ExtractionResult(errors=[f"Could not read video info: {exc}"])

        num_frames = info["num_frames"]
        fps = info["fps"]

        try:
            body_params = self._load_nlf_params(cfg.nlf_h5, num_frames)
            mano_params = (
                self._load_wilor_params(cfg.wilor_h5, num_frames) if cfg.wilor_h5 else None
            )
            flame_params = (
                self._load_teaser_params(cfg.teaser_h5, num_frames) if cfg.teaser_h5 else None
            )

            all_vertices, all_joints = self._run_ehm_forward(
                body_params, flame_params, mano_params, num_frames
            )

            poses = self._to_pose_sequence(all_joints, fps, num_frames)

            result = ExtractionResult(
                poses=poses,
                num_frames=num_frames,
                num_detections=int(np.any(all_joints != 0, axis=(1, 2)).sum()),
                fps=fps,
                metadata={
                    "source_video": str(video_path),
                    "video_info": info,
                    "extractor": self.name,
                    "hand_mode": cfg.hand_mode,
                },
            )

            if output_path is not None:
                self._save_ehm_results(all_vertices, all_joints, output_path, info, cfg)

            return result

        except Exception:
            logger.exception("EHM assembly failed")
            return ExtractionResult(
                errors=["EHM assembly failed — see logs for details."],
                fps=fps,
            )

    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Not supported for EHM — use ``extract_from_video`` with H5 inputs."""
        return ExtractionResult(
            errors=[
                "EHMExtractor.extract_from_frames is not supported. "
                "Use extract_from_video with pre-extracted H5 paths set in EHMConfig."
            ],
            fps=fps,
        )

    # ------------------------------------------------------------------
    # H5 loaders
    # ------------------------------------------------------------------

    @staticmethod
    def _read_params_from_h5(h5_path: str, group: str, num_frames: int) -> dict[str, np.ndarray]:
        """Read a named param group from a detection H5 (schema 2 or legacy)."""
        import h5py

        params: dict[str, np.ndarray] = {}
        with h5py.File(h5_path, "r") as f:
            # Schema 2: params/<group>/<field>
            schema_v2_group = f.get(f"params/{group}")
            if schema_v2_group is not None:
                for field_name in schema_v2_group:
                    arr = np.asarray(schema_v2_group[field_name])
                    # (T, D, ...) — take first detection slot
                    if arr.ndim >= 2 and arr.shape[0] == num_frames:
                        params[field_name] = arr[:, 0]
                    else:
                        params[field_name] = arr
                return params

            # Legacy: <group>/<field> directly at root
            grp = f.get(group)
            if grp is not None:
                # Need to map detection indices back to frames via successful_frames
                if "successful_frames" in f:
                    sf = np.asarray(f["successful_frames"])
                    M = len(sf)
                    for field_name in grp:
                        arr = np.asarray(grp[field_name])
                        if arr.ndim >= 1 and arr.shape[0] == M:
                            dense = np.zeros((num_frames, *arr.shape[1:]), dtype=arr.dtype)
                            for det_i, fid in enumerate(sf):
                                if 0 <= fid < num_frames:
                                    dense[fid] = arr[det_i]
                            params[field_name] = dense
                        else:
                            params[field_name] = arr
                else:
                    for field_name in grp:
                        params[field_name] = np.asarray(grp[field_name])
        return params

    def _load_nlf_params(self, nlf_h5: str, num_frames: int) -> dict[str, Any]:
        """Load SMPL-X body parameters from an NLF H5."""
        raw = self._read_params_from_h5(nlf_h5, "smplx", num_frames)
        import torch

        device = torch.device(self.config.device)

        def _t(key: str, default_shape: tuple) -> torch.Tensor:
            arr = raw.get(key)
            if arr is None:
                return torch.zeros((num_frames, *default_shape), device=device)
            t = torch.from_numpy(arr.astype(np.float32)).to(device)
            # NLF body_pose may be (T, 63) flat — reshape to (T, 21, 3)
            if key == "body_pose" and t.ndim == 2 and t.shape[1] == 63:
                t = t.reshape(num_frames, 21, 3)
            if key in ("global_orient", "jaw_pose") and t.ndim == 2 and t.shape[1] == 3:
                t = t.unsqueeze(1)
            # hand poses may be (T, 45) flat — reshape to (T, 15, 3)
            if key in ("left_hand_pose", "right_hand_pose") and t.ndim == 2 and t.shape[1] == 45:
                t = t.reshape(num_frames, 15, 3)
            return t

        return {
            "shape": _t("betas", (self.config.n_shape,)),
            "global_pose": _t("global_orient", (1, 3)),
            "body_pose": _t("body_pose", (21, 3)),
            "jaw_pose": _t("jaw_pose", (1, 3)),
            "left_hand_pose": _t("left_hand_pose", (15, 3)),
            "right_hand_pose": _t("right_hand_pose", (15, 3)),
            "exp": _t("expression", (self.config.n_exp,)),
        }

    def _load_wilor_params(self, wilor_h5: str, num_frames: int) -> dict[str, Any] | None:
        """Load MANO hand parameters from a WiLoR H5."""
        raw = self._read_params_from_h5(wilor_h5, "mano", num_frames)
        if not raw:
            return None

        import torch

        device = torch.device(self.config.device)

        def _t(arr: np.ndarray | None, default_shape: tuple) -> torch.Tensor:
            if arr is None:
                return torch.zeros((num_frames, *default_shape), device=device)
            t = torch.from_numpy(arr.astype(np.float32)).to(device)
            return t

        # WiLoR stores left and right separately; hand_pose may be (T, 2, 15, 3)
        # or stored per detection slot (D=2 for two hands).
        hand_pose = raw.get("hand_pose")
        global_orient = raw.get("global_orient")

        # If arrays have a detection axis (shape[1]==2), split L/R
        if hand_pose is not None and hand_pose.ndim == 3 and hand_pose.shape[1] == 2:
            rh_pose = torch.from_numpy(hand_pose[:, 1].astype(np.float32)).to(device)
            lh_pose = torch.from_numpy(hand_pose[:, 0].astype(np.float32)).to(device)
        else:
            rh_pose = _t(hand_pose, (15, 3))
            lh_pose = _t(hand_pose, (15, 3))

        if global_orient is not None and global_orient.ndim == 3 and global_orient.shape[1] == 2:
            rh_orient = torch.from_numpy(global_orient[:, 1].astype(np.float32)).to(device)
            lh_orient = torch.from_numpy(global_orient[:, 0].astype(np.float32)).to(device)
        else:
            rh_orient = _t(global_orient, (1, 3))
            lh_orient = _t(global_orient, (1, 3))

        # Ensure (T, 15, 3) shape
        if rh_pose.shape[-1] == 45 and rh_pose.ndim == 2:
            rh_pose = rh_pose.reshape(num_frames, 15, 3)
            lh_pose = lh_pose.reshape(num_frames, 15, 3)
        if rh_orient.ndim == 2 and rh_orient.shape[1] == 3:
            rh_orient = rh_orient.unsqueeze(1)
            lh_orient = lh_orient.unsqueeze(1)

        return {
            "right_hand": {"hand_pose": rh_pose, "global_orient": rh_orient},
            "left_hand": {"hand_pose": lh_pose, "global_orient": lh_orient},
        }

    def _load_teaser_params(self, teaser_h5: str, num_frames: int) -> dict[str, Any] | None:
        """Load FLAME face parameters from a TEASER H5."""
        raw = self._read_params_from_h5(teaser_h5, "flame", num_frames)
        if not raw:
            return None

        import torch

        device = torch.device(self.config.device)

        def _t(key: str, default_shape: tuple) -> torch.Tensor:
            arr = raw.get(key)
            if arr is None:
                return torch.zeros((num_frames, *default_shape), device=device)
            return torch.from_numpy(arr.astype(np.float32)).to(device)

        return {
            "shape_params": _t("shape", (self.config.n_shape,)),
            "expression_params": _t("expression", (self.config.n_exp,)),
            "jaw_params": _t("jaw_pose", (3,)),
            "eye_pose_params": _t("eye_pose", (6,)),
            "eyelid_params": _t("eyelid_params", (2,)),
            "pose_params": _t("pose_params", (3,)),
        }

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _run_ehm_forward(
        self,
        body_params: dict,
        flame_params: dict | None,
        mano_params: dict | None,
        num_frames: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run EHM.forward in batches; return (vertices, joints) as numpy."""
        import torch

        cfg = self.config
        batch_size = cfg.batch_size

        all_vertices: list[np.ndarray] = []
        all_joints: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, num_frames, batch_size):
                end = min(start + batch_size, num_frames)

                def _slice(d: dict) -> dict:
                    return {k: v[start:end] for k, v in d.items()}

                b_params = _slice(body_params)

                f_params: dict | None = None
                if flame_params is not None:
                    f_params = _slice(flame_params)
                    # eye_pose_params needs shape (B, 6) — may need reshape
                    ep = f_params.get("eye_pose_params")
                    if ep is not None and ep.shape[-1] == 6 and ep.ndim == 2:
                        f_params["eye_pose_params"] = ep  # already (B, 6)

                m_params: dict | None = None
                if mano_params is not None:
                    m_params = {
                        "right_hand": {
                            k: v[start:end] for k, v in mano_params["right_hand"].items()
                        },
                        "left_hand": {k: v[start:end] for k, v in mano_params["left_hand"].items()},
                    }

                pred = self._ehm(
                    body_param_dict=b_params,
                    flame_param_dict=f_params,
                    mano_param_dict=m_params,
                )

                all_vertices.append(pred["vertices"].cpu().float().numpy())
                all_joints.append(pred["joints"].cpu().float().numpy())

        vertices = np.concatenate(all_vertices, axis=0)  # (T, V, 3)
        joints = np.concatenate(all_joints, axis=0)  # (T, J, 3)
        return vertices, joints

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_pose_sequence(joints: np.ndarray, fps: float, num_frames: int) -> PoseSequence:
        """Wrap joint array in a PoseSequence for API compatibility."""
        T, J, _ = joints.shape
        data = joints[:, :, :, np.newaxis]  # (T, J, 3, 1) — single detection
        return PoseSequence(
            data=data.reshape(T, J * 3, 1),
            fps=fps,
            format="ehm",
            metadata={"num_joints": J, "num_frames": T},
        )

    def _save_ehm_results(
        self,
        vertices: np.ndarray,
        joints: np.ndarray,
        output_path: str | Path,
        video_info: dict,
        cfg: EHMConfig,
    ) -> None:
        """Write EHM mesh results to an H5 file."""
        import h5py

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        compress_kw: dict = {}
        if cfg.compress:
            try:
                import hdf5plugin

                lz4 = hdf5plugin.LZ4()
                compress_kw = {"compression": lz4.filter_id, "compression_opts": lz4.filter_options}
            except (ImportError, AttributeError):
                compress_kw = {"compression": "gzip", "compression_opts": 4}

        with h5py.File(output_path, "w") as f:
            f.attrs["extractor"] = self.name
            f.attrs["fps"] = video_info["fps"]
            f.attrs["num_frames"] = video_info["num_frames"]
            f.attrs["schema_version"] = 2
            f.attrs["keypoint_format"] = "ehm"
            f.attrs["hand_mode"] = cfg.hand_mode

            f.create_dataset("vertices", data=vertices, **compress_kw)
            f.create_dataset("joints", data=joints, **compress_kw)

            # Store face topology from the EHM model
            if self._ehm is not None:
                try:
                    faces = self._ehm.faces
                    f.create_dataset("faces", data=faces)
                except Exception:
                    pass

        logger.info("EHM results written to %s (%d frames)", output_path.name, len(vertices))

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release GPU resources."""
        if hasattr(self, "_ehm") and self._ehm is not None:
            try:
                import torch

                self._ehm.cpu()
                del self._ehm
                self._ehm = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                self._ehm = None
        self._initialized = False

    def __enter__(self) -> EHMExtractor:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def assemble_ehm(
    video_path: str | Path,
    nlf_h5: str | Path,
    output_path: str | Path | None = None,
    wilor_h5: str | Path | None = None,
    teaser_h5: str | Path | None = None,
    smplx_assets_dir: str | None = None,
    flame_assets_dir: str | None = None,
    mano_assets_dir: str | None = None,
    device: str = "auto",
) -> ExtractionResult:
    """Assemble a unified EHM whole-body mesh from pre-extracted H5 sources.

    Args:
        video_path: Source video (used for frame count / fps only).
        nlf_h5: Pre-extracted NLF body H5.
        output_path: Optional path for the output mesh H5.
        wilor_h5: Optional pre-extracted WiLoR hand H5.
        teaser_h5: Optional pre-extracted TEASER face H5.
        smplx_assets_dir: SMPL-X assets directory.
        flame_assets_dir: FLAME assets directory.
        mano_assets_dir: MANO assets directory.
        device: Torch device string.

    Returns:
        :class:`ExtractionResult` with assembled joint positions.
    """
    config = EHMConfig(
        smplx_assets_dir=smplx_assets_dir,
        flame_assets_dir=flame_assets_dir,
        mano_assets_dir=mano_assets_dir,
        nlf_h5=str(nlf_h5),
        wilor_h5=str(wilor_h5) if wilor_h5 else None,
        teaser_h5=str(teaser_h5) if teaser_h5 else None,
        device=device,
    )
    with EHMExtractor(config) as extractor:
        extractor.load_model()
        return extractor.extract_from_video(video_path, output_path)
