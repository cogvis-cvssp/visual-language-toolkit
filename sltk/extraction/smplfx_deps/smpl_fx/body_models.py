"""SMPL-FX: SMPL-X body and hands with the full FLAME head, built on the official `smplx` package.

`SMPLX`, `FLAME` and `MANO` subclass `smplx`'s classes and only add what SMPL-FX and its users need
(masks, teeth, eyelids, regressors, config loading). The model code and the model files come from MPI
under their licences: https://smpl-x.is.tue.mpg.de, https://flame.is.tue.mpg.de, https://mano.is.tue.mpg.de.
SMPL-FX is by Alexandre Symeonidis-Herzig; the mouth interior, neck anchor, linear neck and the 6D and
per-call regressor inputs are Maxim Ivashechkin's, from SMPL optim (smplx_optimization).
"""

from __future__ import annotations

import builtins
import json
import os.path as osp
import pickle
from pathlib import Path

import numpy as np
import smplx
import torch
from smplx.lbs import batch_rodrigues, find_dynamic_lmk_idx_and_bcoords, lbs, vertices2landmarks
from smplx.utils import FLAMEOutput, SMPLXOutput, Tensor, to_tensor

from .body_configs import BodyModelConfig
from .body_masks import FlameMask, Mask
from .neck import NECK_RINGS, bake_linear_neck, bake_native_neck
from .teeth import add_teeth_to
from .utils import SOKE_mapping, load_eyelids
from .utils_3d import euler_angles_to_matrix, rotation_6d_to_matrix

# ⚠ chumpy (inside the MPI FLAME and MANO pickles) needs these numpy aliases, removed in numpy 1.24
for _name, _alias in (
    ("bool", np.bool_),
    ("int", np.int_),
    ("float", np.float64),
    ("complex", np.complex128),
    ("object", builtins.object),
    ("unicode", builtins.str),
    ("str", builtins.str),
):
    if not hasattr(np, _name):
        setattr(np, _name, _alias)

NECK_BLENDS = ("native", "linear", "none")
POSES = (
    "global_orient",
    "body_pose",
    "jaw_pose",
    "leye_pose",
    "reye_pose",
    "left_hand_pose",
    "right_hand_pose",
)


def _load_mask(v_mask_path: str | None) -> Mask | None:
    return Mask(v_mask_path) if v_mask_path and osp.exists(v_mask_path) else None


def _broadcast(batch_size: int, inputs: dict) -> dict:
    """Expand batch-1 inputs to `batch_size` (`smplx` only expands `betas`)."""
    return {
        k: v.expand(batch_size, *v.shape[1:]) if v is not None and len(v) == 1 else v
        for k, v in inputs.items()
    }


def _to_rotmats(
    pose: Tensor, joints: int, batch_size: int, pose2rot: bool, euler: str | None
) -> Tensor:
    """(B, J, 3, 3) rotations from 6D, Euler (`euler` convention) or axis-angle poses, or from rotations."""
    if not pose2rot or (
        pose.ndim > 2 and pose.shape[-2:] == (3, 3)
    ):  # (3, 3) is also B=3 axis-angle
        return pose.reshape(batch_size, joints, 3, 3)
    if pose.shape[-1] == 6 * joints:
        rotmats = rotation_6d_to_matrix(pose.reshape(-1, 6))
    elif euler is not None:
        rotmats = euler_angles_to_matrix(pose.reshape(-1, 3), euler)
    else:
        rotmats = batch_rodrigues(pose.reshape(-1, 3))
    return rotmats.reshape(batch_size, joints, 3, 3)


def _with_defaults(model: torch.nn.Module, inputs: dict) -> dict:
    """Fill the inputs left as None from the model's own parameters, as `smplx` does."""
    return {k: v if v is not None else getattr(model, k, None) for k, v in inputs.items()}


class _FromConfig:
    CONFIG_DIR = ""

    @classmethod
    def config_kwargs(cls, config: BodyModelConfig, model_path: str | Path | None = None) -> dict:
        main = config.main
        root = main.model_path if main.model_path is not None else model_path
        return {**main.to_kwargs(), "model_path": f"{root}/{cls.CONFIG_DIR}/"}

    @classmethod
    def from_config(cls, config: BodyModelConfig, model_path: str | Path | None = None):
        return cls(**cls.config_kwargs(config, model_path))


class _HandMeans(smplx.SMPL):
    """Keeps the data's hand means as buffers whatever flat_hand_mean is, for inputs from extractors that
    assume either. It sits just above smplx.SMPL in the MRO, where the loaded model data passes."""

    def __init__(self, *args, data_struct=None, **kwargs) -> None:
        super().__init__(*args, data_struct=data_struct, **kwargs)
        for name, key in (
            ("non_flat_handl_mean", "hands_meanl"),
            ("non_flat_handr_mean", "hands_meanr"),
            ("non_flat_pose_mean", "hands_mean"),
        ):
            if hasattr(data_struct, key):
                self.register_buffer(name, to_tensor(getattr(data_struct, key), dtype=self.dtype))


class SMPLX(_FromConfig, smplx.SMPLX, _HandMeans):
    """`smplx.SMPLX` with 16 betas by default, the SOKE vertex mapping, the J14 and hand regressors and the
    non-flat hand means as buffers."""

    CONFIG_DIR = "smplx"

    def __init__(
        self, model_path: str, num_betas: int = 16, v_mask_path: str | None = None, **kwargs
    ) -> None:
        super().__init__(model_path, num_betas=num_betas, **kwargs)
        self.mask = _load_mask(v_mask_path)

        segmentation = Path(v_mask_path or Path(model_path) / "smplx_vert_segmentation.json")
        self.mapping = (
            SOKE_mapping(json.loads(segmentation.read_text())) if segmentation.exists() else None
        )

        j14_path = Path(model_path) / "SMPLX_to_J14.pkl"
        if j14_path.exists():
            with open(j14_path, "rb") as f:
                j14 = pickle.load(f, encoding="latin1")
            self.register_buffer(
                "J_14_regressor", to_tensor(j14.astype(np.float32), dtype=self.dtype)
            )
        else:
            self.J_14_regressor = None

        hand_regressors = self.create_hand_regressors()
        self.register_buffer("J_lhand_regressor", hand_regressors["left"])
        self.register_buffer("J_rhand_regressor", hand_regressors["right"])

    def create_hand_regressors(self) -> dict:
        """Hand joint regressors (wrist, finger joints and tips from vertices), as in SOKE."""
        regressor = self.J_regressor.numpy()
        eye = np.eye(self.get_num_verts())

        def hand(wrist: list[int], fingers: list[list[int]], tips: list[int]) -> Tensor:
            rows = [regressor[wrist]]
            for finger, tip in zip(fingers, tips):
                rows += [eye[tip, None], regressor[finger]]
            rows.append(eye[tips[-1], None])
            return to_tensor(np.concatenate(rows), dtype=self.J_regressor.dtype)

        return {
            "left": hand(
                [20, 37, 38, 39],
                [[25, 26, 27], [28, 29, 30], [34, 35, 36], [31, 32, 33]],
                [5361, 4933, 5058, 5169, 5286],
            ),
            "right": hand(
                [21, 52, 53, 54],
                [[40, 41, 42], [43, 44, 45], [49, 50, 51], [46, 47, 48]],
                [8079, 7669, 7794, 7905, 8022],
            ),
        }

    def forward(
        self,
        betas: Tensor | None = None,
        expression: Tensor | None = None,
        transl: Tensor | None = None,
        **kwargs,
    ) -> SMPLXOutput:
        """`smplx.SMPLX.forward` that also broadcasts a batch-1 `expression` and returns `transl`."""
        inputs = _with_defaults(
            self,
            dict(
                betas=betas,
                expression=expression,
                transl=transl,
                global_orient=kwargs.pop("global_orient", None),
                body_pose=kwargs.pop("body_pose", None),
            ),
        )
        batch_size = max(len(inputs[k]) for k in ("betas", "global_orient", "body_pose"))
        inputs = _broadcast(batch_size, inputs)
        output = super().forward(**inputs, **kwargs)
        output.transl = inputs["transl"]
        return output


class MANO(_FromConfig, smplx.MANO, _HandMeans):
    """`smplx.MANO` with the non-flat hand mean as a buffer."""

    CONFIG_DIR = "mano"

    def __init__(self, model_path: str, v_mask_path: str | None = None, **kwargs) -> None:
        super().__init__(model_path, **kwargs)
        self.mask = _load_mask(v_mask_path)


class FLAME(_FromConfig, smplx.FLAME):
    """`smplx.FLAME` with neck rings, the GaussianAvatars region mask and teeth, and Pixel3DMM eyelids."""

    CONFIG_DIR = "flame"

    def __init__(
        self,
        model_path: str,
        use_eyelids: bool = True,
        add_teeth: bool = False,
        v_mask_path: str | None = None,
        gender: str = "neutral",
        ext: str = "pkl",
        version: str = "2020",
        **kwargs,
    ) -> None:
        kwargs["create_betas"] = True  # zero betas by default, even when a config passes None
        # FLAME 2023 shares the 2020 topology and skinning; smplx reads FLAME_{GENDER}.{ext}, so 2023 is FLAME_NEUTRAL_2023
        gender = gender if version == "2020" else f"{gender}_{version}"
        super().__init__(model_path, gender=gender, ext=ext, **kwargs)
        self.version = version
        model_dir = Path(model_path if osp.isdir(model_path) else osp.dirname(model_path))
        self.neck_rings = NECK_RINGS

        self.mask = None
        if v_mask_path is not None and osp.exists(v_mask_path):
            self.mask = FlameMask(
                flame_parts_path=v_mask_path,
                faces=self.faces,
                num_verts=self.v_template.shape[0],
                num_faces=self.faces.shape[0],
            )

        self.teeth = False
        if add_teeth and self.mask is not None:
            add_teeth_to(self, flame_mask=self.mask)
            self.teeth = True

        # The SLTK weights registry keeps the eyelids next to the FLAME model; older bundles in blendshapes/
        eyelid_dir = next(
            (
                d
                for d in (model_dir, model_dir / "blendshapes")
                if (d / "l_eyelid.npy").exists() and (d / "r_eyelid.npy").exists()
            ),
            None,
        )
        self.use_eyelids = use_eyelids and eyelid_dir is not None
        if self.use_eyelids:
            # ⚠ kept from the first version: r_eyelid holds l_eyelid.npy and is driven by eyelid_params[:, 1]
            r_eyelid = load_eyelids(str(eyelid_dir / "l_eyelid.npy"), self.dtype)
            l_eyelid = load_eyelids(str(eyelid_dir / "r_eyelid.npy"), self.dtype)
            num_teeth = self.v_template.shape[0] - r_eyelid.shape[1]
            self.register_buffer(
                "r_eyelid", torch.nn.functional.pad(r_eyelid, (0, 0, 0, num_teeth))
            )
            self.register_buffer(
                "l_eyelid", torch.nn.functional.pad(l_eyelid, (0, 0, 0, num_teeth))
            )

    def forward(
        self,
        betas: Tensor | None = None,
        expression: Tensor | None = None,
        eyelid_params: Tensor | None = None,
        **kwargs,
    ) -> FLAMEOutput:
        """`smplx.FLAME.forward` that also broadcasts a batch-1 `expression` and adds the eyelids (B, 2).

        The eyelids are added to the posed vertices and, with no joint_mapper, to the static landmarks.
        """
        inputs = _with_defaults(
            self,
            dict(
                betas=betas,
                expression=expression,
                global_orient=kwargs.pop("global_orient", None),
                jaw_pose=kwargs.pop("jaw_pose", None),
            ),
        )
        batch_size = max(len(inputs[k]) for k in ("betas", "global_orient", "jaw_pose"))
        output = super().forward(**_broadcast(batch_size, inputs), **kwargs)
        if self.use_eyelids and eyelid_params is not None and output.vertices is not None:
            eyelids = (
                self.r_eyelid * eyelid_params[:, 1:2, None]
                + self.l_eyelid * eyelid_params[:, 0:1, None]
            )
            eyelids = eyelids.expand(batch_size, -1, -1)  # (B, V, 3)
            output.vertices = output.vertices + eyelids
            if self.joint_mapper is None:  # joints: (B, J + static landmarks [+ contour], 3)
                landmarks = vertices2landmarks(
                    eyelids,
                    self.faces_tensor,
                    self.lmk_faces_idx.expand(batch_size, -1).contiguous(),
                    self.lmk_bary_coords.expand(batch_size, -1, -1),
                )
                start = self.J_regressor.shape[0]
                end = output.joints.shape[1] - start - landmarks.shape[1]
                output.joints = output.joints + torch.nn.functional.pad(
                    landmarks, (0, 0, start, end)
                )
        return output


def _grid_faces(resolution_u: int, resolution_v: int) -> np.ndarray:
    """Two triangles per cell of a resolution_u x resolution_v vertex grid."""
    faces = []
    for i in range(resolution_v - 1):
        for j in range(resolution_u - 1):
            v0 = i * resolution_u + j
            v1, v2, v3 = v0 + 1, v0 + resolution_u, v0 + resolution_u + 1
            faces += [[v0, v2, v1], [v1, v2, v3]]
    return np.array(faces)


def _mouth_plane_weights(resolution_u: int, resolution_v: int) -> Tensor:
    """(2 * U * V, 6) bilinear weights of the two mouth planes over the 6 corner vertices.

    Top plane between corners 0 (top right), 1 (top left), 4 (bottom right), 5 (bottom left); bottom plane
    between 2, 3, 4, 5.
    """
    uu, vv = torch.meshgrid(
        torch.linspace(0, 1, resolution_u), torch.linspace(0, 1, resolution_v), indexing="xy"
    )
    uu, vv = uu.reshape(-1), vv.reshape(-1)
    corner_weights = torch.stack(
        [uu * (1 - vv), (1 - uu) * (1 - vv), uu * vv, (1 - uu) * vv], dim=1
    )  # (N, 4)
    weights = torch.zeros(2, len(uu), 6)
    weights[0][:, [0, 1, 4, 5]] = corner_weights
    weights[1][:, [2, 3, 4, 5]] = corner_weights
    return weights.reshape(-1, 6)


class SMPLFX(SMPLX):
    """SMPL-X body and hands with the full FLAME head for face shape and expression.

    The FLAME shape, expression and eyelid blendshapes are retargeted onto the SMPL-X face and stacked as
    this model's `expr_dirs`; the SMPL-X `shapedirs` are cleared on the face; the neck (`neck_blend`) and
    the mouth interior are baked into the template and blendshapes. Posing is `smplx.lbs`.
    """

    def __init__(
        self,
        model_path: str,
        num_expression_coeffs: int = 10,
        create_expression: bool = True,
        expression: Tensor | None = None,
        use_face_contour: bool = False,
        batch_size: int = 1,
        gender: str = "neutral",
        dtype=torch.float32,
        ext: str = "npz",
        flame: FLAME | None = None,
        num_betas_flame: int | None = None,
        betas_flame: Tensor | None = None,
        create_betas_flame: bool | None = None,
        gender_flame: str | None = None,
        dtype_flame: torch.dtype | None = None,
        ext_flame: str | None = None,
        add_teeth: bool = False,
        use_eyelids: bool = False,
        neck_blend: str = "native",
        corr_fname: str | None = None,
        v_mask_path_flame: str | None = None,
        flame_version: str = "2020",
        with_mouth_interior: bool = False,
        mount_interior_resolution_u: int = 10,
        mount_interior_resolution_v: int = 20,
        use_euler_angles: bool = False,
        **kwargs,
    ) -> None:
        """SMPLFX model constructor

        Parameters
        ----------
        model_path: str
            Folder holding smplx/ (SMPLX_{GENDER}.{ext}) and flame/ (FLAME_{GENDER_FLAME}.{ext_flame})
        num_expression_coeffs: int, optional
            Number of FLAME expression coefficients (default = 10)
        create_expression, expression: optional
            Whether FLAME holds a default expression, and its value (default = True, zeros)
        use_face_contour: bool, optional
            Append FLAME's 17 dynamic face-contour landmarks to the joints (default = False)
        batch_size, gender, dtype, ext: optional
            As for SMPL-X
        flame: FLAME, optional
            A FLAME instance to use instead of loading one from model_path/flame
        num_betas_flame, betas_flame, create_betas_flame: optional
            FLAME shape coefficients: number (default = 10), default value, whether to create them
        gender_flame, dtype_flame, ext_flame: optional
            FLAME's, when different from SMPL-X's
        add_teeth: bool, optional
            Add the GaussianAvatars teeth; needs v_mask_path_flame (default = False)
        use_eyelids: bool, optional
            Use the Pixel3DMM eyelid blendshapes, driven by eyelid_params (default = False)
        neck_blend: str, optional
            How the FLAME head joins the SMPL-X body, see SMPLFX.neck: 'native' (SMPL-X's own neck),
            'linear' (Maxim Ivashechkin's SMPL optim neck) or 'none' (FLAME up to its neck boundary)
            (default = 'native')
        corr_fname: str, optional
            FLAME -> SMPL-X vertex correspondence (default = model_path/flame_corr.npy)
        v_mask_path_flame: str, optional
            FLAME region masks (FLAME_masks.pkl), needed for the teeth (default = None)
        flame_version: str, optional
            '2020' (FLAME_{GENDER_FLAME}.{ext_flame}) or '2023' (FLAME_{GENDER_FLAME}_2023.{ext_flame}); see
            smplx_opt/flame_versions.py to convert parameters between them (default = '2020')
        with_mouth_interior: bool, optional
            Close the mouth with two planes of skinned vertices; needs add_teeth (default = False)
        mount_interior_resolution_u, mount_interior_resolution_v: int, optional
            Vertices per plane side (default = 10, 20)
        use_euler_angles: bool, optional
            Poses are 'ZYX' Euler angles instead of axis-angle (default = False)
        **kwargs: dict
            Passed to the SMPL-X constructor
        """
        if "neck_blending" in kwargs:  # smplx would swallow it silently
            raise TypeError(
                "neck_blending was replaced by neck_blend: 'native' (default) or 'linear' (SMPL optim)"
            )
        if neck_blend not in NECK_BLENDS:
            raise ValueError(f"neck_blend must be one of {NECK_BLENDS}, got {neck_blend!r}")

        super().__init__(
            model_path=osp.join(model_path, "smplx/"),
            num_expression_coeffs=0,  # FLAME's expressions are used instead
            create_expression=False,
            use_face_contour=False,
            batch_size=batch_size,
            gender=gender,
            dtype=dtype,
            ext=ext,
            **kwargs,
        )

        self.FLAME = (
            flame
            if flame is not None
            else FLAME(
                osp.join(model_path, "flame"),
                num_betas=num_betas_flame if num_betas_flame is not None else 10,
                betas=betas_flame,
                create_betas=create_betas_flame,
                num_expression_coeffs=num_expression_coeffs,
                create_expression=create_expression,
                expression=expression,
                create_neck_pose=False,  # SMPL-X poses the neck, jaw and eyes
                create_jaw_pose=False,
                create_leye_pose=False,
                create_reye_pose=False,
                use_face_contour=use_face_contour,
                use_eyelids=use_eyelids,
                batch_size=batch_size,
                gender=gender_flame or gender,
                ext=ext_flame or ext,
                dtype=dtype_flame or dtype,
                add_teeth=add_teeth,
                v_mask_path=v_mask_path_flame,
                version=flame_version,
            )
        )
        self.flame_corr = np.load(corr_fname or osp.join(model_path, "flame_corr.npy"))
        self.faces_original = self.faces.copy()  # SMPL-X's own faces, before teeth and mouth planes
        if self.FLAME.teeth and add_teeth:
            # Joints that move the upper and lower teeth: https://meshcapade.wiki/SMPL#skeleton-layout
            self.flame_corr = add_teeth_to(
                self, self.FLAME.mask, self.flame_corr, {"upper": [15], "lower": [22]}
            )

        v_native = self.v_template.clone()  # SMPL-X's own head, for the native neck
        # Match the FLAME template exactly on the face; optional, but helps in practice or when mixing genders
        displacement = torch.mean(self.v_template[self.flame_corr] - self.FLAME.v_template, dim=0)
        self.v_template[self.flame_corr] = self.FLAME.v_template.clone() + displacement

        face_dirs = [self.FLAME.shapedirs, self.FLAME.expr_dirs]
        if self.FLAME.use_eyelids:
            face_dirs += [self.FLAME.r_eyelid[0, :, :, None], self.FLAME.l_eyelid[0, :, :, None]]
        expr_dirs = self.shapedirs.new_zeros(
            self.v_template.shape[0], 3, sum(d.shape[-1] for d in face_dirs)
        )
        expr_dirs[self.flame_corr] = torch.cat(face_dirs, dim=-1).to(expr_dirs)
        self.expr_dirs = expr_dirs  # (V, 3, FLAME shape | FLAME expression | eyelids)
        shapedirs_native = self.shapedirs.clone()
        self.shapedirs[self.flame_corr] = 0  # the SMPL-X shape is FLAME's on the face

        self.with_mouth_interior = with_mouth_interior
        self.mount_interior_resolution_u = mount_interior_resolution_u
        self.mount_interior_resolution_v = mount_interior_resolution_v
        if with_mouth_interior:
            assert add_teeth, "Mouth interior requires teeth to be added!"
            self.mouth_interior_idxs = [9816, 10388, 9167, 8815, 1326, 2484]
            num_verts = self.v_template.shape[0]
            plane_faces = _grid_faces(mount_interior_resolution_u, mount_interior_resolution_v)
            self.num_mouth_interior_vertices = (
                2 * mount_interior_resolution_u * mount_interior_resolution_v
            )
            self.faces = np.concatenate(
                (
                    self.faces,
                    num_verts + plane_faces,
                    num_verts + self.num_mouth_interior_vertices // 2 + plane_faces,
                )
            )
            weights = _mouth_plane_weights(mount_interior_resolution_u, mount_interior_resolution_v)

            def add_planes(
                field: Tensor,
            ) -> Tensor:  # (V, ...) -> (V + planes, ...), every field linear in them
                planes = weights.to(field) @ field[self.mouth_interior_idxs].flatten(1)
                return torch.cat([field, planes.reshape(-1, *field.shape[1:])])

            self.v_template = add_planes(self.v_template)
            self.shapedirs = add_planes(self.shapedirs)
            self.expr_dirs = add_planes(self.expr_dirs)
            self.lbs_weights = add_planes(self.lbs_weights)
            self.J_regressor = add_planes(self.J_regressor.T).T
            posedirs = self.posedirs.reshape(self.posedirs.shape[0], num_verts, 3).transpose(
                0, 1
            )  # (V, P, 3)
            self.posedirs = add_planes(posedirs).transpose(0, 1).reshape(self.posedirs.shape[0], -1)
            shapedirs_native = add_planes(shapedirs_native)
            v_native = torch.cat(
                [v_native, self.v_template[num_verts:]]
            )  # the native neck reads FLAME's planes
        self.num_final_vertices = self.v_template.shape[0]
        self.lips_indices = None  # SMPL-FX vertex ids of the FLAME lip regions
        if self.FLAME.mask is not None:
            lip_regions = (
                "lips",
                "lip_inside",
                "lip_inside_ring",
                "lip_inside_lower",
                "lip_inside_upper",
                "lip_inside_ring_lower",
                "lip_inside_ring_upper",
                "lip_outside_ring_lower",
                "lip_outside_ring_upper",
                "lips_tight",
            )
            flame_lips = torch.unique(
                torch.cat([getattr(self.FLAME.mask.v, region) for region in lip_regions])
            )
            self.lips_indices = torch.as_tensor(self.flame_corr)[flame_lips]

        self.neck_blend = neck_blend
        if neck_blend == "linear":
            bake_linear_neck(self, shapedirs_native)
        elif neck_blend == "native":
            bake_native_neck(self, v_native, shapedirs_native)

        self.use_euler_angles = use_euler_angles
        self.euler_angles_convention = "ZYX"
        self.add_teeth = add_teeth
        self.num_teeth = 120 if add_teeth else 0

    def name(self) -> str:
        return "SMPL-FX"

    def forward(
        self,
        betas: Tensor | None = None,
        global_orient: Tensor | None = None,
        body_pose: Tensor | None = None,
        left_hand_pose: Tensor | None = None,
        right_hand_pose: Tensor | None = None,
        transl: Tensor | None = None,
        expression: Tensor | None = None,
        jaw_pose: Tensor | None = None,
        leye_pose: Tensor | None = None,
        reye_pose: Tensor | None = None,
        return_verts: bool = True,
        return_full_pose: bool = False,
        pose2rot: bool = True,
        eyelid_params: Tensor | None = None,
        shape: Tensor | None = None,
        J_regressor: Tensor | None = None,
        lbs_weights: Tensor | None = None,
        **kwargs,
    ) -> SMPLXOutput:
        """SMPL-FX forward pass. Inputs left as None use the model's own parameters; batch-1 inputs are
        broadcast to the batch.

            Parameters
            ----------
            betas: torch.tensor, optional, BxN_b
                SMPL-X shape, which only acts off the face
            shape, expression: torch.tensor, optional, BxN_s, BxN_e
                FLAME shape and expression
            eyelid_params: torch.tensor, optional, Bx2
                Pixel3DMM eyelid blendshapes, used when the model has eyelids
            global_orient, body_pose, jaw_pose, leye_pose, reye_pose, left_hand_pose, right_hand_pose: optional
                Per joint: axis-angle (Euler 'ZYX' with use_euler_angles) or 6D, detected by size; rotation
                matrices (..., 3, 3) as they are or with pose2rot=False. Hands take PCA coefficients with use_pca.
            transl: torch.tensor, optional, Bx3
            J_regressor, lbs_weights: torch.tensor, optional
                Replace the model's for this call, e.g. a regressor being optimised
            return_verts: bool, optional
                Return the vertices (default = True)
            return_full_pose: bool, optional
                Return the poses: concatenated (B, 165) when all are 3 per joint, else rotation matrices
                (B, 55, 3, 3) (default = False)

            Returns
            -------
                output: SMPLXOutput, with `betas`, `expression` and the poses as given (rotation matrices
                after a 6D body pose)
        """
        inputs = _with_defaults(
            self,
            dict(
                betas=betas,
                global_orient=global_orient,
                body_pose=body_pose,
                left_hand_pose=left_hand_pose,
                right_hand_pose=right_hand_pose,
                jaw_pose=jaw_pose,
                leye_pose=leye_pose,
                reye_pose=reye_pose,
                transl=transl,
                eyelid_params=eyelid_params,
            ),
        )
        inputs["shape"] = shape if shape is not None else self.FLAME.betas
        inputs["expression"] = expression if expression is not None else self.FLAME.expression
        if self.use_pca:
            inputs["left_hand_pose"] = inputs["left_hand_pose"] @ self.left_hand_components
            inputs["right_hand_pose"] = inputs["right_hand_pose"] @ self.right_hand_components
        batch_size = max(len(v) for v in inputs.values() if v is not None)
        inputs = _broadcast(batch_size, inputs)

        num_joints = dict(
            global_orient=1,
            body_pose=self.NUM_BODY_JOINTS,
            jaw_pose=1,
            leye_pose=1,
            reye_pose=1,
            left_hand_pose=self.NUM_HAND_JOINTS,
            right_hand_pose=self.NUM_HAND_JOINTS,
        )

        euler = self.euler_angles_convention if self.use_euler_angles else None
        rotmats = {
            k: _to_rotmats(inputs[k], num_joints[k], batch_size, pose2rot, euler) for k in POSES
        }
        face = [inputs["shape"], inputs["expression"]]
        if self.FLAME.use_eyelids:
            face.append(
                inputs["eyelid_params"][:, [1, 0]]
                if eyelid_params is not None
                else inputs["shape"].new_zeros(batch_size, 2)
            )
        vertices, joints = lbs(
            torch.cat([inputs["betas"], *face], dim=-1),
            torch.cat([rotmats[k] for k in POSES], dim=1),
            self.v_template,
            torch.cat([self.shapedirs, self.expr_dirs], dim=-1),
            self.posedirs,
            self.J_regressor if J_regressor is None else J_regressor,
            self.parents,
            self.lbs_weights if lbs_weights is None else lbs_weights,
            pose2rot=False,
        )

        landmarks = vertices2landmarks(
            vertices,
            self.faces_tensor,
            self.lmk_faces_idx.expand(batch_size, -1).contiguous(),
            self.lmk_bary_coords.expand(batch_size, -1, -1),
        )
        if (
            self.FLAME.use_face_contour
        ):  # FLAME's dynamic contour, turned by the global and jaw rotations only
            neck = torch.eye(3, dtype=vertices.dtype, device=vertices.device).expand(
                batch_size, 1, 3, 3
            )
            flame_pose = torch.cat(
                [
                    rotmats["global_orient"],
                    neck,
                    rotmats["jaw_pose"],
                    rotmats["leye_pose"],
                    rotmats["reye_pose"],
                ],
                dim=1,
            )
            head = vertices[:, self.flame_corr]
            contour_faces, contour_bary = find_dynamic_lmk_idx_and_bcoords(
                head,
                flame_pose,
                self.FLAME.dynamic_lmk_faces_idx,
                self.FLAME.dynamic_lmk_bary_coords,
                self.FLAME.neck_kin_chain,
                pose2rot=False,
            )
            landmarks = torch.cat(
                [
                    landmarks,
                    vertices2landmarks(head, self.FLAME.faces_tensor, contour_faces, contour_bary),
                ],
                dim=1,
            )

        joints = torch.cat([self.vertex_joint_selector(vertices, joints), landmarks], dim=1)
        if self.joint_mapper is not None:
            joints = self.joint_mapper(joints=joints, vertices=vertices)
        if inputs["transl"] is not None:
            joints = joints + inputs["transl"][:, None]
            vertices = vertices + inputs["transl"][:, None]

        six_d = inputs["body_pose"].shape[-1] == 6 * self.NUM_BODY_JOINTS
        poses = rotmats if six_d else inputs
        full_pose = None
        if return_full_pose:
            full_pose = (
                torch.cat([rotmats[k] for k in POSES], dim=1)
                if six_d or not pose2rot
                else torch.cat([inputs[k].reshape(batch_size, -1) for k in POSES], dim=1)
            )
        return SMPLXOutput(
            vertices=vertices if return_verts else None,
            joints=joints,
            betas=inputs["betas"],
            expression=inputs["expression"],
            transl=inputs["transl"],
            full_pose=full_pose,
            global_orient=poses["global_orient"],
            body_pose=poses["body_pose"],
            left_hand_pose=poses["left_hand_pose"],
            right_hand_pose=poses["right_hand_pose"],
            jaw_pose=poses["jaw_pose"],
        )

    @classmethod
    def from_config(cls, config: BodyModelConfig, model_path: str | Path | None = None):
        assert config.extra is not None, "FLAME config must be provided for SMPLFX"
        flame = FLAME.from_config(BodyModelConfig(main=config.extra), model_path=model_path)
        root = config.main.model_path if config.main.model_path is not None else model_path
        return cls(**{**config.main.to_kwargs(), "model_path": str(root), "flame": flame})


def create(model_path: str, model_type: str = "smplx", **kwargs) -> torch.nn.Module:
    """`smplx.create` that returns this package's SMPLX, FLAME, MANO and SMPLFX (model_path: the folder
    holding smplx/ and flame/)."""
    model_type = model_type.lower()
    if model_type == "smplfx":
        return SMPLFX(model_path, **kwargs)
    classes = {"smplx": SMPLX, "flame": FLAME, "mano": MANO}
    if model_type in classes and osp.isdir(model_path):
        return classes[model_type](osp.join(model_path, model_type), **kwargs)
    return smplx.create(model_path, model_type=model_type, **kwargs)
