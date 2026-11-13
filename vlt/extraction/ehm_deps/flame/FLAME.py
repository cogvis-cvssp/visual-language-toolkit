import os.path as osp
import pickle

import numpy as np
import torch
import torch.nn as nn

from .lbs import batch_rodrigues, lbs, rot_mat_to_euler, vertices2landmarks


def to_tensor(array, dtype=torch.float32):
    if "torch.tensor" not in str(type(array)):
        return torch.tensor(array, dtype=dtype)


def to_np(array, dtype=np.float32):
    if "scipy.sparse" in str(type(array)):
        array = array.todense()
    return np.array(array, dtype=dtype)


class Struct:
    def __init__(self, **kwargs):
        for key, val in kwargs.items():
            setattr(self, key, val)


class FLAME(nn.Module):
    """
    Given flame parameters this class generates a differentiable FLAME function
    which outputs the a mesh and 2D/3D facial landmarks.
    """

    def __init__(
        self,
        flame_assets_dir,
        shared_assets_dir=None,
        n_shape=300,
        n_exp=50,
        with_texture=False,
        add_teeth=False,
        with_lower_teeth=False,
    ):
        super(FLAME, self).__init__()

        # Cross-model assets (mediapipe / 203 landmark embeddings) live in the
        # shared dir under body_models/; fall back to the FLAME dir for the
        # legacy self-contained layout.
        shared_dir = shared_assets_dir or flame_assets_dir

        def _shared(name):
            cand = osp.join(shared_dir, name)
            if osp.exists(cand):
                return cand
            return osp.join(flame_assets_dir, name)

        flame_model_path = osp.join(flame_assets_dir, "generic_model.pkl")
        flame_lmk_embedding_path = osp.join(flame_assets_dir, "landmark_embedding.npy")
        with open(flame_model_path, "rb") as f:
            ss = pickle.load(f, encoding="latin1")
            flame_model = Struct(**ss)

        self.n_shape = n_shape
        self.n_exp = n_exp
        self.dtype = torch.float32
        self.register_buffer(
            "faces_tensor", to_tensor(to_np(flame_model.f, dtype=np.int64), dtype=torch.long)
        )
        print("Using generic FLAME model")
        self.register_buffer(
            "v_template", to_tensor(to_np(flame_model.v_template), dtype=self.dtype)
        )
        self.n_ori_verts = self.v_template.shape[0]

        shapedirs = to_tensor(to_np(flame_model.shapedirs), dtype=self.dtype)
        shapedirs = torch.cat([shapedirs[:, :, :n_shape], shapedirs[:, :, 300 : 300 + n_exp]], 2)
        self.register_buffer("shapedirs", shapedirs)
        num_pose_basis = flame_model.posedirs.shape[-1]
        posedirs = np.reshape(flame_model.posedirs, [-1, num_pose_basis]).T
        self.register_buffer("posedirs", to_tensor(to_np(posedirs), dtype=self.dtype))
        self.register_buffer(
            "J_regressor", to_tensor(to_np(flame_model.J_regressor), dtype=self.dtype)
        )
        parents = to_tensor(to_np(flame_model.kintree_table[0])).long()
        parents[0] = -1
        self.register_buffer("parents", parents)
        self.register_buffer("lbs_weights", to_tensor(to_np(flame_model.weights), dtype=self.dtype))

        self.register_buffer(
            "l_eyelid",
            torch.from_numpy(np.load(osp.join(flame_assets_dir, "l_eyelid.npy"))).to(self.dtype)[
                None
            ],
        )
        self.register_buffer(
            "r_eyelid",
            torch.from_numpy(np.load(osp.join(flame_assets_dir, "r_eyelid.npy"))).to(self.dtype)[
                None
            ],
        )

        default_eyball_pose = torch.zeros([1, 6], dtype=self.dtype, requires_grad=False)
        self.register_parameter("eye_pose", nn.Parameter(default_eyball_pose, requires_grad=False))
        default_neck_pose = torch.zeros([1, 3], dtype=self.dtype, requires_grad=False)
        self.register_parameter("neck_pose", nn.Parameter(default_neck_pose, requires_grad=False))

        lmk_embeddings = np.load(flame_lmk_embedding_path, allow_pickle=True, encoding="latin1")
        lmk_embeddings = lmk_embeddings[()]
        self.register_buffer(
            "lmk_faces_idx", torch.from_numpy(lmk_embeddings["static_lmk_faces_idx"]).long()
        )
        self.register_buffer(
            "lmk_bary_coords",
            torch.from_numpy(lmk_embeddings["static_lmk_bary_coords"]).to(self.dtype),
        )
        self.register_buffer(
            "dynamic_lmk_faces_idx", lmk_embeddings["dynamic_lmk_faces_idx"].long()
        )
        self.register_buffer(
            "dynamic_lmk_bary_coords", lmk_embeddings["dynamic_lmk_bary_coords"].to(self.dtype)
        )
        self.register_buffer(
            "full_lmk_faces_idx", torch.from_numpy(lmk_embeddings["full_lmk_faces_idx"]).long()
        )
        self.register_buffer(
            "full_lmk_bary_coords",
            torch.from_numpy(lmk_embeddings["full_lmk_bary_coords"]).to(self.dtype),
        )

        neck_kin_chain = []
        NECK_IDX = 1
        curr_idx = torch.tensor(NECK_IDX, dtype=torch.long)
        while curr_idx != -1:
            neck_kin_chain.append(curr_idx)
            curr_idx = self.parents[curr_idx]
        self.register_buffer("neck_kin_chain", torch.stack(neck_kin_chain))

        lmk_embeddings_mp = np.load(_shared("mediapipe_landmark_embedding.npz"))
        self.register_buffer(
            "mp_lmk_faces_idx",
            torch.from_numpy(lmk_embeddings_mp["lmk_face_idx"].astype("int32")).long(),
        )
        self.register_buffer(
            "mp_lmk_bary_coords", torch.from_numpy(lmk_embeddings_mp["lmk_b_coords"]).to(self.dtype)
        )
        self.lmk_mp_indices = lmk_embeddings_mp["landmark_indices"].tolist()

        self.using_lmk203 = False
        lmk203_path = _shared("203_landmark_embeding.npz")
        if osp.exists(lmk203_path):
            self.using_lmk203 = True
            lmk_embeddings_203 = np.load(lmk203_path)
            self.register_buffer(
                "lmk_203_faces_idx",
                torch.from_numpy(lmk_embeddings_203["lmk_face_idx"].astype("int32")).long(),
            )
            self.register_buffer(
                "lmk_203_bary_coords",
                torch.from_numpy(lmk_embeddings_203["lmk_b_coords"]).to(self.dtype),
            )
            self.lmk_203_mouth_indices = lmk_embeddings_203["landmark_mouth_indices"]
            self.lmk_203_front_indices = lmk_embeddings_203["landmark_front_indices"]
            self.lmk_203_left_indices = lmk_embeddings_203["landmark_left_indices"]
            self.lmk_203_right_indices = lmk_embeddings_203["landmark_right_indices"]

        self.head_index = np.array(list(range(self.n_ori_verts)))
        lowerhead_mask_fp = osp.join(flame_assets_dir, "selected_lowerhead.npy")
        if osp.exists(lowerhead_mask_fp):
            lowerhead_mask = np.load(lowerhead_mask_fp)
            self.head_index = self.head_index[~np.isin(self.head_index, lowerhead_mask)]

    def _find_dynamic_lmk_idx_and_bcoords(
        self, pose, dynamic_lmk_faces_idx, dynamic_lmk_b_coords, neck_kin_chain, dtype=torch.float32
    ):
        batch_size = pose.shape[0]
        aa_pose = torch.index_select(pose.view(batch_size, -1, 3), 1, neck_kin_chain)
        rot_mats = batch_rodrigues(aa_pose.view(-1, 3), dtype=dtype).view(batch_size, -1, 3, 3)
        rel_rot_mat = (
            torch.eye(3, device=pose.device, dtype=dtype)
            .unsqueeze_(dim=0)
            .expand(batch_size, -1, -1)
        )
        for idx in range(len(neck_kin_chain)):
            rel_rot_mat = torch.bmm(rot_mats[:, idx], rel_rot_mat)
        y_rot_angle = torch.round(
            torch.clamp(rot_mat_to_euler(rel_rot_mat) * 180.0 / np.pi, max=39)
        ).to(dtype=torch.long)
        neg_mask = y_rot_angle.lt(0).to(dtype=torch.long)
        mask = y_rot_angle.lt(-39).to(dtype=torch.long)
        neg_vals = mask * 78 + (1 - mask) * (39 - y_rot_angle)
        y_rot_angle = neg_mask * neg_vals + (1 - neg_mask) * y_rot_angle
        dyn_lmk_faces_idx = torch.index_select(dynamic_lmk_faces_idx, 0, y_rot_angle)
        dyn_lmk_b_coords = torch.index_select(dynamic_lmk_b_coords, 0, y_rot_angle)
        return dyn_lmk_faces_idx, dyn_lmk_b_coords

    def seletec_3d68(self, vertices):
        landmarks3d = vertices2landmarks(
            vertices,
            self.faces_tensor,
            self.full_lmk_faces_idx.repeat(vertices.shape[0], 1),
            self.full_lmk_bary_coords.repeat(vertices.shape[0], 1, 1),
        )
        return landmarks3d

    def forward(
        self,
        param_dictionary,
        zero_expression=False,
        zero_shape=False,
        zero_pose=False,
        zero_jaw=False,
    ):
        shape_params = param_dictionary["shape_params"]
        expression_params = param_dictionary["expression_params"]
        pose_params = param_dictionary.get("pose_params", None)
        jaw_params = param_dictionary.get("jaw_params", None)
        eye_pose_params = param_dictionary.get("eye_pose_params", None)
        neck_pose_params = param_dictionary.get("neck_pose_params", None)
        eyelid_params = param_dictionary.get("eyelid_params", None)

        batch_size = shape_params.shape[0]

        if pose_params is None:
            pose_params = self.eye_pose.expand(batch_size, -1)[..., :3]
        if eye_pose_params is None:
            eye_pose_params = self.eye_pose.expand(batch_size, -1)
        if expression_params is None:
            expression_params = torch.zeros(batch_size, self.n_exp).to(shape_params.device)
        if neck_pose_params is None:
            neck_pose_params = self.neck_pose.expand(batch_size, -1)

        if expression_params.shape[1] < self.n_exp:
            expression_params = torch.cat(
                [
                    expression_params,
                    torch.zeros(
                        expression_params.shape[0], self.n_exp - expression_params.shape[1]
                    ).to(shape_params.device),
                ],
                dim=1,
            )

        if shape_params.shape[1] < self.n_shape:
            shape_params = torch.cat(
                [
                    shape_params,
                    torch.zeros(shape_params.shape[0], self.n_shape - shape_params.shape[1]).to(
                        shape_params.device
                    ),
                ],
                dim=1,
            )

        if zero_expression:
            expression_params = torch.zeros_like(expression_params).to(shape_params.device)
        if zero_jaw:
            jaw_params = torch.zeros_like(jaw_params).to(shape_params.device)
        if zero_shape:
            shape_params = torch.zeros_like(shape_params).to(shape_params.device)
        if zero_pose:
            pose_params = torch.zeros_like(pose_params).to(shape_params.device)

        betas = torch.cat([shape_params, expression_params], dim=1)
        full_pose = torch.cat([pose_params, neck_pose_params, jaw_params, eye_pose_params], dim=1)

        template_vertices = self.v_template.unsqueeze(0).expand(batch_size, -1, -1)

        if eyelid_params is not None:
            template_vertices = (
                template_vertices
                + self.r_eyelid.expand(batch_size, -1, -1) * eyelid_params[:, 1:2, None]
            )
            template_vertices = (
                template_vertices
                + self.l_eyelid.expand(batch_size, -1, -1) * eyelid_params[:, 0:1, None]
            )

        vertices, joints = lbs(
            betas,
            full_pose,
            template_vertices,
            self.shapedirs,
            self.posedirs,
            self.J_regressor,
            self.parents,
            self.lbs_weights,
            dtype=self.dtype,
        )

        lmk_faces_idx = self.lmk_faces_idx.unsqueeze(dim=0).expand(batch_size, -1)
        lmk_bary_coords = self.lmk_bary_coords.unsqueeze(dim=0).expand(batch_size, -1, -1)

        dyn_lmk_faces_idx, dyn_lmk_bary_coords = self._find_dynamic_lmk_idx_and_bcoords(
            full_pose,
            self.dynamic_lmk_faces_idx,
            self.dynamic_lmk_bary_coords,
            self.neck_kin_chain,
            dtype=self.dtype,
        )
        lmk_faces_idx = torch.cat([dyn_lmk_faces_idx, lmk_faces_idx], 1)
        lmk_bary_coords = torch.cat([dyn_lmk_bary_coords, lmk_bary_coords], 1)

        landmarks2d = vertices2landmarks(
            vertices, self.faces_tensor, lmk_faces_idx, lmk_bary_coords
        )
        bz = vertices.shape[0]
        landmarks3d = vertices2landmarks(
            vertices,
            self.faces_tensor,
            self.full_lmk_faces_idx.repeat(bz, 1),
            self.full_lmk_bary_coords.repeat(bz, 1, 1),
        )

        landmarksmp = vertices2landmarks(
            vertices,
            self.faces_tensor,
            self.mp_lmk_faces_idx.repeat(vertices.shape[0], 1),
            self.mp_lmk_bary_coords.repeat(vertices.shape[0], 1, 1),
        )

        ret_dict = {
            "vertices": vertices,
            "lmk_fan": landmarks2d,
            "lmk_fan_3d": landmarks3d,
            "lmk_mp": landmarksmp,
            "joints": joints,
        }

        if self.using_lmk203:
            landmarks203 = vertices2landmarks(
                vertices,
                self.faces_tensor,
                self.lmk_203_faces_idx.repeat(vertices.shape[0], 1),
                self.lmk_203_bary_coords.repeat(vertices.shape[0], 1, 1),
            )
            ret_dict["lmk_203"] = landmarks203

        return ret_dict
