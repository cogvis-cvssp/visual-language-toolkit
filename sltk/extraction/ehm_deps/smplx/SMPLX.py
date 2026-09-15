import os.path as osp
import pickle

import numpy as np
import torch
import torch.nn as nn

from .lbs import (
    JointsFromVerticesSelector,
    Struct,
    to_np,
    to_tensor,
)

## SMPLX
J14_NAMES = [
    "right_ankle",
    "right_knee",
    "right_hip",
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_wrist",
    "right_elbow",
    "right_shoulder",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "neck",
    "head",
]
SMPLX_names = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "jaw",
    "left_eye_smplx",
    "right_eye_smplx",
    "left_index1",
    "left_index2",
    "left_index3",
    "left_middle1",
    "left_middle2",
    "left_middle3",
    "left_pinky1",
    "left_pinky2",
    "left_pinky3",
    "left_ring1",
    "left_ring2",
    "left_ring3",
    "left_thumb1",
    "left_thumb2",
    "left_thumb3",
    "right_index1",
    "right_index2",
    "right_index3",
    "right_middle1",
    "right_middle2",
    "right_middle3",
    "right_pinky1",
    "right_pinky2",
    "right_pinky3",
    "right_ring1",
    "right_ring2",
    "right_ring3",
    "right_thumb1",
    "right_thumb2",
    "right_thumb3",
    "right_eye_brow1",
    "right_eye_brow2",
    "right_eye_brow3",
    "right_eye_brow4",
    "right_eye_brow5",
    "left_eye_brow5",
    "left_eye_brow4",
    "left_eye_brow3",
    "left_eye_brow2",
    "left_eye_brow1",
    "nose1",
    "nose2",
    "nose3",
    "nose4",
    "right_nose_2",
    "right_nose_1",
    "nose_middle",
    "left_nose_1",
    "left_nose_2",
    "right_eye1",
    "right_eye2",
    "right_eye3",
    "right_eye4",
    "right_eye5",
    "right_eye6",
    "left_eye4",
    "left_eye3",
    "left_eye2",
    "left_eye1",
    "left_eye6",
    "left_eye5",
    "right_mouth_1",
    "right_mouth_2",
    "right_mouth_3",
    "mouth_top",
    "left_mouth_3",
    "left_mouth_2",
    "left_mouth_1",
    "left_mouth_5",
    "left_mouth_4",
    "mouth_bottom",
    "right_mouth_4",
    "right_mouth_5",
    "right_lip_1",
    "right_lip_2",
    "lip_top",
    "left_lip_2",
    "left_lip_1",
    "left_lip_3",
    "lip_bottom",
    "right_lip_3",
    "right_contour_1",
    "right_contour_2",
    "right_contour_3",
    "right_contour_4",
    "right_contour_5",
    "right_contour_6",
    "right_contour_7",
    "right_contour_8",
    "contour_middle",
    "left_contour_8",
    "left_contour_7",
    "left_contour_6",
    "left_contour_5",
    "left_contour_4",
    "left_contour_3",
    "left_contour_2",
    "left_contour_1",
    "head_top",
    "left_big_toe",
    "left_ear",
    "left_eye",
    "left_heel",
    "left_index",
    "left_middle",
    "left_pinky",
    "left_ring",
    "left_small_toe",
    "left_thumb",
    "nose",
    "right_big_toe",
    "right_ear",
    "right_eye",
    "right_heel",
    "right_index",
    "right_middle",
    "right_pinky",
    "right_ring",
    "right_small_toe",
    "right_thumb",
]
extra_names = [
    "head_top",
    "left_big_toe",
    "left_ear",
    "left_eye",
    "left_heel",
    "left_index",
    "left_middle",
    "left_pinky",
    "left_ring",
    "left_small_toe",
    "left_thumb",
    "nose",
    "right_big_toe",
    "right_ear",
    "right_eye",
    "right_heel",
    "right_index",
    "right_middle",
    "right_pinky",
    "right_ring",
    "right_small_toe",
    "right_thumb",
]
SMPLX_names += extra_names

part_indices = {}
part_indices["body"] = np.array(
    [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        123,
        124,
        125,
        126,
        127,
        132,
        134,
        135,
        136,
        137,
        138,
        143,
    ]
)
part_indices["torso"] = np.array(
    [
        0,
        1,
        2,
        3,
        6,
        9,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        22,
        23,
        24,
        55,
        56,
        57,
        58,
        59,
        76,
        77,
        78,
        79,
        80,
        81,
        82,
        83,
        84,
        85,
        86,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
        114,
        115,
        116,
        117,
        118,
        119,
        120,
        121,
        122,
        123,
        124,
        125,
        126,
        127,
        128,
        129,
        130,
        131,
        132,
        133,
        134,
        135,
        136,
        137,
        138,
        139,
        140,
        141,
        142,
        143,
        144,
    ]
)
part_indices["head"] = np.array(
    [
        12,
        15,
        22,
        23,
        24,
        55,
        56,
        57,
        58,
        59,
        60,
        61,
        62,
        63,
        64,
        65,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        79,
        80,
        81,
        82,
        83,
        84,
        85,
        86,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
        114,
        115,
        116,
        117,
        118,
        119,
        120,
        121,
        122,
        123,
        125,
        126,
        134,
        136,
        137,
    ]
)
part_indices["face"] = np.array(
    [
        55,
        56,
        57,
        58,
        59,
        60,
        61,
        62,
        63,
        64,
        65,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        79,
        80,
        81,
        82,
        83,
        84,
        85,
        86,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
        114,
        115,
        116,
        117,
        118,
        119,
        120,
        121,
        122,
    ]
)
part_indices["upper"] = np.array(
    [
        12,
        13,
        14,
        55,
        56,
        57,
        58,
        59,
        60,
        61,
        62,
        63,
        64,
        65,
        66,
        67,
        68,
        69,
        70,
        71,
        72,
        73,
        74,
        75,
        76,
        77,
        78,
        79,
        80,
        81,
        82,
        83,
        84,
        85,
        86,
        87,
        88,
        89,
        90,
        91,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
        114,
        115,
        116,
        117,
        118,
        119,
        120,
        121,
        122,
    ]
)
part_indices["hand"] = np.array(
    [
        20,
        21,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        128,
        129,
        130,
        131,
        133,
        139,
        140,
        141,
        142,
        144,
    ]
)
part_indices["left_hand"] = np.array(
    [20, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 128, 129, 130, 131, 133]
)
part_indices["right_hand"] = np.array(
    [21, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 139, 140, 141, 142, 144]
)
# kinematic tree
head_kin_chain = [15, 12, 9, 6, 3, 0]


class SMPLX(nn.Module):
    """
    Given smplx parameters, this class generates a differentiable SMPLX function
    which outputs a mesh and 3D joints.
    """

    def __init__(
        self,
        smplx_assets_dir,
        flame_assets_dir,
        shared_assets_dir=None,
        n_shape=200,
        n_exp=50,
        with_texture=False,
        check_pose=True,
    ):
        super(SMPLX, self).__init__()
        print("creating the SMPLX Decoder")
        self.n_shape = n_shape
        self.check_pose = check_pose
        self.with_texture = with_texture

        # Cross-model correspondence files live in the shared assets dir under
        # the body_models/ layout.  Fall back to the SMPL-X dir for the legacy
        # self-contained layout where they sat alongside SMPLX_NEUTRAL.npz.
        shared_dir = shared_assets_dir or smplx_assets_dir

        def _shared(name):
            cand = osp.join(shared_dir, name)
            if osp.exists(cand):
                return cand
            return osp.join(smplx_assets_dir, name)

        smplx_model_path = osp.join(smplx_assets_dir, "SMPLX_NEUTRAL.npz")
        ss = np.load(smplx_model_path, allow_pickle=True)
        smplx_model = Struct(**ss)

        flame_model_path = osp.join(flame_assets_dir, "generic_model.pkl")
        with open(flame_model_path, "rb") as f:
            ss = pickle.load(f, encoding="latin1")
            flame_model = Struct(**ss)

        self.dtype = torch.float32
        self.register_buffer(
            "faces_tensor", to_tensor(to_np(smplx_model.f, dtype=np.int64), dtype=torch.long)
        )
        self.register_buffer(
            "flame_faces_tensor", to_tensor(to_np(flame_model.f, dtype=np.int64), dtype=torch.long)
        )
        self.register_buffer(
            "v_template", to_tensor(to_np(smplx_model.v_template), dtype=self.dtype)
        )
        shapedirs = to_tensor(to_np(smplx_model.shapedirs), dtype=self.dtype)
        shapedirs = torch.cat([shapedirs[:, :, :n_shape], shapedirs[:, :, 300 : 300 + n_exp]], 2)
        self.register_buffer("shapedirs", shapedirs)
        num_pose_basis = smplx_model.posedirs.shape[-1]
        posedirs = np.reshape(smplx_model.posedirs, [-1, num_pose_basis]).T
        self.register_buffer("posedirs", to_tensor(to_np(posedirs), dtype=self.dtype))
        self.register_buffer(
            "J_regressor", to_tensor(to_np(smplx_model.J_regressor), dtype=self.dtype)
        )
        parents = to_tensor(to_np(smplx_model.kintree_table[0])).long()
        parents[0] = -1
        self.register_buffer("parents", parents)
        self.register_buffer("lbs_weights", to_tensor(to_np(smplx_model.weights), dtype=self.dtype))
        self.register_buffer(
            "lmk_faces_idx", torch.tensor(smplx_model.lmk_faces_idx, dtype=torch.long)
        )
        self.register_buffer(
            "lmk_bary_coords", torch.tensor(smplx_model.lmk_bary_coords, dtype=self.dtype)
        )
        self.register_buffer(
            "dynamic_lmk_faces_idx",
            torch.tensor(smplx_model.dynamic_lmk_faces_idx, dtype=torch.long),
        )
        self.register_buffer(
            "dynamic_lmk_bary_coords",
            torch.tensor(smplx_model.dynamic_lmk_bary_coords, dtype=self.dtype),
        )
        self.register_buffer("head_kin_chain", torch.tensor(head_kin_chain, dtype=torch.long))

        self.register_buffer(
            "shape_params",
            nn.Parameter(torch.zeros([1, n_shape], dtype=self.dtype), requires_grad=False),
        )
        self.register_buffer(
            "expression_params",
            nn.Parameter(torch.zeros([1, n_exp], dtype=self.dtype), requires_grad=False),
        )
        self.register_buffer(
            "global_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(1, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "head_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(1, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "neck_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(1, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "jaw_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(1, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "eye_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(2, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "body_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(21, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "left_hand_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(15, 1, 1), requires_grad=False
            ),
        )
        self.register_buffer(
            "right_hand_pose",
            nn.Parameter(
                torch.eye(3, dtype=self.dtype).unsqueeze(0).repeat(15, 1, 1), requires_grad=False
            ),
        )

        extra_joint_path = osp.join(smplx_assets_dir, "smplx_extra_joints.yaml")
        if osp.exists(extra_joint_path):
            self.extra_joint_selector = JointsFromVerticesSelector(fname=extra_joint_path)
        self.use_joint_regressor = True
        self.keypoint_names = SMPLX_names
        if self.use_joint_regressor:
            j14_regressor_path = _shared("SMPLX_to_J14.pkl")
            with open(j14_regressor_path, "rb") as f:
                j14_regressor = pickle.load(f, encoding="latin1")
            source = []
            target = []
            for idx, name in enumerate(self.keypoint_names):
                if name in J14_NAMES:
                    source.append(idx)
                    target.append(J14_NAMES.index(name))
            source = np.asarray(source)
            target = np.asarray(target)
            self.register_buffer("source_idxs", torch.from_numpy(source))
            self.register_buffer("target_idxs", torch.from_numpy(target))
            joint_regressor = torch.from_numpy(j14_regressor).to(dtype=torch.float32)
            self.register_buffer("extra_joint_regressor", joint_regressor)
            self.part_indices = part_indices

        self.smplx2flame_ind = np.load(_shared("SMPL-X__FLAME_vertex_ids.npy"))

        # FLAME eyelid offsets: canonical location is the FLAME dir
        # (l_eyelid.npy / r_eyelid.npy); fall back to the legacy names that
        # used to live alongside the SMPL-X model (flame_l_eyelid.npy).
        def _eyelid(canonical, legacy):
            cand = osp.join(flame_assets_dir, canonical)
            if osp.exists(cand):
                return cand
            return osp.join(smplx_assets_dir, legacy)

        self.register_buffer(
            "face_l_eyelid",
            torch.from_numpy(np.load(_eyelid("l_eyelid.npy", "flame_l_eyelid.npy"))).to(
                self.dtype
            )[None],
        )
        self.register_buffer(
            "face_r_eyelid",
            torch.from_numpy(np.load(_eyelid("r_eyelid.npy", "flame_r_eyelid.npy"))).to(
                self.dtype
            )[None],
        )

        lmk_embeddings_mp = np.load(_shared("mediapipe_landmark_embedding.npz"))
        self.register_buffer(
            "mp_lmk_faces_idx",
            torch.from_numpy(lmk_embeddings_mp["lmk_face_idx"].astype("int32")).long(),
        )
        self.register_buffer(
            "mp_lmk_bary_coords", torch.from_numpy(lmk_embeddings_mp["lmk_b_coords"]).to(self.dtype)
        )
        self.lmk_mp_indices = lmk_embeddings_mp["landmark_indices"].tolist()

        with open(_shared("MANO_SMPLX_vertex_ids.pkl"), "rb") as fid:
            self.smplx2mano_ind = pickle.load(fid, encoding="latin1")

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
            self.lmk_203_front_indices = lmk_embeddings_203["landmark_front_indices"].tolist()
            self.lmk_203_left_indices = lmk_embeddings_203["landmark_left_indices"]
            self.lmk_203_right_indices = lmk_embeddings_203["landmark_right_indices"]
        left_hand_center = self.v_template[self.smplx2mano_ind["left_hand"], :].mean(0)
        right_hand_center = self.v_template[self.smplx2mano_ind["right_hand"], :].mean(0)
        self.register_buffer("left_hand_center", left_hand_center)
        self.register_buffer("right_hand_center", right_hand_center)
