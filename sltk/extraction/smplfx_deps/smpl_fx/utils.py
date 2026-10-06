from dataclasses import dataclass

import numpy as np
import torch
from smplx.utils import Tensor


# Added from Pixel3DMM
def load_eyelids(path: str, dtype=torch.float32) -> Tensor:
    blendshapes = torch.from_numpy(np.load(path)).to(dtype=dtype)[None]
    return blendshapes

# Mapping for ease of use (Copied from SOKE)

@dataclass
class SOKE_mapping:
    vertex_idx: dict  # MUST BE LOADED FROM SMPLX
    J_regressor_idx = {"pelvis": 0, "lwrist": 20, "rwrist": 21, "neck": 12}

    # original SMPLX joint set
    orig_joint_num = 53  # 22 (body joints) + 30 (hand joints) + 1 (face jaw joint)
    orig_joints_name = (
        "Pelvis",
        "L_Hip",
        "R_Hip",
        "Spine_1",
        "L_Knee",
        "R_Knee",
        "Spine_2",
        "L_Ankle",
        "R_Ankle",
        "Spine_3",
        "L_Foot",
        "R_Foot",
        "Neck",
        "L_Collar",
        "R_Collar",
        "Head",
        "L_Shoulder",
        "R_Shoulder",
        "L_Elbow",
        "R_Elbow",
        "L_Wrist",
        "R_Wrist",  # body joints
        "L_Index_1",
        "L_Index_2",
        "L_Index_3",
        "L_Middle_1",
        "L_Middle_2",
        "L_Middle_3",
        "L_Pinky_1",
        "L_Pinky_2",
        "L_Pinky_3",
        "L_Ring_1",
        "L_Ring_2",
        "L_Ring_3",
        "L_Thumb_1",
        "L_Thumb_2",
        "L_Thumb_3",  # left hand joints
        "R_Index_1",
        "R_Index_2",
        "R_Index_3",
        "R_Middle_1",
        "R_Middle_2",
        "R_Middle_3",
        "R_Pinky_1",
        "R_Pinky_2",
        "R_Pinky_3",
        "R_Ring_1",
        "R_Ring_2",
        "R_Ring_3",
        "R_Thumb_1",
        "R_Thumb_2",
        "R_Thumb_3",  # right hand joints
        "Jaw",  # face jaw joint
    )
    orig_flip_pairs = (
        (1, 2),
        (4, 5),
        (7, 8),
        (10, 11),
        (13, 14),
        (16, 17),
        (18, 19),
        (20, 21),  # body joints
        (22, 37),
        (23, 38),
        (24, 39),
        (25, 40),
        (26, 41),
        (27, 42),
        (28, 43),
        (29, 44),
        (30, 45),
        (31, 46),
        (32, 47),
        (33, 48),
        (34, 49),
        (35, 50),
        (36, 51),  # hand joints
    )

    joint_num = 137  # 25 (body joints) + 40 (hand joints) + 72 (face keypoints)
    joints_name = (
        "Pelvis",
        "L_Hip",
        "R_Hip",
        "L_Knee",
        "R_Knee",
        "L_Ankle",
        "R_Ankle",
        "Neck",
        "L_Shoulder",
        "R_Shoulder",
        "L_Elbow",
        "R_Elbow",
        "L_Wrist",
        "R_Wrist",
        "L_Big_toe",
        "L_Small_toe",
        "L_Heel",
        "R_Big_toe",
        "R_Small_toe",
        "R_Heel",
        "L_Ear",
        "R_Ear",
        "L_Eye",
        "R_Eye",
        "Nose",  # body joints
        "L_Thumb_1",
        "L_Thumb_2",
        "L_Thumb_3",
        "L_Thumb_4",
        "L_Index_1",
        "L_Index_2",
        "L_Index_3",
        "L_Index_4",
        "L_Middle_1",
        "L_Middle_2",
        "L_Middle_3",
        "L_Middle_4",
        "L_Ring_1",
        "L_Ring_2",
        "L_Ring_3",
        "L_Ring_4",
        "L_Pinky_1",
        "L_Pinky_2",
        "L_Pinky_3",
        "L_Pinky_4",  # left hand joints
        "R_Thumb_1",
        "R_Thumb_2",
        "R_Thumb_3",
        "R_Thumb_4",
        "R_Index_1",
        "R_Index_2",
        "R_Index_3",
        "R_Index_4",
        "R_Middle_1",
        "R_Middle_2",
        "R_Middle_3",
        "R_Middle_4",
        "R_Ring_1",
        "R_Ring_2",
        "R_Ring_3",
        "R_Ring_4",
        "R_Pinky_1",
        "R_Pinky_2",
        "R_Pinky_3",
        "R_Pinky_4",  # right hand joints
        *[
            "Face_" + str(i) for i in range(1, 73)
        ],  # face keypoints (too many keypoints... omit real names. have same name of keypoints defined in FLAME class)
    )

    flip_pairs = (
        (1, 2),
        (3, 4),
        (5, 6),
        (8, 9),
        (10, 11),
        (12, 13),
        (14, 17),
        (15, 18),
        (16, 19),
        (20, 21),
        (22, 23),  # body joints
        (25, 45),
        (26, 46),
        (27, 47),
        (28, 48),
        (29, 49),
        (30, 50),
        (31, 51),
        (32, 52),
        (33, 53),
        (34, 54),
        (35, 55),
        (36, 56),
        (37, 57),
        (38, 58),
        (39, 59),
        (40, 60),
        (41, 61),
        (42, 62),
        (43, 63),
        (44, 64),  # hand joints
        (67, 68),  # face eyeballs
        (69, 78),
        (70, 77),
        (71, 76),
        (72, 75),
        (73, 74),  # face eyebrow
        (83, 87),
        (84, 86),  # face below nose
        (88, 97),
        (89, 96),
        (90, 95),
        (91, 94),
        (92, 99),
        (93, 98),  # face eyes
        (100, 106),
        (101, 105),
        (102, 104),
        (107, 111),
        (108, 110),  # face mouth
        (112, 116),
        (113, 115),
        (117, 119),  # face lip
        (120, 136),
        (121, 135),
        (122, 134),
        (123, 133),
        (124, 132),
        (125, 131),
        (126, 130),
        (127, 129),  # face contours
    )
    joint_idx = np.array(
        [
            0,
            1,
            2,
            4,
            5,
            7,
            8,
            12,
            16,
            17,
            18,
            19,
            20,
            21,
            60,
            61,
            62,
            63,
            64,
            65,
            59,
            58,
            57,
            56,
            55,  # body joints
            37,
            38,
            39,
            66,
            25,
            26,
            27,
            67,
            28,
            29,
            30,
            68,
            34,
            35,
            36,
            69,
            31,
            32,
            33,
            70,  # left hand joints
            52,
            53,
            54,
            71,
            40,
            41,
            42,
            72,
            43,
            44,
            45,
            73,
            49,
            50,
            51,
            74,
            46,
            47,
            48,
            75,  # right hand joints
            22,
            15,  # jaw, head
            57,
            56,  # eyeballs
            76,
            77,
            78,
            79,
            80,
            81,
            82,
            83,
            84,
            85,  # eyebrow
            86,
            87,
            88,
            89,  # nose
            90,
            91,
            92,
            93,
            94,  # below nose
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
            106,  # eyes
            107,  # right mouth
            108,
            109,
            110,
            111,
            112,  # upper mouth
            113,  # left mouth
            114,
            115,
            116,
            117,
            118,  # lower mouth
            119,  # right lip
            120,
            121,
            122,  # upper lip
            123,  # left lip
            124,
            125,
            126,  # lower lip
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
            143,  # face contour
        ],
        dtype=int,
    )

    vertex_part2idx = {
        "upper_body": [],
        "body": [],
        "lhand": [],
        "rhand": [],
        "hand": [],
        "face": [],
    }

    # changed SMPLX joint set for PositionNet prediction
    pos_joint_num = 65  # 25 (body joints) + 40 (hand joints)
    pos_joints_name = (
        "Pelvis",
        "L_Hip",
        "R_Hip",
        "L_Knee",
        "R_Knee",
        "L_Ankle",
        "R_Ankle",
        "Neck",
        "L_Shoulder",
        "R_Shoulder",
        "L_Elbow",
        "R_Elbow",
        "L_Wrist",
        "R_Wrist",
        "L_Big_toe",
        "L_Small_toe",
        "L_Heel",
        "R_Big_toe",
        "R_Small_toe",
        "R_Heel",
        "L_Ear",
        "R_Ear",
        "L_Eye",
        "R_Eye",
        "Nose",  # body joints
        "L_Thumb_1",
        "L_Thumb_2",
        "L_Thumb_3",
        "L_Thumb_4",
        "L_Index_1",
        "L_Index_2",
        "L_Index_3",
        "L_Index_4",
        "L_Middle_1",
        "L_Middle_2",
        "L_Middle_3",
        "L_Middle_4",
        "L_Ring_1",
        "L_Ring_2",
        "L_Ring_3",
        "L_Ring_4",
        "L_Pinky_1",
        "L_Pinky_2",
        "L_Pinky_3",
        "L_Pinky_4",  # left hand joints
        "R_Thumb_1",
        "R_Thumb_2",
        "R_Thumb_3",
        "R_Thumb_4",
        "R_Index_1",
        "R_Index_2",
        "R_Index_3",
        "R_Index_4",
        "R_Middle_1",
        "R_Middle_2",
        "R_Middle_3",
        "R_Middle_4",
        "R_Ring_1",
        "R_Ring_2",
        "R_Ring_3",
        "R_Ring_4",
        "R_Pinky_1",
        "R_Pinky_2",
        "R_Pinky_3",
        "R_Pinky_4",  # right hand joints
    )

    def __post_init__(self):
        # Calculated attributes
        self.orig_root_joint_idx = self.orig_joints_name.index("Pelvis")
        self.orig_joint_part = {
            "body": range(
                self.orig_joints_name.index("Pelvis"),
                self.orig_joints_name.index("R_Wrist") + 1,
            ),
            "lhand": range(
                self.orig_joints_name.index("L_Index_1"),
                self.orig_joints_name.index("L_Thumb_3") + 1,
            ),
            "rhand": range(
                self.orig_joints_name.index("R_Index_1"),
                self.orig_joints_name.index("R_Thumb_3") + 1,
            ),
            "face": range(
                self.orig_joints_name.index("Jaw"),
                self.orig_joints_name.index("Jaw") + 1,
            ),
        }

        self.root_joint_idx = self.joints_name.index("Pelvis")
        self.lwrist_idx = self.joints_name.index("L_Wrist")
        self.rwrist_idx = self.joints_name.index("R_Wrist")
        self.neck_idx = self.joints_name.index("Neck")

        self.joint_part = {
            "upper_body": list(
                range(
                    self.joints_name.index("Neck"),
                    self.joints_name.index("R_Wrist") + 1,
                )
            )
            + list(
                range(
                    self.joints_name.index("L_Ear"), self.joints_name.index("Nose") + 1
                )
            ),
            "lhand": range(
                self.joints_name.index("L_Thumb_1"),
                self.joints_name.index("L_Pinky_4") + 1,
            ),
            "rhand": range(
                self.joints_name.index("R_Thumb_1"),
                self.joints_name.index("R_Pinky_4") + 1,
            ),
            "hand": range(
                self.joints_name.index("L_Thumb_1"),
                self.joints_name.index("R_Pinky_4") + 1,
            ),
            "face": range(
                self.joints_name.index("Face_1"), self.joints_name.index("Face_72") + 1
            ),
        }

        self.joint_part2idx = {}
        for k, v in self.joint_part.items():
            self.joint_part2idx[k] = list(self.joint_idx[v])

        self.pos_joint_part = {
            "body": range(
                self.pos_joints_name.index("Pelvis"),
                self.pos_joints_name.index("Nose") + 1,
            ),
            "lhand": range(
                self.pos_joints_name.index("L_Thumb_1"),
                self.pos_joints_name.index("L_Pinky_4") + 1,
            ),
            "rhand": range(
                self.pos_joints_name.index("R_Thumb_1"),
                self.pos_joints_name.index("R_Pinky_4") + 1,
            ),
            "hand": range(
                self.pos_joints_name.index("L_Thumb_1"),
                self.pos_joints_name.index("R_Pinky_4") + 1,
            ),
        }
        self.pos_joint_part["L_MCP"] = [
            self.pos_joints_name.index("L_Index_1") - len(self.pos_joint_part["body"]),
            self.pos_joints_name.index("L_Middle_1") - len(self.pos_joint_part["body"]),
            self.pos_joints_name.index("L_Ring_1") - len(self.pos_joint_part["body"]),
            self.pos_joints_name.index("L_Pinky_1") - len(self.pos_joint_part["body"]),
        ]
        self.pos_joint_part["R_MCP"] = [
            self.pos_joints_name.index("R_Index_1")
            - len(self.pos_joint_part["body"])
            - len(self.pos_joint_part["lhand"]),
            self.pos_joints_name.index("R_Middle_1")
            - len(self.pos_joint_part["body"])
            - len(self.pos_joint_part["lhand"]),
            self.pos_joints_name.index("R_Ring_1")
            - len(self.pos_joint_part["body"])
            - len(self.pos_joint_part["lhand"]),
            self.pos_joints_name.index("R_Pinky_1")
            - len(self.pos_joint_part["body"])
            - len(self.pos_joint_part["lhand"]),
        ]

        # Derived values
        vertex_groups = {
            "upper_body": [
                "leftArm",
                "leftForeArm",
                "leftShoulder",
                "neck",
                "rightArm",
                "rightForeArm",
                "rightShoulder",
            ],
            "body": [
                "rightUpLeg",
                "leftArm",
                "head",
                "leftEye",
                "rightEye",
                "leftLeg",
                "leftToeBase",
                "leftFoot",
                "spine1",
                "spine2",
                "leftShoulder",
                "rightShoulder",
                "rightFoot",
                "rightArm",
                "rightLeg",
                "leftForeArm",
                "rightForeArm",
                "rightToeBase",
                "spine",
                "leftUpLeg",
                "eyeballs",
                "hips",
            ],
            "lhand": ["leftHand", "leftHandIndex1"],
            "rhand": ["rightHand", "rightHandIndex1"],
            "hand": ["leftHand", "leftHandIndex1", "rightHand", "rightHandIndex1"],
            "face": ["eyeballs", "leftEye", "rightEye", "head"],
        }
        for k, v in vertex_groups.items():
            for p in v:
                self.vertex_part2idx[k].extend(self.vertex_idx[p])
