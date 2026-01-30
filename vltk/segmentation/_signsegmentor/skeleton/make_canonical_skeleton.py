import sys
import copy
import torch
import numpy as np

from tqdm import tqdm
from typing import Union
from pathlib import Path

from skeleton.ForwardK import ForwardK
from skeleton.skeleton import HumanSkeleton


sys.path.append(str(Path(__file__).resolve().parent))


canonical_bone_lengths = [
    0.26203918,
    0.08288952,
    0.63106185,
    0.93341273,
    0.75785524,
    0.46401456,
    0.8183763,
    0.21193427,
    0.04013644,
    0.2685016,
    0.07797199,
    0.13330293,
    0.032741852,
    0.04547594,
    0.1095116,
    0.08098035,
    0.06565906,
    0.45159593,
    0.41385528,
    0.3465174,
    0.27033782,
    0.49021438,
    0.27498975,
    0.21063721,
    0.9562021,
    0.5349464,
    0.30269426,
    0.2219877,
    0.90822417,
    0.499571,
    0.27901673,
    0.20646049,
    0.86792743,
    0.39996427,
    0.21974131,
    0.17075571,
]


def make_canonical_skeleton(
    angles: torch.Tensor, skeleton: HumanSkeleton = None, bone_lengths: Union[str, Path, list] = None
) -> torch.Tensor:
    """
    This function takes a skeleton and a set of angles and returns a canonical skeleton.
    :param bone_lengths: Path to skeleton pt file
    :param angles: 104 anlges to convert to canonical skeleton
    :param skeleton: HumanSkeleton object
    :return: canonical skeleton pose
    """
    if isinstance(bone_lengths, str) or isinstance(bone_lengths, Path):
        bone_lengths = torch.load(canonical_bone_lengths)
    elif bone_lengths is None:
        bone_lengths = torch.tensor(canonical_bone_lengths)
    else:
        bone_lengths = torch.tensor(bone_lengths)

    if skeleton is None:
        skeleton = HumanSkeleton("cpu", "mediapipe_spine", False)

    if isinstance(angles, np.ndarray):
        angles = torch.from_numpy(angles)

    left_angles = skeleton.getLeftHandAngles(angles, flip=True)
    angles[:, -left_angles.shape[-1] :] = left_angles
    pose = skeleton.subSamplePose(
        ForwardK.forwardPoseSimple(skeleton, angles, bone_lengths, None)
    )
    return pose
