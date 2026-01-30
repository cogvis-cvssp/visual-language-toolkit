import sys
import torch
import numpy as np

from typing import Union
from scipy.signal import butter, filtfilt

from skeleton.skeleton_media_pipe import JOINTS
from skeleton.make_canonical_skeleton import make_canonical_skeleton


sys.path.append("..")


def normalise_pose(
    pose: torch.Tensor,
    lp_filter: int = False,
    zero_neck: bool = False,
    norm_rotation: bool = False,
    angles2pose: bool = False,
    pre_normed: bool = False,
    **kwargs: dict,
):
    if pose.dtype != torch.float32:
        pose = pose.to(torch.float32)

    # skip norm then return
    if pre_normed:
        if pose.shape[-1] == 3:
            pose = pose.flatten(-2, -1)
        return pose

    data_type = "pose"
    # don't normalise if the pose is in angles
    if pose.shape[-1] == 104:
        data_type = "angles"

    # convert angles to pose
    if angles2pose and data_type == "angles":
        pose = make_canonical_skeleton(angles=pose)
        data_type = "pose"

    # apply low pass filter
    if lp_filter > 0 and data_type == 'pose':
        pose = apply_low_pass_filter(pose)

    # zero neck
    if zero_neck and data_type == 'pose':
        pose = zero_root_neck(pose)

    # remove rotation
    if norm_rotation and data_type == 'pose':
        try:
            pose = apply_rotation_norm(pose)
        except:
            print("Error in rotation norm, skipping...")

    if data_type == 'pose' and pose.shape[-1] == 3:
        pose = pose.flatten(-2, -1)

    return pose


def zero_root_neck(pose_data: torch.Tensor, gt_keypoint: int = 0):
    l = pose_data[..., JOINTS["LShoulder"], :]
    r = pose_data[..., JOINTS["RShoulder"], :]
    mid = (l + r) / 2
    mid = mid.unsqueeze(dim=-2).repeat([1, pose_data.shape[-2], 1])
    pose_data = pose_data - mid
    return pose_data


def apply_low_pass_filter(pose_sequence, cutoff_freq=15, fs=60):
    """
    Applies a low-pass filter to smooth the movement in a MediaPipe pose sequence.

    Args:
        pose_sequence (ndarray): MediaPipe pose sequence of shape (N, 61, 3).
        cutoff_freq (float): Cutoff frequency for the low-pass filter (in Hz). Default is 5.
        fs (float): Sampling frequency of the pose sequence (in Hz). Default is 30.

    Returns:
        ndarray: Smoothed pose sequence of the same shape as the input.

    """
    # Normalize cutoff frequency
    normalized_cutoff = cutoff_freq / (0.5 * fs)

    # Create low-pass Butterworth filter coefficients
    b, a = butter(4, normalized_cutoff, btype="low", analog=False)

    # Apply the filter along each dimension
    smoothed_sequence = np.apply_along_axis(
        lambda x: filtfilt(b, a, x, padtype=None), axis=0, arr=pose_sequence
    )
    return torch.Tensor(smoothed_sequence).clone().detach()


def apply_rotation_norm(pose_data: torch.Tensor):
    # lShoulder = pose_data[:, JOINTS["LShoulder"], :]
    # rShoulder = pose_data[:, JOINTS["RShoulder"], :]
    lhip = pose_data[..., JOINTS["LHip"], :]
    rhip = pose_data[..., JOINTS["RHip"], :]
    length = torch.mean(torch.sqrt(torch.sum((lhip - rhip) ** 2, dim=-1)) / 2)
    # length = torch.linalg.norm(lhip - rhip, dim=-1) / 2
    x_plane = torch.Tensor(
        [
            [0, 0, 0],
            [-length, torch.mean(lhip[..., 1]), 0],
            [length, torch.mean(lhip[..., 1]), 0],
        ]
    )
    pose_data = rot_a2b(pose_data, x_plane)
    # self.plot.scatter(x_plane[:, 0], x_plane[:, 1], x_plane[:, 2], color='blue')
    # ax[0].scatter(x_plane[:, 0], x_plane[:, 1], x_plane[:, 2], color='blue')
    return pose_data


# def normalise_rotation(pose_data: torch.Tensor):
#     """
#     Normalise pose data
#     :param pose_data: pose data
#     :return:
#     """
#     # zero neck
#     try:
#         l = pose_data[:, JOINTS["LHip"], :]
#         r = pose_data[:, JOINTS["RHip"], :]
#         mid = (l + r) / 2
#         mid = mid.unsqueeze(dim=1).repeat([1, pose_data.shape[1], 1])
#         pose_data = pose_data - mid
#
#         # remove rotation
#
#         p1_joint = "LShoulder"
#         p2_joint = "RShoulder"
#         lhip = pose_data[:, JOINTS[p1_joint], :]
#         rhip = pose_data[:, JOINTS[p2_joint], :]
#         length = torch.mean(torch.sqrt(torch.sum((lhip - rhip) ** 2, dim=-1)) / 2)
#         x_plane = torch.Tensor(
#             [
#                 [0, 0, 0],
#                 [-length, torch.mean(lhip[:, 1]), 0],
#                 [length, torch.mean(rhip[:, 1]), 0],
#             ]
#         )
#         pose_data = rot_a2b(pose_data, x_plane, p1_joint, p2_joint)
#         error = False
#     except Exception as e:
#         print(f"normalise error {e}, skipping")
#         error = True
#
#     return pose_data


def rot_a2b(
    a: torch.Tensor, b: torch.Tensor, a1_joint: str = "LHip", a2_joint: str = "RHip"
):
    shape = len(a.shape)
    if shape == 3:
        batch_size, n_points, _ = a.shape
    elif shape == 4:
        batch_size, window_size, n_points, _ = a.shape
    else:
        raise ValueError(f"Unknown shape of a: {a.shape}")

    def rotationFrom2Vectors(v1, v2):
        """
        v1 / v2 : (batch_size, 3)
        """
        assert v1.shape == v2.shape and v1.shape[-1] == 3 and v1.ndim == 2

        v1 = v1 / torch.linalg.norm(v1, dim=1, keepdim=True)
        v2 = v2 / torch.linalg.norm(v2, dim=1, keepdim=True)
        normal = torch.cross(v1, v2)
        normal = normal / torch.linalg.norm(normal, dim=1, keepdim=True)
        v2_ = torch.cross(normal, v1)

        R = torch.stack([v1, v2_, normal], dim=1)

        # Check if each rotation matrix is valid
        assert torch.allclose(
            R @ R.transpose(1, 2),
            torch.eye(3).unsqueeze(0).expand_as(R),
            rtol=1e-4,
            atol=1e-4,
        )
        assert torch.allclose(
            R.transpose(1, 2) @ R,
            torch.eye(3).unsqueeze(0).expand_as(R),
            rtol=1e-4,
            atol=1e-4,
        )

        return R

    if shape == 4:
        a_1 = a[:, :, (JOINTS[a1_joint]), :].flatten(0, 1)
        a_2 = a[:, :, (JOINTS[a2_joint]), :].flatten(0, 1)
    else:
        a_1 = a[..., (JOINTS[a1_joint]), :]
        a_2 = a[..., (JOINTS[a2_joint]), :]

    b_1 = b[1, :]
    b_2 = b[2, :]

    R3 = rotationFrom2Vectors(b_1.unsqueeze(0), b_2.unsqueeze(0))
    R3 = torch.transpose(R3, -1, -2)
    R4 = rotationFrom2Vectors(a_1, a_2)
    R4 = torch.transpose(R4, -1, -2)

    if shape == 4:
        pts2 = a.flatten(0, 1)
    else:
        pts2 = a
    R_rel_2 = R3 @ torch.transpose(R4, -1, -2)
    pts2_new_2 = R_rel_2 @ torch.transpose(pts2, -1, -2)
    new_a = torch.transpose(pts2_new_2, -1, -2)

    # plot results
    # t = torch.cat((arm[0][0].cpu(), new_a[0].cpu()), dim=-2)
    # plot_poses(poses=t, connections=ARM_HAND_EDGES, black_point=2)
    if shape == 4:
        new_a = torch.reshape(new_a, (batch_size, window_size, n_points, 3))
    else:
        new_a = torch.reshape(new_a, (batch_size, n_points, 3))

    return new_a


def normalise_hand(input_poses: torch.Tensor, part_filter: str = "rhand"):
    # use arm to remove rotation
    input_poses = normalize_rotation(pose=input_poses, pfilter=part_filter)
    # extract hand
    input_poses = (
        extract_pose(poses=input_poses, body_filter=part_filter)
        if part_filter is not None
        else input_poses
    )
    # remove rotation use hand
    input_poses = remove_rotation(pose=input_poses, pfilter=part_filter)
    # set keu point to zero, default is wrist
    input_poses = zero_keypoint(
        pose=input_poses, keypoint=0
    )  # rwirst is now 0, as the hand has been extracted
    return input_poses


def extract_pose(poses: torch.Tensor = None, body_filter: str = None):
    """
    crop data to one hand l or r
    :param poses: [BATCH x NUM_PTS x 3] or [NUM_PTS x 3]
    :param body_filter: Overwrite the default filter
    :return: l or r hand pose
    """
    # choose hand
    if body_filter == "r" or body_filter == "rhand":
        poses = poses[..., 19:40, :]
    else:
        raise TypeError(f"Unknown hand: {body_filter}")

    return poses


def zero_keypoint(pose: torch.Tensor, keypoint: int):
    """
    zero the keypoint of the pose
    :param pose: pose data F x 61 x 3
    :param keypoint: index of the keypoint
    :return: pose data F x 61 x 3
    """
    point = pose[:, keypoint, :]
    mid = point.unsqueeze(dim=1).repeat([1, pose.shape[1], 1])
    return pose - mid


def remove_rotation(pose: torch.Tensor = None, pfilter: str = None):
    """
    Remove all ratation from the hand. Fix the plam of hand on to the x-z plane.
    The palm is defined by the wrist and the knuckles of the index and pinky finger.
    :param pose: [NUM_PTS x 3]
    :param pfilter: body part filter
    :return:
    """
    if "hand" in pfilter:
        wrist = 0  # wrist (global point 19)
        knuckle_index = 5
        knuckle_pinky = 17
    else:
        raise ValueError(f"Unknown hand: {pfilter}")

    fixed_pose = normalize_rotation(
        pose=pose, zero_point=wrist, rotate_keypoint=knuckle_pinky, pfilter=pfilter
    )
    # fixed_pose = normalize_rotaion(pose=fixed_pose, zero_keypioint=wrist, rotate_keypoint=knuckle_index)
    # cal angle for x and y,
    angle = torch.atan2(
        fixed_pose[:, knuckle_index, 1], fixed_pose[:, knuckle_index, 0]
    )
    angle = angle.unsqueeze(-1).expand(pose.shape[:-1])

    # cal rotation matrix to rotate around the Z-axis
    # angle = torch.ones_like(angle) * math.pi
    cos = torch.cos(-angle)
    sin = torch.sin(-angle)
    rotation_matrix = (
        torch.stack(
            [
                cos,
                -sin,
                torch.zeros_like(angle),
                sin,
                cos,
                torch.zeros_like(angle),
                torch.zeros_like(angle),
                torch.zeros_like(angle),
                torch.ones_like(angle),
            ],
            dim=1,
        )
        .permute(0, 2, 1)
        .view(pose.shape[0], pose.shape[1], 3, 3)
    )
    # Apply the rotation matrix to the vector
    rotated_pose = torch.matmul(rotation_matrix, fixed_pose.unsqueeze(-1)).squeeze(-1)

    return rotated_pose


def normalize_rotation(
    pose: torch.Tensor = None,
    zero_point: Union[int, bool] = False,
    rotate_keypoint: Union[bool, int] = False,
    pfilter: str = None,
):
    """
    Use the arm to normlaize the rotation so the hand is always pointing down,
    leaving the degree of freedom for the wrist
    :param pose: pose to be nomalized [BATCH x NUM_PTS x 3]
    :param zero_point: if true, rotate keyping to 0 rotation
    :param rotate_keypoint: if true, rotate keyping to 0 rotation
    :param pfilter: body part filter
    :return: new pose
    """
    if not zero_point and not rotate_keypoint:
        if pfilter == "lhand":
            wrist_p = 5
            # set R elbow to 0, 0, 0
            norm_p = 4
            zero_point = norm_p
            rotate_keypoint = wrist_p
        elif pfilter == "rhand":
            wrist_p = 2
            # set L elbow to 0, 0, 0
            norm_p = 1
            zero_point = norm_p
            rotate_keypoint = wrist_p
        else:
            print("WARNING: Unknown point to rotate, Skipping")
            return pose

    pose = zero_keypoint(pose, zero_point)
    # cal angle for x and y,
    angle = torch.atan2(pose[:, rotate_keypoint, 1], pose[:, rotate_keypoint, 0])
    angle = angle.unsqueeze(-1).expand(pose.shape[:-1])

    # cal rotation matrix to rotate around the Z-axis
    cos = torch.cos(-angle)
    sin = torch.sin(-angle)
    rotation_matrix = (
        torch.stack(
            [
                cos,
                -sin,
                torch.zeros_like(angle),
                sin,
                cos,
                torch.zeros_like(angle),
                torch.zeros_like(angle),
                torch.zeros_like(angle),
                torch.ones_like(angle),
            ],
            dim=1,
        )
        .permute(0, 2, 1)
        .view(pose.shape[0], pose.shape[1], 3, 3)
    )
    # Apply the rotation matrix to the vector
    rotated_pose = torch.matmul(rotation_matrix, pose.unsqueeze(-1)).squeeze(-1)

    # cal angle for x and z
    angle = torch.atan2(
        rotated_pose[:, rotate_keypoint, 0], rotated_pose[:, rotate_keypoint, 2]
    )
    angle = angle.unsqueeze(-1).expand(pose.shape[:-1])
    # cal rotation matrix to rotate around the Y-axis
    cos = torch.cos(-angle)
    sin = torch.sin(-angle)
    rotation_matrix = (
        torch.stack(
            [
                cos,
                torch.zeros_like(angle),
                sin,
                torch.zeros_like(angle),
                torch.ones_like(angle),
                torch.zeros_like(angle),
                -sin,
                torch.zeros_like(angle),
                cos,
            ],
            dim=1,
        )
        .permute(0, 2, 1)
        .view(pose.shape[0], pose.shape[1], 3, 3)
    )
    # Aapply the rotation matrix to the vector
    rotated_pose = torch.matmul(rotation_matrix, rotated_pose.unsqueeze(-1)).squeeze(-1)

    return rotated_pose


def tmp_BSLCP_make_norm_dataset():
    import copy

    from tqdm import tqdm

    from pathlib import Path
    from skeleton.ForwardK import ForwardK
    from skeleton.skeleton import HumanSkeleton
    from skeleton.pose_normalizations import normalise_pose
    from helpers import load_pickle_file, save_pickle_file

    data_path = Path(
        "/home/hw00711/Documents/sign_stitching/data/BSLCP/translation_annoatations/T2P"
    )
    output_path = Path(
        "/home/hw00711/Documents/sign_stitching/data/BSLCP/translation_annoatations/T2P-normalized"
    )
    pickel_path = Path(
        "/home/hw00711/Documents/sign_stitching/data/BSLCP/translation_annoatations/back_translation_data"
    )
    output_pickel_path = Path(
        "/home/hw00711/Documents/sign_stitching/data/BSLCP/translation_annoatations/back_translation_data/normalized"
    )
    bone_lengths = torch.load(
        "/home/hw00711/Documents/sign_stitching/data/canonical_skeleton.pt"
    )
    skeleton = HumanSkeleton("cpu", "mediapipe_spine", False)

    for split in ["train", "val", "test"]:
        data = torch.load(data_path / f"{split}.pt")
        output_data = copy.deepcopy(data)

        pickel_data = load_pickle_file(pickel_path / f"{split}.pickle")
        output_pickel_data = copy.deepcopy(pickel_data)

        output_data[
            "Note"
        ] = "this datase has been normalized, LP filter 15Hz, neck is at (0, 0, 0) and hips are fixed on axis"
        for k, v in tqdm(data["sequences"].items()):
            pose = make_canonical_skeleton(
                bone_lengths=bone_lengths, angles=v["angles_3d"], skeleton=skeleton
            )

            pose = normalise_pose(
                pose, low_pass_filter=True, zero_neck=True, norm_rotation=True
            )

            output_data["sequences"][k]["pose_3d"] = pose
            if k not in output_pickel_data.keys():
                continue
            output_pickel_data[k]["pose"] = pose

        torch.save(output_data, output_path / f"{split}.pt")
        save_pickle_file(output_pickel_data, output_pickel_path / f"{split}.pickle")