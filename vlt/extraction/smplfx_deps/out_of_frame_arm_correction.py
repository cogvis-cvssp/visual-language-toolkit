import torch
from . import rotation_conversions

from .utils import interpolateTensors
from .smpl_fx.utils_3d import matrix_to_rotation_6d, rotation_6d_to_matrix
from .utils_smplx import preserveAnatomicalWrist



def _rebasedInit(tensor_init_block, tensor_init_ref, tensor_ref):
    """`tensor_init_block`, rigidly rotated so that it meets `tensor_ref` at the boundary frame.

    A run of failed frames at the very start or end of a sequence has a successful neighbour on
    one side only, so there is nothing to interpolate between and the init is all there is. Copying
    the boundary frame's value across the whole run freezes the joint -- the limb then has to swing
    around a nailed-down child joint and snaps back the moment the run ends. Taking the init's own
    per-frame motion instead keeps the joint moving, and the constant offset that lines it up with
    the boundary frame keeps it continuous there.
    """
    offset = tensor_ref @ tensor_init_ref.transpose(-1, -2)          # C such that C @ init_ref == ref
    return offset[None] @ tensor_init_block


def failedReplacement(tensor, tensor_init, mask_failed, idx_start, idx_end):
    assert tensor.ndim == 4, 'expected rotation matrices'
    assert mask_failed.ndim == 1
    assert tensor.shape[0] == mask_failed.shape[0]

    last_successful_idx = -1
    
    for frame_idx, failed in enumerate(mask_failed):
        if not failed:
            if last_successful_idx != frame_idx - 1:
                if last_successful_idx == -1:
                    tensor[:frame_idx, idx_start:idx_end] = _rebasedInit(
                        tensor_init[:frame_idx, idx_start:idx_end],
                        tensor_init[frame_idx, idx_start:idx_end],
                        tensor[frame_idx, idx_start:idx_end])
                else:
                    tensor[last_successful_idx+1:frame_idx, idx_start:idx_end] = interpolateTensors(
                        tensor[last_successful_idx, idx_start:idx_end],
                        tensor[frame_idx, idx_start:idx_end],
                        frame_idx - last_successful_idx - 1,
                        is_rotation_mat=True
                    )
            last_successful_idx = frame_idx
            
    if last_successful_idx == -1:
        tensor[:, idx_start:idx_end] = tensor_init[0, idx_start:idx_end].clone()
        return tensor

    if last_successful_idx != len(mask_failed) - 1:
        tensor[last_successful_idx+1:, idx_start:idx_end] = _rebasedInit(
            tensor_init[last_successful_idx+1:, idx_start:idx_end],
            tensor_init[last_successful_idx, idx_start:idx_end],
            tensor[last_successful_idx, idx_start:idx_end])

    return tensor


def correctSingleArm(poses_2d_weights, body_pose, success_hand, body_pose_init, 
                     wrist_idx, elbow_idx, smplx_wrist_angle_idx, 
                     smplx_elbow_angle_idx, smplx_upper_arm_angle_idx, 
                     smplx_shoulder_angle_idx, eps=1e-5, conv='ZYX', hand_side=''):
    """
    Applies cascading failure correction for a single arm.
    """
    
    # Determine which parts of the arm failed
    wrist_failed = poses_2d_weights[:, wrist_idx] < eps
    elbow_failed = poses_2d_weights[:, elbow_idx] < eps
    hand_failed = ~success_hand
    
    wrist_hand_failed = torch.logical_and(wrist_failed, hand_failed)
    elbow_wrist_hand_failed = torch.logical_and(elbow_failed, wrist_hand_failed)

    # 1. Correct Wrist (if Hand failed)
    if hand_failed.any():
        print(f'Correcting wrist angles for frames where {hand_side} hand keypoints failed. In total {hand_failed.sum().item()}/{len(hand_failed)} frames will be corrected.')
        body_pose = failedReplacement(body_pose, body_pose_init, hand_failed, smplx_wrist_angle_idx, smplx_wrist_angle_idx + 1)
        body_pose[:, smplx_wrist_angle_idx] = preserveAnatomicalWrist(body_pose[:, smplx_wrist_angle_idx].clone(), conv)

    # 2. Correct Elbow (if Hand AND Wrist failed)
    if wrist_hand_failed.any():
        print(f'Correcting elbow angles for frames where {hand_side} hand AND wrist keypoints failed. In total {wrist_hand_failed.sum().item()}/{len(wrist_hand_failed)} frames will be corrected.')
        body_pose = failedReplacement(body_pose, body_pose_init, wrist_hand_failed, smplx_elbow_angle_idx, smplx_elbow_angle_idx + 1)

        body_pose = failedReplacement(body_pose, body_pose_init, wrist_hand_failed, smplx_upper_arm_angle_idx, smplx_upper_arm_angle_idx + 1)
        body_pose = failedReplacement(body_pose, body_pose_init, wrist_hand_failed, smplx_shoulder_angle_idx, smplx_shoulder_angle_idx + 1)

    # # 3. Correct Upper Arm & Shoulder (if Hand, Wrist, AND Elbow failed)
    # if elbow_wrist_hand_failed.any():
    #     body_pose = failedReplacement(body_pose, body_pose_init, elbow_wrist_hand_failed, smplx_upper_arm_angle_idx*3, smplx_upper_arm_angle_idx*3 + 3)
    #     body_pose = failedReplacement(body_pose, body_pose_init, elbow_wrist_hand_failed, smplx_shoulder_angle_idx*3, smplx_shoulder_angle_idx*3 + 3)

    return body_pose


def correctBodyArms(mapper, poses_2d_weights, body_pose, success_hand_r, success_hand_l, body_pose_init=None, conv='ZYX'):
    """
    Wrapper function that runs the single-arm correction for both right and left arms.
    """
    assert poses_2d_weights.ndim == 2 and poses_2d_weights.shape[0] == len(body_pose) and poses_2d_weights.shape[1] == 133
    assert body_pose.ndim == 2

    is_euler = body_pose.shape[1] == 21 * 3
    if is_euler:
        body_pose = rotation_conversions.euler_angles_to_matrix(body_pose.view(-1, 21, 3), conv)
    elif body_pose.shape[1] == 21 * 6: # 6D
        body_pose = rotation_6d_to_matrix(body_pose.view(-1, 21, 6))
    else:
        raise ValueError(f"Unexpected body_pose shape {body_pose.shape}, expected (num_frames, 63) for euler angles or (num_frames, 126) for 6D representation.")

    # body_pose is now B x J x 3 x 3 rotation matrices
    assert body_pose.ndim == 4 and body_pose.shape[1:] == (21, 3, 3)

    # Initialize body_pose_init if not provided
    if body_pose_init is None:
        body_pose_init = torch.eye(3, device=body_pose.device, dtype=body_pose.dtype).view(1, 1, 3, 3).expand_as(body_pose).clone()
    else:
        if body_pose_init.shape[1] == 21*3:
            body_pose_init = rotation_conversions.euler_angles_to_matrix(body_pose_init.view(-1, 21, 3), conv)
        elif body_pose_init.shape[1] == 21*6:
            body_pose_init = rotation_6d_to_matrix(body_pose_init.view(-1, 21, 6))
        else:
            raise ValueError(f"Unexpected body_pose_init shape {body_pose_init.shape}, expected (num_frames, 63) for euler angles or (num_frames, 126) for 6D representation.")

        assert body_pose_init.shape == body_pose.shape

    # Process Right Arm
    body_pose = correctSingleArm(
        poses_2d_weights=poses_2d_weights,
        body_pose=body_pose,
        success_hand=success_hand_r,
        body_pose_init=body_pose_init,
        wrist_idx=mapper.wrist_r,
        elbow_idx=mapper.elbow_r,
        smplx_wrist_angle_idx=mapper.smplx_wrist_r_angle_idx,
        smplx_elbow_angle_idx=mapper.smplx_elbow_r_angle_idx,
        smplx_upper_arm_angle_idx=mapper.smplx_upper_arm_r_angle_idx,
        smplx_shoulder_angle_idx=mapper.smplx_shoulder_r_angle_idx,
        conv=conv, hand_side='right'
    )

    # Process Left Arm
    body_pose = correctSingleArm(
        poses_2d_weights=poses_2d_weights,
        body_pose=body_pose,
        success_hand=success_hand_l,
        body_pose_init=body_pose_init,
        wrist_idx=mapper.wrist_l,
        elbow_idx=mapper.elbow_l,
        smplx_wrist_angle_idx=mapper.smplx_wrist_l_angle_idx,
        smplx_elbow_angle_idx=mapper.smplx_elbow_l_angle_idx,
        smplx_upper_arm_angle_idx=mapper.smplx_upper_arm_l_angle_idx,
        smplx_shoulder_angle_idx=mapper.smplx_shoulder_l_angle_idx,
        conv=conv, hand_side='left'
    )

    if is_euler:
        body_pose = rotation_conversions.matrix_to_euler_angles(body_pose, conv).view(-1, 21*3)
    else:
        body_pose = matrix_to_rotation_6d(body_pose).view(-1, 21*6)

    return body_pose
