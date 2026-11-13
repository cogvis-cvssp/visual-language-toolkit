import h5py
import hdf5plugin  # This library is needed to read compressed HDF5 files
import os
import torch
import numpy as np
from . import rotation_conversions
import json

from .maths_utils import axis_to_euler_pytorch3d, axis_to_6d_pytorch3d
from dataclasses import dataclass
from typing import Dict, Any, Union
from pathlib import Path
from .utils_smplx import flipPoseRot
from .utils import interpolateTensors, PrintColors


def fillFrameIdxFromImgIdx(img_idx, num_frames):
    frame_idx = np.zeros((num_frames, 2), dtype=int)
    for detection_idx, frame_idx_val in enumerate(img_idx):
        # If the count is currently 0, this is the very first detection for this frame
        if frame_idx[frame_idx_val, 1] == 0:
            frame_idx[frame_idx_val, 0] = detection_idx # Record the start index
        # Increment the number of detections for this frame
        frame_idx[frame_idx_val, 1] += 1
    return frame_idx

def readH5FileFLAME(h5_file, median_shape=True, to_torch=True, jaw_pose='axis', conv='ZYX', max_expression_norm=-1, num_frames=None, rtm_face_bbs=None):
    """
    rtm_face_bbs: num_frames x 4, x1 y1 x2 y2
    """

    assert os.path.exists(h5_file), f"HDF5 file not found: {h5_file}"

    required_keys = ['cam', 'pose_params', 'successful_frames']
    out = {}
    with h5py.File(h5_file, 'r') as hf:
        out['meta'] = {key: hf.attrs[key] for key in hf.attrs.keys()}
        out['flame'] = {}
        is_signlantlk = 'valid' in hf.keys()

        if is_signlantlk:
            valid = hf['valid'][()].astype(bool)          # [num_frames, max_det]
            boxes = hf['boxes'][()]                        # [num_frames, max_det, 4]
            box_scores = hf['box_scores'][()]              # [num_frames, max_det]

            cam_raw = hf['params']['cam'][()]              # [num_frames, max_det, ...]
            pose_params_raw = hf['params']['pose_params'][()]

            flame_raw = {}
            for name in ['shape', 'expression', 'jaw_pose', 'eyelid_params']:
                assert name in hf['params']['flame'], f"Missing dataset in flame group: {name}"
                flame_raw[name] = hf['params']['flame'][name][()]

            num_frames_total = valid.shape[0]
            successful_frames_list, cam_list, pose_list = [], [], []
            flame_lists = {name: [] for name in flame_raw}
            boxes_list, box_scores_list = [], []

            prev_box = None
            for f in range(num_frames_total):
                det_mask = valid[f]
                if not det_mask.any():
                    continue
                valid_idxs = np.where(det_mask)[0]
                if len(valid_idxs) == 1:
                    sel = valid_idxs[0]
                elif prev_box is None:
                    if rtm_face_bbs is not None:
                        sel = valid_idxs[highestBBOXIoUOverlap(rtm_face_bbs[f], boxes[f, valid_idxs])]
                    else:
                        sel = valid_idxs[np.argmax(box_scores[f, valid_idxs])]
                else:
                    sel = valid_idxs[highestBBOXIoUOverlap(prev_box, boxes[f, valid_idxs])]

                successful_frames_list.append(f)
                cam_list.append(cam_raw[f, sel])
                pose_list.append(pose_params_raw[f, sel])
                for name in flame_lists:
                    flame_lists[name].append(flame_raw[name][f, sel])
                boxes_list.append(boxes[f, sel])
                box_scores_list.append(float(box_scores[f, sel]))
                prev_box = boxes[f, sel]

            out['successful_frames'] = np.array(successful_frames_list, dtype=np.int32)
            out['cam'] = np.array(cam_list, dtype=np.float32)
            out['pose_params'] = np.array(pose_list, dtype=np.float32)
            out['boxes'] = np.array(boxes_list, dtype=np.float32)
            out['boxes_scores'] = np.array(box_scores_list, dtype=np.float32)

            for name in flame_lists:
                arr = np.array(flame_lists[name], dtype=np.float32)
                out['flame'][name] = torch.FloatTensor(arr) if to_torch else arr
        else:
            if num_frames is None:
                import cv2
                if os.path.exists(out['meta']['input_video']):
                    video = cv2.VideoCapture(out['meta']['input_video'])
                    num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                else:
                    assert False
            num_frames_total = num_frames

            if ('cam' in hf) or (len(hf.keys()) == 1):
                if 'cam' not in hf:
                    hf = hf['0']
                for name in required_keys:
                    assert name in hf, f"Missing dataset: {name}"
                    out[name] = hf[name][()]

                if 'kpts_2d' in hf:
                    out['kpts_2d'] = hf['kpts_2d'][()]
                else:
                    out['boxes'] = hf['boxes'][()]
                    out['boxes_scores'] = hf['boxes_scores'][()]

                assert 'flame' in hf, "Missing group: flame"
                for name in ['shape', 'expression', 'jaw_pose', 'eyelid_params']:
                    assert name in hf['flame'], f"Missing dataset in flame group: {name}"
                    out['flame'][name] = hf['flame'][name][()]
                    if to_torch:
                        out['flame'][name] = torch.FloatTensor(out['flame'][name])
            else: # MULTI-PERSON BRANCH, LOOK AT 2D KEYPOINTS
                successful_frames_matrix = np.zeros((num_frames, len(hf.keys())), dtype=bool)
                bounding_boxes_tensor = -np.ones((num_frames, len(hf.keys()), 4), dtype=np.float32)
                flame_params_all = {}
                for key in ['shape', 'expression', 'jaw_pose', 'eyelid_params']:
                    flame_params_all[key] = -np.ones((num_frames, len(hf.keys()), hf['0']['flame'][key].shape[1]), dtype=np.float32)

                for person_key in hf.keys():
                    successful_frames_matrix[hf[person_key]['successful_frames'][()], int(person_key)] = True
                    bounding_boxes_tensor[hf[person_key]['successful_frames'][()], int(person_key), :] = hf[person_key]['boxes'][()]
                    for flame_key in flame_params_all.keys():
                        flame_params_all[flame_key][hf[person_key]['successful_frames'][()], int(person_key), :] = hf[person_key]['flame'][flame_key][()]

                tracked_flame_params = {}
                for key in flame_params_all:
                    tracked_flame_params[key] = []

                tracked_successful_frames = []
                prev_face_bb = None
                for f in range(num_frames):
                    num_successful_detections = successful_frames_matrix[f].sum()
                    if num_successful_detections == 0:
                        continue

                    tracked_successful_frames.append(f)
                    success_ids = np.where(successful_frames_matrix[f])[0]
                    if num_successful_detections == 1:
                        success_id = success_ids[0]
                    else:
                        if prev_face_bb is None:
                            # take the tracked face from the keypoints bounding boxes

                            assert rtm_face_bbs is not None, "rtm_face_bbs is required for multi-person tracking branch"
                            assert rtm_face_bbs.shape[0] == num_frames and rtm_face_bbs.shape[1] == 4, "rtm_face_bbs should have shape (num_frames, 4)"
                            prev_face_bb = rtm_face_bbs[f]

                        success_id = success_ids[highestBBOXIoUOverlap(prev_face_bb, bounding_boxes_tensor[f][success_ids])]

                    prev_face_bb = bounding_boxes_tensor[f, success_id, :]
                    for key in flame_params_all:
                        tracked_flame_params[key].append(flame_params_all[key][f, success_id, :])

                out['successful_frames'] = np.array(tracked_successful_frames, dtype=np.int32)
                out['flame'] = {key: np.array(tracked_flame_params[key], dtype=np.float32) for key in tracked_flame_params}
                if to_torch:
                    for key in out['flame']:
                        out['flame'][key] = torch.from_numpy(out['flame'][key])

    if to_torch and 'kpts_2d' in out:
        out['kpts_2d'] = torch.FloatTensor(out['kpts_2d']).type(torch.float32)

    if median_shape:
        if to_torch:
            out['flame']['shape'] = out['flame']['shape'].median(0).values[None]
        else:
            out['flame']['shape'] = np.median(out['flame']['shape'], axis=0)[None]

    if jaw_pose == 'axis':
        pass # already in axis-angle format
    elif jaw_pose == 'euler':
        out['flame']['jaw_pose'] = axis_to_euler_pytorch3d(out['flame']['jaw_pose'], conv).squeeze(1)
    else:
        raise NotImplementedError(f"Unsupported jaw_pose format: {jaw_pose}")
    if max_expression_norm > 0:
        if to_torch:
            norms = torch.linalg.norm(out['flame']['expression'], dim=-1)
        else:
            norms = np.linalg.norm(out['flame']['expression'], axis=-1)
        mask = norms > max_expression_norm
        if mask.any():
            out['flame']['expression'][mask] = (out['flame']['expression'][mask] / norms[mask][...,None]) * max_expression_norm

    out['flame'] = interpolate_unsuccessful_parameters(num_frames_total, out['successful_frames'], out['flame'], rot_keys=None)

    return out


def interpolate_unsuccessful_parameters(num_frames, successful_frames, params, rot_keys=None):
    valid_mask = torch.zeros(num_frames, dtype=torch.bool)
    valid_mask[successful_frames] = True
    if valid_mask.all():
        return params
    
    # Renamed 'flame' to 'param' for better readability
    prev_successful_frame_idx, prev_successful_param_idx = -1, -1
    valid_idxs_cnt = 0
    
    constant_keys = set()
    params_new = {}
    
    # Initialize params_new
    for key, value in params.items():
        if value.shape[0] == 1:
            constant_keys.add(key)
        else:
            assert len(successful_frames) == len(value)
            params_new[key] = torch.zeros((num_frames, *value.shape[1:]), dtype=value.dtype)

    for idx in range(num_frames):
        if valid_mask[idx]:
            # Iterate only over keys that actually exist in params_new

            for key in params_new.keys():
                # assign the parameter for the current valid frame
                params_new[key][idx] = params[key][valid_idxs_cnt]
                
                # Handle leading missing frames
                if prev_successful_param_idx == -1 and idx > 0:
                    params_new[key][:idx] = params[key][valid_idxs_cnt]
                
                # Handle gaps between valid frames
                elif prev_successful_param_idx != -1 and idx - prev_successful_frame_idx > 1:
                    params_new[key][prev_successful_frame_idx+1:idx] = interpolateTensors(
                        params[key][prev_successful_param_idx],
                        params[key][valid_idxs_cnt],
                        idx - prev_successful_frame_idx - 1,
                        is_rotation_mat=False if rot_keys is None else (key in rot_keys)
                    )

            # Update pointers
            prev_successful_frame_idx = idx
            prev_successful_param_idx = valid_idxs_cnt
            valid_idxs_cnt += 1

    # Handle trailing missing frames (Forward fill)
    if prev_successful_frame_idx != -1 and prev_successful_frame_idx != num_frames - 1:
        for key in params_new.keys():
            params_new[key][prev_successful_frame_idx+1:] = params[key][prev_successful_param_idx]

    # Add constant keys directly to the output
    for key in constant_keys:
        params_new[key] = params[key]

    return params_new

@dataclass
class H5Features:
    """Container for features loaded from an H5 file."""
    model_type: str
    file_path: Path
    data: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    num_frames: int
    available_keys: list

    def __repr__(self):
        return (f"H5Features(model_type={self.model_type}, file_path={self.file_path}, "
                f"num_frames={self.num_frames}, available_keys={self.available_keys})")


def _clean(data, skip_keys={'_attrs'}):
    """Recursively clean numpy arrays to consistent dtypes."""
    if isinstance(data, np.ndarray):
        if data.dtype == np.bool_:
            return data
        if np.issubdtype(data.dtype, np.floating):
            data = data.astype(np.float32)
        elif np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.int32)
        return data
    elif isinstance(data, dict):
        return {k: (data[k] if k in skip_keys else _clean(v, skip_keys))
                for k, v in data.items()}
    else:
        return data
    
def _read_h5_group(group: Union[h5py.Group, h5py.File], out_dict: Dict) -> Dict:
    if group.attrs:
        out_dict["_attrs"] = {k: v for k, v in group.attrs.items()}
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Dataset):
            out_dict[key] = item[()]
        elif isinstance(item, h5py.Group):
            out_dict[key] = _read_h5_group(item, {})
    return out_dict

def _reformat_signlantlk_nlf(data, num_frames):
    """Convert SignLanTLK NLF format (per-frame, max-detections) to flat detection format."""
    valid = data['valid']         # [num_frames, max_det]
    boxes = data['boxes']         # [num_frames, max_det, 4]

    smplx_raw = data['params']['smplx']

    frame_idx = np.zeros((num_frames, 2), dtype=np.int32)
    boxes_list, j2d_list = [], []
    smplx_lists = {k: [] for k in smplx_raw}

    det_count = 0
    for f in range(num_frames):
        det_mask = valid[f]
        n_det = int(det_mask.sum())
        frame_idx[f, 0] = det_count
        frame_idx[f, 1] = n_det
        for d in np.where(det_mask)[0]:
            boxes_list.append(boxes[f, d])
            for k in smplx_raw:
                smplx_lists[k].append(smplx_raw[k][f, d])
            j2d_list.append(data['keypoints_2d'][f, d])
        det_count += n_det

    data['frame_idx'] = frame_idx
    data['boxes'] = np.array(boxes_list, dtype=np.float32)
    data['smplx'] = {}
    for k, lst in smplx_lists.items():
        data['smplx'][k] = np.array(lst, dtype=np.float32)

    data['joints2d'] = np.array(j2d_list, dtype=np.float32) # in pixels
    return data, num_frames


def load_raw_nlf(path: str, angle_format='axis', conv='ZYX', to_torch=True) -> Dict[str, Any]:
    with h5py.File(path, "r") as hf:
        data = _read_h5_group(hf, {})
    if 'frame_idx' in data:
        data = _clean(data)
    else:
        is_signlantlk = 'schema_version' in data['_attrs']
        if is_signlantlk:
            data, _ = _reformat_signlantlk_nlf(data, data['_attrs']['num_frames'])
        else:
            assert False

    angular_keys = ["body_pose", "global_orient", "left_hand_pose", "right_hand_pose", "jaw_pose", "leye_pose", "reye_pose"]
    for angular_key in angular_keys:
        if angular_key not in data['smplx']:
            continue
        if angle_format == 'axis':
            data['smplx'][angular_key] = torch.from_numpy(data['smplx'][angular_key]).type(torch.float32).reshape(len(data['smplx'][angular_key]), -1)
        elif angle_format == '6d':
            data['smplx'][angular_key] = axis_to_6d_pytorch3d(torch.from_numpy(data['smplx'][angular_key]).float()).reshape(len(data['smplx'][angular_key]), -1)
        elif angle_format == 'euler':
            data['smplx'][angular_key] = axis_to_euler_pytorch3d(torch.from_numpy(data['smplx'][angular_key]).float(), conv).reshape(len(data['smplx'][angular_key]), -1)
        elif angle_format == 'mat':
            data['smplx'][angular_key] = rotation_conversions.axis_angle_to_matrix(torch.from_numpy(data['smplx'][angular_key]).float().reshape(len(data['smplx'][angular_key]), -1, 3))
            if angular_key in ['jaw_pose', 'leye_pose', 'reye_pose', 'global_orient']:
                data['smplx'][angular_key] = data['smplx'][angular_key].squeeze(1)
        else:
            raise NotImplementedError(f"Unsupported angle_format: {angle_format}")

    for key in data['smplx'].keys():
        if to_torch and (not torch.is_tensor(data['smplx'][key])):
            data['smplx'][key] = torch.from_numpy(data['smplx'][key]).type(torch.float32)
        elif (not to_torch) and torch.is_tensor(data['smplx'][key]):
            data['smplx'][key] = data['smplx'][key].detach().cpu().numpy()

    if 'trans' in data['smplx']:
        data['smplx']['transl'] = data['smplx'].pop('trans')
    return data, angular_keys

def h5_load_smpl(path: str, angle_format='axis', conv='ZYX', to_torch=True, rtm_kpts=None, rtm_conf=None) -> H5Features:
    """
    rtm_kpts : None or N x 133 x 2
    rtm_conf : None or N x 133
    """
    data, angular_keys = load_raw_nlf(path, angle_format=angle_format, conv=conv, to_torch=to_torch)
    data_smplx_new = {} # init new smpl-x dict with median poses
    for key in data['smplx'].keys():
        if to_torch:
            if data['smplx'][key].ndim == 2:
                data_smplx_new[key] = data['smplx'][key].median(0, keepdim=True)[0].repeat(data['_attrs']['num_frames'], 1)
            elif data['smplx'][key].ndim == 3:
                data_smplx_new[key] = data['smplx'][key].median(0, keepdim=True)[0].repeat(data['_attrs']['num_frames'], 1, 1)
            elif data['smplx'][key].ndim == 4:
                data_smplx_new[key] = data['smplx'][key].median(0, keepdim=True)[0].repeat(data['_attrs']['num_frames'], 1, 1, 1)
            else:
                assert False
        else:
            data_smplx_new[key] = np.repeat(np.median(data['smplx'][key], axis=0)[None], data['_attrs']['num_frames'], axis=0)
            
    prev_bbox, last_successful_frame = None, -1
    # assert (data['boxes'][:, 0] <= data['boxes'][:, 2]).all() and (data['boxes'][:, 1] <= data['boxes'][:, 3]).all(), "Invalid bounding boxes in data"
    prev_joints = None
    if 'frame_idx' not in data:
        data['frame_idx'] = fillFrameIdxFromImgIdx(data['img_idx'], data['_attrs']['num_frames'])

    if rtm_kpts is not None:
        assert rtm_kpts.shape[0] == data['_attrs']['num_frames'], f"RTM keypoints ({rtm_kpts.shape[0]}) should have the same number of frames as the SMPLX data ({data['_attrs']['num_frames']})"
        from .utils_smplx import SMPLX2DJointMapper
        mapper = SMPLX2DJointMapper(with_hips=False, with_legs=False, with_top_feet=False, with_mp_main_face=False, with_hand_palm=False, with_shoulders=True, detector_name='rtmp',        
        use_face_contour=False, is_full_face=False)

        smplx_rhand_idxs = np.array(mapper.smplx_rhand_idxs)[[i % 4 != 0 or i == 0 for i in range(21)]].tolist()
        smplx_lhand_idxs = np.array(mapper.smplx_lhand_idxs)[[i % 4 != 0 or i == 0 for i in range(21)]].tolist()
        rtm_rhand_idxs = np.array(mapper.rhand_idxs)[[i % 4 != 0 or i == 0 for i in range(21)]].tolist()
        rtm_lhand_idxs = np.array(mapper.lhand_idxs)[[i % 4 != 0 or i == 0 for i in range(21)]].tolist()

        smplx_idxs_sample = mapper.smplx_body_idxs + smplx_rhand_idxs + smplx_lhand_idxs
        rtm_idxs_sample = mapper.body_idxs + rtm_rhand_idxs + rtm_lhand_idxs

    for frame_idx, (start, num_detections) in enumerate(data['frame_idx']):
        if num_detections == 0:
            continue # no detections
        if num_detections == 1:
            copy_idx = start
            ### test ###
            # if prev_joints is not None:
            #     dist_to_prev = np.linalg.norm(data['joints2d'][copy_idx] - prev_joints, axis=-1).mean()
            #     print(frame_idx, 'dist to prev', dist_to_prev)
            ############
        else:
            if prev_joints is not None:
                # copy_idx = start + highestBBOXIoUOverlap(prev_bbox, data['boxes'][start:start+num_detections,:4])
                dists_to_prev = np.linalg.norm(data['joints2d'][start:start+num_detections] - prev_joints, axis=-1).mean(axis=-1)
                copy_idx = start + np.argmin(dists_to_prev)
                # print(frame_idx, 'min dist to prev', dists_to_prev.min())
            else:
                rtm_kpts_sampled = rtm_kpts[frame_idx][rtm_idxs_sample]
                smplx_kpts_sampled = data['joints2d'][start:start+num_detections][:, smplx_idxs_sample]

                dists = (np.linalg.norm(smplx_kpts_sampled - rtm_kpts_sampled[None], axis=-1) * rtm_conf[frame_idx][rtm_idxs_sample][None]).mean(-1)
                dist_argmin = np.argmin(dists)
                copy_idx = start + dist_argmin

                # from drawer import plotPoses2d, getEdgesPairs
                # # plotPoses2d(rtm_kpts_sampled[None], None, show=False)
                # # plotPoses2d(data['joints2d'][start:start+num_detections], None, show=True)
                # plotPoses2d(np.concatenate([rtm_kpts_sampled, smplx_kpts_sampled[dist_argmin]])[None], getEdgesPairs(len(rtm_kpts_sampled)), show=True)

        for key in data_smplx_new.keys():
            data_smplx_new[key][frame_idx] = data['smplx'][key][copy_idx]

        # prev_bbox = data['boxes'][copy_idx][:4]
        prev_joints = data['joints2d'][copy_idx]
        # import pdb; pdb.set_trace()
        if last_successful_frame != frame_idx - 1:
            for key in data_smplx_new.keys():
                if last_successful_frame == -1:
                    data_smplx_new[key][:frame_idx] = data_smplx_new[key][frame_idx].clone() if to_torch else data_smplx_new[key][frame_idx].copy()
                else:
                    data_smplx_new[key][last_successful_frame+1:frame_idx] = interpolateTensors(data_smplx_new[key][last_successful_frame], data_smplx_new[key][frame_idx], frame_idx - last_successful_frame - 1, is_rotation_mat=(key in angular_keys) and (angle_format == 'mat'))
        last_successful_frame = frame_idx

    if last_successful_frame != data['_attrs']['num_frames'] - 1:
        for key in data_smplx_new.keys():
            data_smplx_new[key][last_successful_frame+1:] = data_smplx_new[key][last_successful_frame].clone() if to_torch else data_smplx_new[key][last_successful_frame].copy()

    data['smplx'] = data_smplx_new
    return H5Features(
        model_type="smpl",
        file_path=str(path),
        data=data,
        meta=data.get("_attrs", {}),
        num_frames=data["frame_idx"].shape[0] if "frame_idx" in data else 0,
        available_keys=list(data.keys())
    )

def highestBBOXIoUOverlap(prev_box, boxes, return_iou=False):
    # find closest overlap with bboxes of previous detection:
    assert prev_box.shape == (4,), f"prev_box should be of shape (4,), got {prev_box.shape}"
    assert boxes[0].shape == (4,), f"Each box should be of shape (4,), got {boxes[0].shape}"
    ious = []
    for box in boxes:
        # compute iou
        x1 = max(prev_box[0], box[0])
        y1 = max(prev_box[1], box[1])
        x2 = min(prev_box[2], box[2])
        y2 = min(prev_box[3], box[3])
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        prev_box_area = (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1])
        union_area = box_area + prev_box_area - inter_area
        iou = inter_area / union_area if union_area > 0 else 0
        ious.append(float(iou))
    max_iou_index = np.argmax(ious)
    if return_iou:
        return max_iou_index, ious[max_iou_index]
    return max_iou_index


def selectHandDetection(idxs, boxes, rtm_bb, prev_bb, min_iou=0.1):
    """Index (into `idxs`) of the hand detection that belongs to the tracked person, or None.

    The RTM box comes from the tracked person, so it is the identity anchor and decides on every
    frame it is available on -- including when there is a single candidate, because a single
    candidate is just as likely to be another person's hand or a false positive as one of several.
    None is returned when no candidate overlaps the anchor: the hand detector missed this person's
    hand on this frame, and the caller must record a failure rather than accept a stray box.

    Pass rtm_bb=None on frames where RTM itself did not see the hand (getBBsFrom2DPoses'
    full-image fallback); there the previous frame's box is the only anchor left. Tracking alone
    is not enough over a whole sequence: with a second person in shot it latches onto their hand
    and never recovers, since the anchor is never consulted again.
    """
    if rtm_bb is not None:
        best, iou = highestBBOXIoUOverlap(rtm_bb, boxes, return_iou=True)
        return idxs[best] if iou >= min_iou else None
    if len(idxs) == 1:
        return idxs[0]
    assert prev_bb is not None, "Neither an RTM hand box nor a previous detection to match against"
    return idxs[highestBBOXIoUOverlap(prev_bb, boxes)]


def load_raw_mano(path: str) -> Dict[str, Any]:
    with h5py.File(path, "r") as hf:
        data = _read_h5_group(hf, {})
    if 'frame_idx' in data:
        data = _clean(data)
    num_frames = data['_attrs']['num_frames']
    if "mano" in data:
        if 'frame_idx' not in data:
            data['frame_idx'] = fillFrameIdxFromImgIdx(data['img_idx'], num_frames)
    return data, num_frames

def _reformat_signlantlk_mano(data, num_frames):
    """Convert SignLanTLK WiLoR format (per-frame, max-detections) to flat detection format."""
    valid = data['valid'].astype(bool)          # [num_frames, max_det]
    handedness = data['handedness']              # [num_frames, max_det]; 1 = right hand
    box_scores = data['box_scores']              # [num_frames, max_det]
    boxes = data['boxes']                        # [num_frames, max_det, 4]

    mano_raw = data['params']['mano']
    hand_pose = mano_raw['hand_pose']            # [num_frames, max_det, 15, 3, 3]
    global_orient_raw = mano_raw['global_orient']
    betas = mano_raw['betas']                    # [num_frames, max_det, 10]

    frame_idx = np.zeros((num_frames, 2), dtype=np.int32)
    right_list, bboxes_list, conf_list = [], [], []
    hand_pose_list, global_orient_list, betas_list = [], [], []

    det_count = 0
    for f in range(num_frames):
        det_mask = valid[f]
        n_det = int(det_mask.sum())
        frame_idx[f, 0] = det_count
        frame_idx[f, 1] = n_det
        for d in np.where(det_mask)[0]:
            right_list.append(bool(handedness[f, d] == 1))
            bboxes_list.append(boxes[f, d])
            conf_list.append(float(box_scores[f, d]))
            hand_pose_list.append(hand_pose[f, d])
            global_orient_list.append(global_orient_raw[f, d])
            betas_list.append(betas[f, d])
        det_count += n_det

    total = det_count
    assert 'frame_idx' not in data, "frame_idx should not already exist in data for SignLanTLK format"
    assert 'right' not in data, "right should not already exist in data for SignLanTLK format"
    assert 'bboxes' not in data, "bboxes should not already exist in data for SignLanTLK format"
    assert 'confidence' not in data, "confidence should not already exist in data for SignLanTLK format"

    data['frame_idx'] = frame_idx
    data['right'] = np.array(right_list, dtype=bool) if total > 0 else np.zeros((0,), dtype=bool)
    data['bboxes'] = np.array(bboxes_list, dtype=np.float32) if total > 0 else np.zeros((0, 4), dtype=np.float32)
    data['confidence'] = np.array(conf_list, dtype=np.float32) if total > 0 else np.zeros((0,), dtype=np.float32)

    go = np.array(global_orient_list, dtype=np.float32) if total > 0 else np.zeros((0, 3, 3), dtype=np.float32)
    if go.ndim == 4:  # [N, 1, 3, 3] → [N, 3, 3]
        go = go.squeeze(1)

    data['mano'] = {
        'hand_pose': np.array(hand_pose_list, dtype=np.float32) if total > 0 else np.zeros((0, 15, 3, 3), dtype=np.float32),
        'global_orient': go,
        'betas': np.array(betas_list, dtype=np.float32) if total > 0 else np.zeros((0, 10), dtype=np.float32),
    }
    return data, num_frames


def h5_load_mano(path: str, angle_format='axis', conv='ZYX', to_torch=True, rhand_rtm_bbs=None, lhand_rtm_bbs=None, rhand_rtm_valid=None, lhand_rtm_valid=None) -> H5Features:
    if isinstance(path, str):
        data, num_frames = load_raw_mano(path)
    else:
        data = path
        num_frames = data['_attrs']['num_frames']

    is_signlantlk = 'schema_version' in data.get('_attrs', {}) and 'valid' in data
    if is_signlantlk:
        data, num_frames = _reformat_signlantlk_mano(data, num_frames)

    FRAME_IDX = data['frame_idx']  # [N, 2] Gives start detection and number of frames
    data_mano = {
        "betas_r": np.zeros((num_frames, 10)),
        "betas_l": np.zeros((num_frames, 10)),
        "global_orient_r": np.eye(3)[None].repeat(num_frames, 0),
        "global_orient_l": np.eye(3)[None].repeat(num_frames, 0),
        "right_hand_pose": np.eye(3)[None,None].repeat(num_frames, 0).repeat(15, 1),
        "left_hand_pose": np.eye(3)[None,None].repeat(num_frames, 0).repeat(15, 1),
        'success_r': np.zeros((num_frames,), dtype=bool),
        'success_l': np.zeros((num_frames,), dtype=bool),
    }
    assert len(FRAME_IDX) == num_frames, "FRAME_IDX length should match num_frames"
    for bbs, name in [(rhand_rtm_bbs, 'rhand_rtm_bbs'), (lhand_rtm_bbs, 'lhand_rtm_bbs')]:
        assert bbs is None or (bbs.shape[0] == num_frames and bbs.shape[1] == 4), f"{name} should have shape (num_frames, 4)"
    # An anchor is only usable on frames where RTM actually saw the hand; elsewhere the box is
    # getBBsFrom2DPoses' full-image fallback, which must not be matched against.
    for valid, bbs, name in [(rhand_rtm_valid, rhand_rtm_bbs, 'rhand_rtm_valid'), (lhand_rtm_valid, lhand_rtm_bbs, 'lhand_rtm_valid')]:
        assert valid is None or (bbs is not None and valid.shape == (num_frames,)), f"{name} should have shape (num_frames,) and come with its boxes"
    if rhand_rtm_valid is None and rhand_rtm_bbs is not None:
        rhand_rtm_valid = np.ones((num_frames,), dtype=bool)
    if lhand_rtm_valid is None and lhand_rtm_bbs is not None:
        lhand_rtm_valid = np.ones((num_frames,), dtype=bool)
    num_rejected = {'r': 0, 'l': 0}
    prev_right_hand, prev_left_hand = None, None
    assert data['right'].shape[0] == data['frame_idx'][:,1].sum()
    assert data['bboxes'].shape[0] == data['right'].shape[0]
    if 'confidence' in data:
        assert data['confidence'].shape[0] == data['right'].shape[0]
    else:
        data['confidence'] = np.ones((data['right'].shape[0],), dtype=np.float32)
    assert (data['bboxes'][:,0] <= data['bboxes'][:,2]).all() and (data['bboxes'][:,1] <= data['bboxes'][:,3]).all(), "Invalid bounding boxes with x_min >= x_max or y_min >= y_max"
    last_successful_frame_r, last_successful_frame_l = -1, -1
    # kpts_2d_proj = (data['kpts_3d'] + data['cam'][:,None])
    # kpts_2d_proj = kpts_2d_proj[...,:2] / (kpts_2d_proj[...,[2]] + 1e-6)
    # kpts_2d_proj = kpts_2d_proj * data['_attrs']['focal_length'] + data['_attrs']['resolution'] / 2.
    # kpts_2d_px = data['kpts_2d'] * data['_attrs']['bbox_shape'] / 2 + data['_attrs']['resolution'] / 2.
    for frame_idx, (start, num_detections) in enumerate(FRAME_IDX):
        if num_detections == 0:
            continue # no detections
        right_detections = data['right'][start:start+num_detections]
        confidences = data['confidence'][start:start+num_detections]
        bboxes = data['bboxes'][start:start+num_detections]
        left_detections = ~right_detections

        if right_detections.any():
            right_idxs = start + np.where(right_detections)[0]
            right_idx = selectHandDetection(right_idxs, bboxes[right_detections],
                                            None if rhand_rtm_bbs is None or not rhand_rtm_valid[frame_idx] else rhand_rtm_bbs[frame_idx],
                                            prev_right_hand)
            if right_idx is None:
                # Every candidate was ruled out by the RTM anchor: this frame has no right hand of
                # the tracked person, so leave success_r False and let the gap be interpolated.
                num_rejected['r'] += 1
            else:
                data_mano['success_r'][frame_idx] = True
                data_mano['betas_r'][frame_idx] = data['mano']["betas"][right_idx]
                data_mano['right_hand_pose'][frame_idx] = data['mano']["hand_pose"][right_idx]
                data_mano['global_orient_r'][frame_idx] = data['mano']["global_orient"][right_idx]
                prev_right_hand = bboxes[right_idx-start]
                if last_successful_frame_r != frame_idx - 1:
                    for key in ['betas_r', 'global_orient_r', 'right_hand_pose']:
                        if last_successful_frame_r == -1:
                            data_mano[key][:frame_idx] = data_mano[key][frame_idx].copy()
                        else:
                            data_mano[key][last_successful_frame_r+1:frame_idx] = interpolateTensors(data_mano[key][last_successful_frame_r], data_mano[key][frame_idx], frame_idx - last_successful_frame_r - 1, is_rotation_mat=key in ['global_orient_r', 'right_hand_pose'])
                last_successful_frame_r = frame_idx

        if left_detections.any():
            left_idxs = start + np.where(left_detections)[0]
            left_idx = selectHandDetection(left_idxs, bboxes[left_detections],
                                           None if lhand_rtm_bbs is None or not lhand_rtm_valid[frame_idx] else lhand_rtm_bbs[frame_idx],
                                           prev_left_hand)
            if left_idx is None:
                num_rejected['l'] += 1
            else:
                data_mano['success_l'][frame_idx] = True
                data_mano['betas_l'][frame_idx] = data['mano']["betas"][left_idx]
                data_mano['global_orient_l'][frame_idx] = data['mano']["global_orient"][left_idx]
                data_mano['left_hand_pose'][frame_idx] = data['mano']["hand_pose"][left_idx]
                prev_left_hand = bboxes[left_idx-start]
                if last_successful_frame_l != frame_idx - 1:
                    for key in ['betas_l', 'global_orient_l', 'left_hand_pose']:
                        if last_successful_frame_l == -1:
                            data_mano[key][:frame_idx] = data_mano[key][frame_idx].copy()
                        else:
                            data_mano[key][last_successful_frame_l+1:frame_idx] = interpolateTensors(data_mano[key][last_successful_frame_l], data_mano[key][frame_idx], frame_idx - last_successful_frame_l - 1, is_rotation_mat=key in ['global_orient_l', 'left_hand_pose'])
                last_successful_frame_l = frame_idx

    for side, name in [('r', 'right'), ('l', 'left')]:
        num_success = int(data_mano[f'success_{side}'].sum())
        if num_rejected[side] > 0:
            print(PrintColors.WARNING + f"WiLoR {name} hand: {num_rejected[side]}/{num_frames} frames dropped (no detection overlapped the RTM box of the tracked person), {num_success}/{num_frames} kept" + PrintColors.ENDC)

    if last_successful_frame_l != -1 and last_successful_frame_l != data['_attrs']['num_frames'] - 1:
        for key in ['betas_l', 'global_orient_l', 'left_hand_pose']:
            data_mano[key][last_successful_frame_l+1:] = data_mano[key][last_successful_frame_l].copy()

    if last_successful_frame_r != -1 and last_successful_frame_r != data['_attrs']['num_frames'] - 1:
        for key in ['betas_r', 'global_orient_r', 'right_hand_pose']:
            data_mano[key][last_successful_frame_r+1:] = data_mano[key][last_successful_frame_r].copy()

    data['mano'] = data_mano
    for key in ['global_orient_l', 'left_hand_pose']:
        data['mano'][key] = flipPoseRot(torch.from_numpy(data['mano'][key]).type(torch.float32))

    assert angle_format == 'mat', "Only 'mat' angle_format is supported."
    
    for key in data['mano'].keys():
        assert data['mano'][key].shape[0] == data['_attrs']['num_frames'], f"Mismatch in number of frames and mano parameter length for key {key}"

    for key in data['mano'].keys():
        if key != 'success_r' and key != 'success_l': # these are boolean masks, keep as is
            if to_torch and (not torch.is_tensor(data['mano'][key])):
                data['mano'][key] = torch.from_numpy(data['mano'][key]).type(torch.float32)
            elif (not to_torch) and torch.is_tensor(data['mano'][key]):
                data['mano'][key] = data['mano'][key].detach().cpu().numpy()

    return H5Features(
        model_type="mano",
        file_path=str(path),
        data=data,
        meta=data.get("_attrs", {}),
        num_frames=data["frame_idx"].shape[0] if "frame_idx" in data else 0,
        available_keys=list(data.keys())
    )

def readDepthH5(filename, to_torch=True):
    with h5py.File(filename, 'r') as hf:
        output = {}
        output['attrs'] = {k: v for k, v in hf.attrs.items()}
        for person_id in hf.keys():
            output[person_id] = {}
            output[person_id]['depths'] = hf[person_id]['depths'][:]
            output[person_id]['depths_mask'] = hf[person_id]['depths_mask'][:]
            if to_torch:
                output[person_id]['depths'] = torch.from_numpy(output[person_id]['depths']).type(torch.float32)
                output[person_id]['depths_mask'] = torch.from_numpy(output[person_id]['depths_mask']).type(torch.float32)
    return output


# --- tracking of unfiltered RTM detections ------------------------------------------------
# RTM's person ids are per-frame confidence ranks, so the same human can change id whenever the
# detection order changes. The costs below are normalised: the median keypoint displacement
# expressed in units of the person's apparent size (keypoint bbox diagonal), so one set of
# thresholds holds for any resolution or subject distance. Measured on signing sequences at
# 10 fps, a genuine frame-to-frame continuation stays below ~0.2 while two different identities
# in the same frame sit around ~1.0.
RTM_TRACK_GATE_COST = 0.35       # at or above this, a detection is treated as a different identity
RTM_TRACK_NEW_COST = 0.30        # cost of claiming a still-empty track; must sit below the gate
RTM_TRACK_MAX_GAP_FACTOR = 5.0   # a track unseen for k frames gets k x the motion budget (capped)
RTM_TRACK_MIN_COMMON_KPTS = 4    # fewer confident keypoints in common than this -> not comparable
RTM_TRACK_SAME_ID_DISCOUNT = 0.9 # mild preference for keeping a track on the same source id


def _rtmKeypointScale(kpt, valid_thr):
    """Apparent size (keypoint bbox diagonal, px) of one detection, or None if too few keypoints."""
    valid = kpt[:, 2] > valid_thr
    if valid.sum() < 2:
        return None
    xy = kpt[valid, :2]
    return max(float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0))), 1.0)


def _rtmMatchCost(c_kpt, p_kpt, frame_gap, valid_thr):
    """Scale- and gap-normalised distance between a detection and a track's last observation.

    Returns None when the two are not comparable (too few confident keypoints in common), which
    the caller treats as "no evidence" rather than as "far away".
    """
    valid = (c_kpt[:, 2] > valid_thr) & (p_kpt[:, 2] > valid_thr)
    if valid.sum() < RTM_TRACK_MIN_COMMON_KPTS:
        return None
    c_scale, p_scale = _rtmKeypointScale(c_kpt, valid_thr), _rtmKeypointScale(p_kpt, valid_thr)
    if c_scale is None or p_scale is None:
        return None
    # median rather than mean: a handful of hallucinated keypoints must not decide an identity
    dist = float(np.median(np.linalg.norm(c_kpt[valid, :2] - p_kpt[valid, :2], axis=-1)))
    budget = min(max(frame_gap, 1), RTM_TRACK_MAX_GAP_FACTOR)
    return dist / (0.5 * (c_scale + p_scale) * budget)


def trackRTMPeople(people, num_frames, valid_thr=5.0, verbose=False):
    """Re-thread per-frame RTM detections into temporally consistent identity tracks.

    Every detection is kept and the number of tracks is preserved, so the total detection count
    in and out is identical. Tracks are returned sorted by coverage, then mean confidence, so
    'person_0' is the dominant identity.
    """
    from scipy.optimize import linear_sum_assignment

    num_p = len(people)
    total_detections = sum(len(p['keypoints']) for p in people.values())

    successful_frames_matrix = np.zeros((num_p, num_frames), dtype=bool)
    for pidx in range(num_p):
        successful_frames_matrix[pidx, people[f'person_{pidx}']['successful_frames']] = True

    index_increment = {pidx: 0 for pidx in range(num_p)}  # detections consumed per source person
    new_kpts = {t: [] for t in range(num_p)}
    new_succ = {t: [] for t in range(num_p)}
    last_frame = {t: -1 for t in range(num_p)}            # frame of each track's last observation
    last_source = {t: None for t in range(num_p)}         # source person id it last came from

    for fidx in range(num_frames):
        # 1. Gather all detections in the current frame
        current_kpts, current_people_idxs = [], []
        for pidx in range(num_p):
            if successful_frames_matrix[pidx, fidx]:
                current_kpts.append(people[f'person_{pidx}']['keypoints'][index_increment[pidx]])
                current_people_idxs.append(pidx)

        if not current_kpts:
            continue

        # 2. Build the cost matrix (num_detections x num_tracks). Since len(current_kpts) <= num_p,
        # every detection gets exactly one slot. Costs are clipped at the gate so that a single
        # implausible detection cannot outweigh a good match elsewhere in the frame and drag a
        # correctly tracked person off its own track (the Hungarian solver minimises the sum).
        num_det = len(current_kpts)
        cost_matrix = np.empty((num_det, num_p))
        for i, c_kpt in enumerate(current_kpts):
            for t in range(num_p):
                if not new_kpts[t]:
                    cost_matrix[i, t] = RTM_TRACK_NEW_COST  # empty track, free to claim
                    continue
                cost = _rtmMatchCost(c_kpt, new_kpts[t][-1], fidx - last_frame[t], valid_thr)
                if cost is None:
                    cost = RTM_TRACK_GATE_COST  # not comparable: no evidence either way
                elif cost < RTM_TRACK_GATE_COST and last_source[t] == current_people_idxs[i]:
                    cost *= RTM_TRACK_SAME_ID_DISCOUNT
                # clip, keeping a negligible monotone term so that if a detection is gated against
                # every track the least implausible one still wins instead of an arbitrary pick
                cost_matrix[i, t] = min(cost, RTM_TRACK_GATE_COST) + \
                    (1e-5 * min(cost / RTM_TRACK_GATE_COST, 100.0) if cost >= RTM_TRACK_GATE_COST else 0.0)

        # 3. Perform a single Hungarian matching step
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # 4. Unconditionally assign the results
        for r, t in zip(row_ind, col_ind):
            if verbose and new_kpts[t] and last_source[t] != current_people_idxs[r]:
                print(f'[trackRTMPeople] frame {fidx}: source person_{current_people_idxs[r]} -> '
                      f'track {t} (was person_{last_source[t]}), cost {cost_matrix[r, t]:.3f}')
            index_increment[current_people_idxs[r]] += 1
            new_kpts[t].append(current_kpts[r])
            new_succ[t].append(fidx)
            last_frame[t] = fidx
            last_source[t] = current_people_idxs[r]

    # 5. Rebuild the output, dropping any track that never received a detection
    tracked = []
    for pidx in range(num_p):
        if not new_kpts[pidx]:
            continue
        person = people[f'person_{pidx}']
        person['keypoints'] = np.array(new_kpts[pidx])
        person['successful_frames'] = np.array(new_succ[pidx], dtype=int)
        assert len(person['keypoints']) == len(person['successful_frames'])
        tracked.append(person)

    assert sum(len(p['keypoints']) for p in tracked) == total_detections, \
        'tracking must neither drop nor duplicate detections'

    tracked.sort(key=lambda p: (len(p['successful_frames']), np.mean(p['keypoints'][..., 2])), reverse=True)
    return {f'person_{i}': person for i, person in enumerate(tracked)}


def readRTMDetections(filename, zero_weights_out_frame=True, offset_h=0, offset_w=0, valid_thr=5.0):
    """
    sometimes RTM predicts keypoints close to the image border that are actually out of frame, to decrease the weight of them, parameters such as offset_h and offset_w can be used to indicate pixel values near the border
    """
    with h5py.File(filename, 'r') as hf:
        resolution_hw = hf.attrs['resolution']

        if hf.attrs['filter']:
            all_kp = hf['keypoints'][:]
            if all_kp.ndim == 4 and all_kp.shape[1] == 1:
                all_kp = all_kp[:, 0]
            output = {'filter': True, 'people': {'person_0': {'keypoints': all_kp, 'successful_frames': np.arange(len(all_kp))}}, 'video_path': hf.attrs['video_path'], 'fps': hf.attrs['fps'], 'resolution': resolution_hw}

        else:
            output = {'filter': False, 'video_path': hf.attrs['video_path'], 'num_frames': hf.attrs['num_frames'], 'resolution': resolution_hw, 'people': {}, 'fps': hf.attrs['fps']}
            for person_id in hf.keys():
                person_group = hf[person_id]
                person_kp = person_group['keypoints'][:]
                successful_frames = person_group['successful_frames'][:]

                output['people'][person_id] = {
                    'keypoints': person_kp, # num_successful_frames x num_kp x 3
                    'successful_frames': successful_frames # indices, of length of num_successful_frames
                }
    if zero_weights_out_frame:
        for person_id in output['people']:
            mask_out_of_frame = (output['people'][person_id]['keypoints'][...,0] < 0) | (output['people'][person_id]['keypoints'][...,0] >= resolution_hw[1]-offset_w) | (output['people'][person_id]['keypoints'][...,1] < 0) | (output['people'][person_id]['keypoints'][...,1] >= resolution_hw[0] - offset_h)
            output['people'][person_id]['keypoints'][mask_out_of_frame,2] = 0.0

    ### track unfiltered people (current ids are per-frame confidence ranks, not identities) ###
    if len(output['people']) > 1:
        output['people'] = trackRTMPeople(output['people'], int(output['num_frames']), valid_thr=valid_thr)
    ###################################################################

    return output


def save_h5(save_path, optimized_smplx, optimized_others, args, group_key='smplx'):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(save_path, 'w') as hf:
        # 1. Safely handle args using JSON fallback for unsupported HDF5 types
        for key, val in args.items():
            if isinstance(val, (int, float, str, bool, np.generic)):
                hf.attrs[key] = val
            else:
                hf.attrs[key] = json.dumps(val)

        # 2. Save SMPL-X data with compression
        smplx_group = hf.create_group(group_key)
        for key, tensor in optimized_smplx.items():
            smplx_group.create_dataset(
                key,
                data=tensor.detach().cpu().numpy().astype(np.float32),
                compression="gzip",
                compression_opts=4
            )

        # 3. Save other optimized parameters
        others_group = hf.create_group('others')
        save_dict_to_hdf5(others_group, optimized_others)

def getCamerasFromH5(others):
    """(C, 3, 3), (C, 3, 4) cameras out of the 'others' group of a read_h5 output.

    Optimiser outputs keep them in 'others/input_kwargs' (with refined extrinsics in 'others/RTs'),
    retarget_shape outputs keep them in 'others/K' and 'others/RT' with the input_kwargs copies null.
    """
    input_kwargs = others.get('input_kwargs', {})
    K = input_kwargs.get('K', None)
    if K is None:
        K = others.get('K', None)
    # 'RTs' is the optimiser's refined output, so it wins over the 'RT' it was given as input.
    # A key can be PRESENT and null, so chain on the value rather than on a .get default.
    RT = others.get('RTs', None)
    if RT is None:
        RT = input_kwargs.get('RT', None)
    if RT is None:
        RT = others.get('RT', None)
    assert K is not None and RT is not None, "No camera in the h5 (looked in others/input_kwargs, others/K and others/RT[s])"

    K, RT = torch.as_tensor(np.asarray(K)).float(), torch.as_tensor(np.asarray(RT)).float()
    if K.ndim == 2: K = K[None]
    if RT.ndim == 2: RT = RT[None]
    assert K.shape[1:] == (3, 3) and RT.shape[1:] == (3, 4) and len(K) == len(RT)
    return K, RT

def read_h5(h5_path):
    assert os.path.exists(h5_path), f"HDF5 file does not exist: {h5_path}"
    with h5py.File(h5_path, 'r') as hf:
        data = {}

        # 1. Read args, attempting to decode JSON if applicable
        for key, val in hf.attrs.items():
            if isinstance(val, str):
                try:
                    data[key] = json.loads(val)
                except json.JSONDecodeError:
                    data[key] = val  # It was just a normal string
            else:
                data[key] = val

        # 2. Read groups/datasets
        for key in hf.keys():
            data[key] = load_dict_from_hdf5(hf[key])

    return data

def save_dict_to_hdf5(h5_obj, dictionary):
    """
    Recursively saves a dictionary. Tensors/arrays go to datasets, 
    primitives go directly to attrs, and lists/None go to attrs via JSON.
    """
    for key, value in dictionary.items():
        if isinstance(value, dict):
            group = h5_obj.create_group(key)
            save_dict_to_hdf5(group, value)
        elif isinstance(value, torch.Tensor):
            h5_obj.create_dataset(key, data=value.detach().cpu().numpy())
        elif isinstance(value, np.ndarray):
            h5_obj.create_dataset(key, data=value)
        elif isinstance(value, (int, float, str, bool, np.generic)):
            # Natively handles Python primitives and NumPy scalars (like np.bool_)
            h5_obj.attrs[key] = value
        else:
            # Fallback for None and lists
            h5_obj.attrs[key] = json.dumps(value)

def load_dict_from_hdf5(h5_obj):
    """
    Recursively loads an HDF5 group. Parses JSON attributes and reads dataset arrays,
    with backwards compatibility for legacy files where strings/None were datasets.
    """
    result = {}

    # 1. Load all metadata/primitives (Handles New Format + Old List Attrs)
    for key, val in h5_obj.attrs.items():
        try:
            # New format saves most things as JSON; old format saved lists as JSON
            result[key] = json.loads(val)
        except (json.JSONDecodeError, TypeError):
            # Fallback if it's just a raw primitive saved directly
            result[key] = val

    # 2. Load nested groups and array datasets
    for key, item in h5_obj.items():
        if isinstance(item, h5py.Group):
            result[key] = load_dict_from_hdf5(item)
        elif isinstance(item, h5py.Dataset):
            val = item[()]

            # --- BACKWARDS COMPATIBILITY LAYER ---
            # Old files saved strings and "None" as datasets, which read back as bytes.
            if isinstance(val, bytes):
                val = val.decode('utf-8')
                if val == "None":
                    val = None
            # -------------------------------------
            result[key] = val

    return result


def getBBsFrom2DPoses(points_2d, width, height, valid_mask=None, pad_left=0.1, pad_top=0.1, pad_right=0.1, pad_bottom=0.0, fix_bottom_to_height=False, return_valid=False):
    """
    Extracts 2D bounding boxes from keypoints, clamped to image boundaries.
    Falls back to the full image dimensions if no valid keypoints are found.
    Return:
        bb: Tensor of shape (..., 4) representing bounding boxes in the format [x_min, y_min, x_max, y_max].
        valid (only with return_valid): Tensor of shape (...,) that is False exactly where the
            full-image fallback was used, so callers can tell a real box from "nothing was detected".
    """
    is_numpy = isinstance(points_2d, np.ndarray)
    assert points_2d.shape[-1] == 2, "points_2d should have shape (..., 2)"

    if is_numpy:
        points_t = torch.from_numpy(points_2d)
        mask_t = torch.from_numpy(valid_mask) if valid_mask is not None else None
    else:
        points_t = points_2d
        mask_t = valid_mask

    if mask_t is not None:
        assert mask_t.shape == points_t.shape[:-1], "valid_mask must have the same shape as points_2d without the last dimension"
        assert mask_t.dtype == torch.bool, "valid_mask must be of type torch.bool"
        expanded_mask = mask_t.unsqueeze(-1).expand_as(points_t)
        inf_tensor_min = torch.tensor(float('inf'), dtype=points_t.dtype, device=points_t.device)
        inf_tensor_max = torch.tensor(float('-inf'), dtype=points_t.dtype, device=points_t.device)
        pts_for_min = torch.where(expanded_mask, points_t, inf_tensor_min)
        pts_for_max = torch.where(expanded_mask, points_t, inf_tensor_max)
    else:
        pts_for_min = points_t
        pts_for_max = points_t

    pts_min = pts_for_min.min(dim=-2).values
    pts_max = pts_for_max.max(dim=-2).values

    # Calculate non-negative width and height of tight box
    w = torch.clamp(pts_max[..., 0] - pts_min[..., 0], min=0)
    h = torch.clamp(pts_max[..., 1] - pts_min[..., 1], min=0)

    # Apply relative padding
    x_min = pts_min[..., 0] - (w * pad_left)
    y_min = pts_min[..., 1] - (h * pad_top)
    x_max = pts_max[..., 0] + (w * pad_right)
    y_max = pts_max[..., 1] + (h * pad_bottom)

    bb = torch.stack((x_min, y_min, x_max, y_max), dim=-1)

    # === INF SAFEGUARD (Full Image Fallback) ===
    has_valid_pts = torch.ones(bb.shape[:-1], dtype=torch.bool, device=bb.device)
    if mask_t is not None:
        has_valid_pts = mask_t.any(dim=-1)
        if not has_valid_pts.all():
            # Create a fallback bounding box [0, 0, width, height]
            fallback_tensor = torch.tensor([0.0, 0.0, float(width), float(height)], dtype=bb.dtype, device=bb.device)
            
            # Broadcast/expand it to match the batched dimensions of bb
            fallback_bb = fallback_tensor.expand_as(bb)
            
            # Replace completely invalid bounding boxes with the full image
            bb = torch.where(has_valid_pts.unsqueeze(-1), bb, fallback_bb)

    # === IMAGE BOUNDARY CLAMPING ===
    bb[..., 0::2] = torch.clamp(bb[..., 0::2], min=0.0, max=float(width))
    bb[..., 1::2] = torch.clamp(bb[..., 1::2], min=0.0, max=float(height))

    if fix_bottom_to_height:
        bb[..., 3] = float(height)
    if is_numpy:
        bb, has_valid_pts = bb.cpu().numpy(), has_valid_pts.cpu().numpy()

    return (bb, has_valid_pts) if return_valid else bb