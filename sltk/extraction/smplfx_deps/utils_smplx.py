import torch
import numpy as np
from . import rotation_conversions
from .rotation_conversions import euler_angles_to_matrix, matrix_to_euler_angles
import os

from tqdm import tqdm
from scipy.signal import savgol_filter

from .smpl_fx.body_models import SMPLFX


def get_edges_from_faces(faces):
	"""
	Extract unique edges from faces.
	"""
	edges = torch.cat([
		faces[:, [0, 1]],
		faces[:, [1, 2]],
		faces[:, [2, 0]]
	], dim=0)
	edges = torch.sort(edges, dim=1).values  # Sort to ensure uniqueness
	edges = torch.unique(edges, dim=0)
	return edges

def runBatchedSMPLX(params, smplx_model, BS=500, with_vertices=False, device='cuda', to_cpu=True):
	params = {k: v.to(device) for k, v in params.items()}
	out = {'joints': []}
	if with_vertices:
		out['vertices'] = []
	num_data = 1
	for key in params.keys():
		num_data = max(num_data, params[key].shape[0])
	if BS > num_data:
		out_ = smplx_model(**params)
		out['joints'] = out_.joints.detach().cpu() if to_cpu else out_.joints.detach()
		if with_vertices:
			out['vertices'] = out_.vertices.detach().cpu() if to_cpu else out_.vertices.detach()
	else:
		for i in tqdm(range(0, num_data, BS)):
			batch_params = {k: v if v.shape[0] == 1 else v[i:i+BS] for k, v in params.items()}
			if 'J_regressor' in params:
				batch_params['J_regressor'] = params['J_regressor']
			if 'lbs_weights' in params:
				batch_params['lbs_weights'] = params['lbs_weights']
			out_ = smplx_model(**batch_params)
			if with_vertices:
				out['vertices'] += [out_['vertices'].detach().cpu() if to_cpu else out_['vertices'].detach()]
			out['joints'] += [out_['joints'].detach().cpu() if to_cpu else out_['joints'].detach()]

		for key in out.keys():
			out[key] = torch.cat(out[key], 0)
	return out

def getModelOut(model, params, BS=512, with_vertices=True, device='cuda', to_cpu=True):
	with torch.no_grad():
		out = runBatchedSMPLX(params, model, BS=BS, with_vertices=with_vertices, device=device, to_cpu=to_cpu)
	return out

def getSMPLXOut(smplx_kwargs, device, params, BS=512, run_with_verts=True, to_cpu=True):
	model = SMPLFX(**smplx_kwargs).to(device)
	out = runBatchedSMPLX(params, model, BS=BS, with_vertices=run_with_verts, device=device, to_cpu=to_cpu)
	return out, model

def compute_normals_diff(vertices, faces, eps=1e-6):
	"""
	Differentiable computation of vertex and face normals.
	Args:
		vertices: (V, 3)
		faces: (F, 3) long
	Returns:
		vertex_normals: (V, 3)
		face_normals: (F, 3)
	"""
	v0 = vertices[faces[:, 0]]  # (F, 3)
	v1 = vertices[faces[:, 1]]
	v2 = vertices[faces[:, 2]]

	face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)  # (F, 3)
	face_normals = face_normals / (face_normals.norm(dim=1, keepdim=True) + eps)

	# Prepare indices to scatter into vertex normals
	F = faces.shape[0]
	V = vertices.shape[0]

	idx = faces.reshape(-1)		  # (3*F,)
	face_normals_repeat = face_normals.repeat_interleave(3, dim=0)  # (3*F, 3)

	vertex_normals = torch.zeros_like(vertices)
	vertex_normals = vertex_normals.scatter_add(0, idx[:, None].expand(-1, 3), face_normals_repeat)
	vertex_normals = vertex_normals / (vertex_normals.norm(dim=1, keepdim=True) + eps)

	return vertex_normals, face_normals

def convertSMPLX2SMPLFXKwargs(kwargs, num_betas_flame=100, v_mask_path_flame=None, corr_fname=None, flame_version='2020'):
	kwargs['gender'] = 'neutral'
	kwargs['ext'] = 'pkl'
	# FLAME mask and SMPL-X<->FLAME correspondence paths. When the caller resolves
	# them explicitly (e.g. from the SLTK weights registry, where they live under
	# body_models/flame/ and body_models/shared/ respectively) use those; only
	# fall back to the flat model_path-adjacent layout for backward compatibility.
	kwargs['v_mask_path_flame'] = v_mask_path_flame or os.path.join(kwargs['model_path'], 'FLAME_masks.pkl')
	kwargs['corr_fname'] = corr_fname or os.path.join(kwargs['model_path'], 'SMPL-X__FLAME_vertex_ids.npy')
	kwargs['use_eyelids'] = True
	kwargs['add_teeth'] = True
	kwargs['num_betas_flame'] = num_betas_flame
	kwargs['with_mouth_interior'] = True
	kwargs['mount_interior_resolution_u'] = 10
	kwargs['mount_interior_resolution_v'] = 20
	if flame_version != '2020':  # 2020 outputs keep the kwargs older readers know
		kwargs['flame_version'] = flame_version
	return kwargs


def flipPoseRot(poses):
	# poses ... x 3 x 3
	assert poses.shape[-1] == 3 and poses.shape[-2] == 3
	flip_mask = torch.tensor([
		[ 1, -1, -1],
		[-1,  1,  1],
		[-1,  1,  1]
	], device=poses.device, dtype=poses.dtype)
	while flip_mask.ndim < poses.ndim:
		flip_mask = flip_mask[None]
	flipped_poses = poses * flip_mask
	return flipped_poses

def preserveAnatomicalWrist(body_wrist, conv):
	is_body_wrist_rot_mat = body_wrist.shape[-2:] == (3, 3)
	if is_body_wrist_rot_mat:
		assert body_wrist.ndim == 3
		body_wrist_euler = rotation_conversions.matrix_to_euler_angles(body_wrist, conv)
	else:
		assert body_wrist.ndim == 2
		body_wrist_euler = body_wrist

	around_axis = 'x'
	if conv[0].lower() == around_axis:
		around_idx = 0
	elif conv[1].lower() == around_axis:
		around_idx = 1
	else:
		around_idx = 2

	# clamp anatomically realistic wrist orientation:
	body_wrist_euler[..., around_idx] = torch.clamp(body_wrist_euler[..., around_idx], -np.pi/2, np.pi/2)

	if is_body_wrist_rot_mat:
		body_wrist = rotation_conversions.euler_angles_to_matrix(body_wrist_euler, conv)
	else:
		body_wrist = body_wrist_euler

	return body_wrist

def _keepInitOnEdgeFailures(body_wrist, init_wrist, success):
	"""`body_wrist` with the leading/trailing runs of failed frames taken from `init_wrist` instead.

	A failure run at the very start or end of the sequence has a successful neighbour on one side
	only, so h5_load_mano has nothing to interpolate and back-fills by copying the nearest good
	frame. That freezes the wrist for the whole run: the forearm and shoulder then have to swing
	around a nailed-down hand, and the pose snaps the moment the run ends. The body init's own
	per-frame wrist (from NLF) is a real estimate over those frames, so use it, rigidly rotated to
	meet the hand-derived wrist at the boundary frame so the join stays continuous.

	Interior gaps are deliberately left alone: those are interpolated between two good hand
	detections and are already smooth.
	"""
	if success is None:
		return body_wrist
	success = torch.as_tensor(np.asarray(success)).bool()
	assert success.ndim == 1 and len(success) == len(body_wrist), f"expected {len(body_wrist)} success flags, got {tuple(success.shape)}"
	idxs = torch.nonzero(success).flatten()
	if len(idxs) == 0 or len(idxs) == len(success):
		return body_wrist  # nothing to anchor to, or nothing to replace

	first, last = int(idxs[0]), int(idxs[-1])
	out = body_wrist.clone()
	if first > 0:
		offset = body_wrist[first] @ init_wrist[first].transpose(-1, -2)
		out[:first] = offset[None] @ init_wrist[:first]
	if last < len(success) - 1:
		offset = body_wrist[last] @ init_wrist[last].transpose(-1, -2)
		out[last+1:] = offset[None] @ init_wrist[last+1:]
	return out


def remapIndependentHandToBody(right_hand_orient, left_hand_orient, body_pose, global_orient, hands_format, body_format, conv='ZYX', filter_wrist=False, fps=30, success_r=None, success_l=None):
	"""
	Given hand poses extracted separately (e.g., HaMeR/WiLor) this code remaps their more accurate hand orientation to the body pose of NLF.
	Args:
		right_hand_orient/left_hand_orient of WiLor/HaMeR
		body_pose of NLF
		global_orient of NLF
		success_r/success_l: per-frame masks saying whether the hand model actually detected that
			hand. Where it did not, the hand orientation is filled in rather than measured, and on a
			run of failures at the start or end of the sequence that fill is a frozen copy -- so the
			body's own wrist is kept there instead. Pass None to remap every frame regardless.
	"""
	assert hands_format in ['rot', 'euler']
	assert body_format in ['rot', 'euler', 'axis']
	assert len(right_hand_orient) == len(left_hand_orient) == len(body_pose) == len(global_orient)

	if body_format == 'euler':
		assert body_pose.ndim == 2
		assert global_orient.ndim == 2
		body_pose_mat = rotation_conversions.euler_angles_to_matrix(body_pose.reshape(-1, 21, 3), conv)
		global_orient_mat = rotation_conversions.euler_angles_to_matrix(global_orient, conv)
	elif body_format == 'axis':
		assert body_pose.ndim == 2
		assert global_orient.ndim == 2
		body_pose_mat = rotation_conversions.axis_angle_to_matrix(body_pose.reshape(-1, 21, 3))
		global_orient_mat = rotation_conversions.axis_angle_to_matrix(global_orient)
	elif body_format == 'rot':
		assert body_pose.ndim == 4 # B x 21 x 3 x 3
		assert global_orient.ndim == 3 # B x 3 x 3
		body_pose_mat = body_pose
		global_orient_mat = global_orient
	else:
		raise NotImplementedError
	
	# kinematic chain from global to wrist: global -> root -> whole body (2) -> upper spine (5) -> upper upper spine (8) -> right/left shoulder (12/13) -> right/left upper arm (15/16) -> right/left elbow (17/18)
	R_global_elbow_l = global_orient_mat @ body_pose_mat[:,2] @ body_pose_mat[:,5] @ body_pose_mat[:,8] @ body_pose_mat[:,12] @ body_pose_mat[:,15] @ body_pose_mat[:,17]
	R_global_elbow_r = global_orient_mat @ body_pose_mat[:,2] @ body_pose_mat[:,5] @ body_pose_mat[:,8] @ body_pose_mat[:,13] @ body_pose_mat[:,16] @ body_pose_mat[:,18]

	if hands_format == 'euler':
		assert right_hand_orient.ndim == 2
		assert left_hand_orient.ndim == 2
		right_hand_orient_mat = rotation_conversions.euler_angles_to_matrix(right_hand_orient, conv)
		left_hand_orient_mat = rotation_conversions.euler_angles_to_matrix(left_hand_orient, conv)
	elif hands_format == 'rot':
		assert right_hand_orient.ndim == 3
		assert left_hand_orient.ndim == 3
		right_hand_orient_mat = right_hand_orient
		left_hand_orient_mat = left_hand_orient
	else:
		raise NotImplementedError

	# formula:
	# R_child = R_parent @ R_relative
	# R_relative = R_parent^T @ R_child

	# R_wrist_relative = R_elbow^T @ R_wrist
	body_wrist_r = R_global_elbow_r.transpose(-1,-2) @ right_hand_orient_mat
	body_wrist_l = R_global_elbow_l.transpose(-1,-2) @ left_hand_orient_mat
	# Before filtering, so the savgol pass smooths the join at the boundary frame.
	body_wrist_r = _keepInitOnEdgeFailures(body_wrist_r, body_pose_mat[:, 20], success_r)
	body_wrist_l = _keepInitOnEdgeFailures(body_wrist_l, body_pose_mat[:, 19], success_l)
	if filter_wrist:
		body_wrist_r = preserveAnatomicalWrist(filterWrist(body_wrist_r, fps=fps), conv)
		body_wrist_l = preserveAnatomicalWrist(filterWrist(body_wrist_l, fps=fps), conv)

	body_pose = body_pose.clone()
	if body_format == 'euler':
		body_pose[...,19*3:19*3+3] = rotation_conversions.matrix_to_euler_angles(body_wrist_l, conv) # left hand
		body_pose[...,20*3:20*3+3] = rotation_conversions.matrix_to_euler_angles(body_wrist_r, conv) # right hand
	elif body_format == 'rot':
		body_pose[...,19,:,:] = body_wrist_l
		body_pose[...,20,:,:] = body_wrist_r
	elif body_format == 'axis':
		body_pose[...,19] = rotation_conversions.matrix_to_axis_angle(body_wrist_l)
		body_pose[...,20] = rotation_conversions.matrix_to_axis_angle(body_wrist_r)
	else:
		raise NotImplementedError

	return body_pose


def cross_product_indices(idxs1, idxs2):
	all_indices = []
	for i in range(len(idxs1)):
		for j in range(len(idxs2)):
			all_indices.append([idxs1[i], idxs2[j]])
	return np.array(all_indices)

class Contacts():
	"""Joint pairs whose relative offset should be preserved when the body shape changes.

	`is_1to1_connections=True` pairs the two hands index-by-index -- thumb-tip to thumb-tip,
	index to index -- which preserves mirrored two-handed configurations but misses cross-finger
	contacts (a right index resting on a left palm). `False` takes the full 21x21 cross product,
	covering those at the cost of 441 pairs instead of 21. Pairs are only ever *weighted* when
	they are close in the SOURCE, so the extra pairs cost compute, not accuracy.

	`with_body_joints=True` additionally pairs both hands with the near-surface upper-body joints
	(neck, collars, shoulders, elbows), covering hand-to-shoulder and hand-to-forearm contacts.
	The CHEST is deliberately absent: torso joints (spine1/2/3) sit deep inside the body, so a
	hand pressed flat on the chest is still ~10-15 cm from the nearest joint and would never clear
	a contact threshold that is meaningful for the hands. Covering chest contacts properly needs
	surface VERTICES (the segmentation in smplx_vert_segmentation.json), not joints, which is a
	larger change than this class supports.
	"""
	# Upper-body joints close enough to the surface for a joint-distance threshold to mean
	# something: neck, left/right collar, left/right shoulder, left/right elbow.
	BODY_CONTACT_JOINTS = np.array([12, 13, 14, 16, 17, 18, 19])

	def __init__(self, on_joints=True, is_1to1_connections=True, with_body_joints=False):
		self.on_joints = on_joints
		self.is_1to1_connections = is_1to1_connections
		self.with_body_joints = with_body_joints
		self.right_hand_joints = np.array([21, 52, 53, 54, 71, 40, 41, 42, 72, 43, 44, 45, 73, 49, 50, 51, 74, 46, 47, 48, 75])
		self.left_hand_joints = np.array([20, 37, 38, 39, 66, 25, 26, 27, 67, 28, 29, 30, 68, 34, 35, 36, 69, 31, 32, 33, 70])
		self.face_indices = np.array(np.arange(95, 107, 1).tolist() + np.arange(107, 119, 1).tolist())
		if on_joints:
			if is_1to1_connections:
				hand_hand = np.concatenate((self.right_hand_joints[:,None], self.left_hand_joints[:,None]), axis=-1)
			else:
				hand_hand = cross_product_indices(self.right_hand_joints, self.left_hand_joints)

			hand_face = np.concatenate((cross_product_indices(self.right_hand_joints, self.face_indices),
			                            cross_product_indices(self.left_hand_joints, self.face_indices)), axis=0)
			blocks = [('hand-hand', hand_hand), ('hand-face', hand_face)]
			if with_body_joints:
				# A hand paired with its OWN shoulder/elbow is nearly rigid, but harmless: such a
				# pair barely moves under a shape change, so it contributes almost no gradient.
				blocks.append(('hand-body', np.concatenate((
					cross_product_indices(self.right_hand_joints, self.BODY_CONTACT_JOINTS),
					cross_product_indices(self.left_hand_joints, self.BODY_CONTACT_JOINTS)), axis=0)))

			self.contact_connections = np.concatenate([b for _, b in blocks], axis=0)
			# Group label per pair. The contact loss is sum(w*err)/sum(w) over ONE pooled set, so
			# without grouping the number of pairs in a group silently sets that group's share of
			# the gradient: switching hand-hand from 21 to 441 pairs pushes the hand-face share
			# from 40.8% to 3.6% of the total weight, and hand-face accuracy degrades accordingly
			# even though nothing about the geometry got harder. Normalising per group makes each
			# group's contribution independent of how many pairs it happens to contain.
			self.contact_group_names = [name for name, _ in blocks]
			self.contact_groups = np.concatenate(
				[np.full(len(b), i, dtype=np.int64) for i, (_, b) in enumerate(blocks)])
		else:
			raise NotImplementedError()

	def get_relative_contacts_joints(self, joints):
		return joints[:, self.contact_connections[:,1]] - joints[:, self.contact_connections[:,0]]

	def get_relative_contacts(self, output):
		if self.on_joints:
			return self.get_relative_contacts_joints(output.joints)
		else:
			raise NotImplementedError()

	

def getContactWeights(relative_contacts, max_dist_contact, decay='binary'):
	"""Per-pair weight from the pair's distance in the SOURCE pose.

	'binary' (default, original behaviour): 1 inside max_dist_contact, 0 outside. A pair at
	5.9 cm then counts exactly as much as one that is touching, which spends the optimiser's
	effort on near-misses as readily as on real contacts.
	'linear'  : ramps 1 -> 0 over [0, max_dist_contact], so true contacts dominate.
	'gaussian': exp(-(d/sigma)^2) with sigma = max_dist_contact/2, a softer version of the same
	            preference that still reaches ~0.02 at the threshold.

	Both decays keep the same support as 'binary' (zero beyond the threshold), so the
	active-frame set and everything derived from it are unchanged.
	"""
	contact_distances = torch.linalg.norm(relative_contacts, dim=-1, keepdim=True)
	inside = (contact_distances < max_dist_contact).float()
	if decay == 'binary':
		return inside
	if decay == 'linear':
		return inside * (1.0 - contact_distances / max_dist_contact).clamp(min=0.0)
	if decay == 'gaussian':
		sigma = max_dist_contact / 2.0
		return inside * torch.exp(-(contact_distances / sigma) ** 2)
	raise ValueError(f"unknown contact weight decay '{decay}' (expected binary / linear / gaussian)")



class SMPLX2DJointMapper():
	def __init__(self, with_hips=False, with_legs=True, with_top_feet=True, with_mp_main_face=False, with_hand_palm=False, with_shoulders=True, detector_name='rtmp', use_face_contour=False, is_full_face=False, use_full_mouth=False):
		if use_face_contour:
			assert is_full_face, "use_face_contour can be True only if is_full_face is also True"
		self.use_face_contour = use_face_contour
		if with_shoulders:
			smplx_body_idxs = [17, 19, 21, 16, 18, 20]
			self.edges = [[0,1], [1,2], [3,4], [4,5], [0,3]]

			if detector_name == 'rtmp':
				body_idxs = [6, 8, 10, 5, 7, 9]
				self.wrist_r, self.elbow_r, self.wrist_l, self.elbow_l = 10, 8, 9, 7
			elif detector_name == 'openpose-25':
				body_idxs = [2, 3, 4, 5, 6, 7]
			else: raise ValueError('Unknown detector name: ' + detector_name)
		else:
			smplx_body_idxs = [19, 21, 18, 20]
			self.edges = [[0,1], [2,3]]

			if detector_name == 'rtmp':
				body_idxs = [8, 10, 7, 9]
			elif detector_name == 'openpose-25':
				body_idxs = [3, 4, 6, 7]
			else: raise ValueError('Unknown detector name: ' + detector_name)

		if with_hips:
			smplx_body_idxs += [2, 1]	# right hip, left hip
			self.edges += [[len(smplx_body_idxs)-2, len(smplx_body_idxs)-1]]

			if detector_name == 'rtmp':
				body_idxs += [12, 11] # right hip, left hip
			elif detector_name == 'openpose-25':
				body_idxs += [9, 12]
			else: raise ValueError('Unknown detector name: ' + detector_name)

		if with_legs:
			smplx_body_idxs += [5, 8, 4, 7]
			self.edges += [[len(smplx_body_idxs)-4, len(smplx_body_idxs)-3], [len(smplx_body_idxs)-2, len(smplx_body_idxs)-1]]
			if detector_name == 'rtmp':
				body_idxs += [14, 16, 13, 15]
			elif detector_name == 'openpose-25':
				assert False
			else: raise ValueError('Unknown detector name: ' + detector_name)

			if with_top_feet:
				smplx_body_idxs += [63, 60]

				if detector_name == 'rtmp':
					body_idxs += [20, 17]
				elif detector_name == 'openpose-25':
					assert False
				else: raise ValueError('Unknown detector name: ' + detector_name)

		if with_mp_main_face:
			smplx_body_idxs += [95, 104] + [107, 113]

			if detector_name == 'rtmp':
				body_idxs += [59, 68] + [71, 77]
			elif detector_name == 'openpose-25':
				assert False
			else: raise ValueError('Unknown detector name: ' + detector_name)

		if with_hand_palm:
			npts = len(smplx_body_idxs)
			smplx_body_idxs += [40, 46] + [25, 31]
			self.edges += [[2, npts  ], [2, npts+1], [npts  , npts+1]]
			self.edges += [[5, npts+2], [5, npts+3], [npts+2, npts+3]]

			if detector_name == 'rtmp':
				body_idxs += [117, 129] + [96, 108]
			elif detector_name == 'openpose-25':
				assert False
			else: raise ValueError('Unknown detector name: ' + detector_name)

		self.smplx_rhand_idxs = [21, 52, 53, 54, 71, 40, 41, 42, 72, 43, 44, 45, 73, 49, 50, 51, 74, 46, 47, 48, 75]
		self.smplx_lhand_idxs = [20, 37, 38, 39, 66, 25, 26, 27, 67, 28, 29, 30, 68, 34, 35, 36, 69, 31, 32, 33, 70]

		# smplx_face_idxs_no_contour = [76,77,78,79,80] + [81,82,83,84,85] + [86,87,88,89] + [90,91,92,93,94] + [95,96,97,98,99,100] + [104,103,102,101,106,105] + [107,108,109,110,111,112,113,114,115,116,117,118] + [119,120,121,122,123,124,125,126] + [24, 23]

		smplx_face_idxs_no_contour = np.arange(76, 127).tolist() + [24, 23]

		npts = len(body_idxs) + len(self.smplx_rhand_idxs) + len(self.smplx_lhand_idxs)
		self.face_edges = []
		if detector_name == 'rtmp':
			self.rhand_idxs = np.arange(133-21, 133).tolist()
			self.lhand_idxs = np.arange(133-42, 133-21).tolist()
			if is_full_face:
				if use_face_contour:
					self.face_idxs = np.arange(23, 23+68).tolist() + [2, 1]
					self.smplx_face_idxs = np.arange(127, 127+17).tolist() + smplx_face_idxs_no_contour
					self.mouth_face_subidxs = None
				else:
					self.face_idxs = np.arange(40, 23+68).tolist() + [2, 1]
					self.smplx_face_idxs = smplx_face_idxs_no_contour
					self.mouth_face_subidxs = None
			else:
				if use_full_mouth:
					self.face_idxs = (np.arange(59, 71).tolist() + np.arange(71, 91, 1).tolist())
					self.smplx_face_idxs = np.arange(95, 107, 1).tolist() + np.arange(107, 127, 1).tolist()
					self.face_edges += getLoopedEdgesPairs(6) + getLoopedEdgesPairs(6,6) + getLoopedEdgesPairs(12,12) + getLoopedEdgesPairs(8,24)
					self.mouth_face_subidxs = np.arange(len(self.face_idxs)-20, len(self.face_idxs), 1)
				else:
					self.face_idxs = (np.arange(59, 71).tolist() + np.arange(71, 91, 1).tolist())[:24]
					self.smplx_face_idxs = np.arange(95, 107, 1).tolist() + np.arange(107, 119, 1).tolist()
					self.mouth_face_subidxs = np.arange(len(self.face_idxs)-12, len(self.face_idxs), 1)
	
		elif detector_name == 'openpose-25':
			self.rhand_idxs = np.arange(25, 25+21).tolist()
			self.lhand_idxs = np.arange(25+21, 25+42).tolist()
			if is_full_face:
				# right eyebrow, left eyebrow, nose bridge, nose bottom, right eye, left eye, outer lips, inner lips, pupils
				if use_face_contour:
					self.face_idxs = np.arange(25+42, 25+42+70).tolist()
					self.smplx_face_idxs = np.arange(127, 127+17).tolist() + smplx_face_idxs_no_contour
					# openpose scheme: https://www.researchgate.net/figure/Openpose-detected-body-hand-and-face-keypoints_fig2_353668783
					self.mouth_face_subidxs = None
				else:
					self.face_idxs = np.arange(25+42+17, 25+42+70).tolist()
					self.smplx_face_idxs = smplx_face_idxs_no_contour
					self.mouth_face_subidxs = None
			else:
				if use_full_mouth:
					self.face_idxs = (np.arange(25+42, 25+42+12).tolist() + np.arange(25+42+12, 25+42+32, 1).tolist())
					self.smplx_face_idxs = np.arange(95, 107, 1).tolist() + np.arange(107, 127, 1).tolist()
					self.mouth_face_subidxs = np.arange(len(self.face_idxs)-20, len(self.face_idxs), 1)
				else:
					self.face_idxs = (np.arange(25+42, 25+42+12).tolist() + np.arange(25+42+12, 25+42+12+12, 1).tolist())
					self.smplx_face_idxs = np.arange(95, 107, 1).tolist() + np.arange(107, 119, 1).tolist()
					self.mouth_face_subidxs = np.arange(len(self.face_idxs)-12, len(self.face_idxs), 1)
		else:
			raise ValueError('Unknown detector name: ' + detector_name)

		if len(self.face_edges) > 0:
			self.edges = self.edges + (npts + np.array(self.face_edges)).tolist()

		self.smplx_hand_idxs = self.smplx_rhand_idxs + self.smplx_lhand_idxs
		self.hand_idxs = self.rhand_idxs + self.lhand_idxs

		edges_one_hand = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [17, 0]]
		self.edges += (len(smplx_body_idxs) + np.array(edges_one_hand)).tolist() + (len(smplx_body_idxs) + len(self.smplx_rhand_idxs) + np.array(edges_one_hand)).tolist()
		self.smplx_idxs = smplx_body_idxs + self.smplx_rhand_idxs + self.smplx_lhand_idxs + self.smplx_face_idxs

		self.body_idxs = body_idxs
		self.smplx_body_idxs = smplx_body_idxs

		self.idxs = body_idxs + self.rhand_idxs + self.lhand_idxs + self.face_idxs
		self.face_subidxs = np.arange(len(self.idxs)-len(self.face_idxs), len(self.idxs), 1) # same for 2D detections and SMPLX
		self.body_subidxs = np.arange(0, len(self.body_idxs), 1)
		self.hand_subidxs = np.arange(len(self.body_idxs), len(self.body_idxs)+len(self.hand_idxs), 1)

		self.smplx_idxs_no_face = self.smplx_idxs[:-len(self.smplx_face_idxs)]
		self.idxs_no_face = self.idxs[:-len(self.face_idxs)]

		self.smplx_body_mask_no_face = torch.zeros(len(self.smplx_idxs) - len(self.smplx_face_idxs), dtype=torch.bool)
		self.smplx_body_mask_no_face[:len(self.smplx_body_idxs)] = True
		self.smplx_hand_mask_no_face = torch.zeros(len(self.smplx_idxs) - len(self.smplx_face_idxs), dtype=torch.bool)
		self.smplx_hand_mask_no_face[len(self.smplx_body_idxs):] = True

		assert len(self.idxs) == len(self.smplx_idxs)
		assert np.array(self.edges).max() < len(self.idxs)
			
		self.smplx_wrist_r_angle_idx = 20
		self.smplx_wrist_l_angle_idx = 19

		self.smplx_elbow_r_angle_idx = 18
		self.smplx_elbow_l_angle_idx = 17

		self.smplx_upper_arm_r_angle_idx = 16
		self.smplx_upper_arm_l_angle_idx = 15

		self.smplx_shoulder_r_angle_idx = 13
		self.smplx_shoulder_l_angle_idx = 12

class SMPLXMapper():
	def __init__(self, num_smplx_joints):
		self.smplx_rhand_idxs = [21, 52, 53, 54, 71, 40, 41, 42, 72, 43, 44, 45, 73, 49, 50, 51, 74, 46, 47, 48, 75]
		self.smplx_lhand_idxs = [20, 37, 38, 39, 66, 25, 26, 27, 67, 28, 29, 30, 68, 34, 35, 36, 69, 31, 32, 33, 70]
		self.smplx_face_idxs = np.arange(95, 107, 1).tolist() + np.arange(107, 119, 1).tolist()

		mask_hand = np.zeros(num_smplx_joints, dtype=bool)
		mask_hand[self.smplx_rhand_idxs] = True
		mask_hand[self.smplx_lhand_idxs] = True
		mask_face = np.zeros(num_smplx_joints, dtype=bool)
		mask_face[self.smplx_face_idxs] = True
		mask_body = ~(mask_hand | mask_face)
		self.smplx_idxs = np.arange(num_smplx_joints)
		self.hand_subidxs = np.where(mask_hand)[0]
		self.face_subidxs = np.where(mask_face)[0]
		self.body_subidxs = np.where(mask_body)[0]


def align_smpl_translation(transl, K_old, K_new):
    """
    Analytically computes the new SMPL translation vector so the mesh 
    visually aligns with the new intrinsic matrix perfectly.
    
    Args:
        transl: (N, 3) torch of original translations
        K_old: (3, 3) original intrinsic matrix
        K_new: (3, 3) new intrinsic matrix
        
    Returns:
        new_transl: (3,) or (N, 3) updated translation vector
    """
    assert transl.ndim == 2 and transl.shape[1] == 3, "transl should be of shape (N, 3)"
    assert K_old.shape == (3, 3), "K_old should be of shape (3, 3)"
    assert K_new.shape == (3, 3), "K_new should be of shape (3, 3)"

    # Extract intrinsics
    fx1, fy1 = K_old[0, 0], K_old[1, 1]
    cx1, cy1 = K_old[0, 2], K_old[1, 2]
    
    fx2, fy2 = K_new[0, 0], K_new[1, 1]
    cx2, cy2 = K_new[0, 2], K_new[1, 2]
    
    # Handle both single vector and batched translations
    t1x, t1y, t1z = transl[:, 0], transl[:, 1], transl[:, 2]
    
    # 1. Update Z (Depth)
    # Note: Assumes uniform scaling (fx2/fx1 approx equals fy2/fy1)
    t2z = t1z * (fx2 / fx1)
    
    # 2. Update X and Y (Shift)
    t2x = t1x + (t1z / fx1) * (cx1 - cx2)
    t2y = t1y + (t1z / fy1) * (cy1 - cy2)
    
    new_transl = torch.stack((t2x, t2y, t2z), dim=1)
    
    # Return 1D if input was 1D
    return new_transl

def filterWrist(wrist_angles, fps, base_winsize_at_30fps=7, polyorder=2):
    """
    Filters wrist angles adaptively based on video FPS while strictly 
    respecting rotation geometry (6D continuous space).
    
    Args:
        wrist_angles: (B, 3, 3) tensor. Assumed to be Axis-Angle (standard for SMPL/MANO).
        fps: Frames per second of the video.
        base_winsize_at_30fps: The window size if the video was 30 FPS.
        polyorder: Polynomial order for the Savitzky-Golay filter (2 is best for motion).
    """
    assert wrist_angles.ndim == 3 and wrist_angles.shape[1] == 3 and wrist_angles.shape[2] == 3
    B = wrist_angles.shape[0]
    
    # Scale the window relative to a 30 FPS baseline.
    adaptive_winsize = int(base_winsize_at_30fps * (fps / 30.0))
    
    # Savgol requires the window size to be an odd number
    if adaptive_winsize % 2 == 0:
        adaptive_winsize += 1
        
    adaptive_winsize = max(polyorder + 2, adaptive_winsize)
    if adaptive_winsize % 2 == 0: adaptive_winsize += 1 # keep it odd
    
    if B <= adaptive_winsize:
        print(f"Sequence too short ({B} frames) for wrist filtering. Skipping.")
        return wrist_angles

    rot_6d = rotation_conversions.matrix_to_rotation_6d(wrist_angles).cpu().numpy()
    
    smoothed_6d = np.zeros_like(rot_6d)
    
    # Filter each of the 6 dimensions independently over time
    for i in range(6):
        smoothed_6d[:, i] = savgol_filter(
            rot_6d[:, i], 
            window_length=adaptive_winsize, 
            polyorder=polyorder
        )
        
    smoothed_6d_tensor = torch.from_numpy(smoothed_6d).to(wrist_angles.device)
    
    # --- Restore Orthogonality (Gram-Schmidt) ---
    a1, a2 = smoothed_6d_tensor[..., :3], smoothed_6d_tensor[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    smoothed_mats = torch.stack((b1, b2, b3), dim=-2) # (B, 3, 3)
    assert smoothed_mats.shape == wrist_angles.shape, "Output shape mismatch after smoothing and re-orthogonalization"
    return smoothed_mats

def getSMPLXhandsConstraints(is_conservative_pinky=False, roll_eps=0.0, flat_hand_mean=False, device='cpu', relaxed=False):
	"""
	SMPLX:
	right/left hands:
	- 0...8 (in total 9) -- index finger
	-- from 3 axes, 0 index is to up/down, 1 index is left/right, 2 index is roll
	-- first 3 are for the part of joint attached to the wrist, second 3 are for the first separation, and the last 3 are for the second separation
	- 9...17 -- middle finger
	- 18...26 -- pinky finger
	- 27...35 -- ring finger
	- 36...44 -- thumb

	- for right hand, 0 index, the positive angle is going down, for left hand is going up
	- for right hand, 1 index, the positive angle is going left, for left hand is also going left
	- for right hand, 2 index, the positive angle is going right, for left hand is going left
	"""
	max_ = 180
	if flat_hand_mean:
		constraints_right_hand = torch.FloatTensor([
			[-20, 100], # index finger, root, up/down
			[-45, 45] if relaxed else [-30, 30], # index finger, root, right/left
			[-50, 15] if relaxed else [-50,  0], # index finger, root, rolling left/right
			# [-180, 180],
			# [-180, 180],
			# [-180, 180],

			[-15, 90], # index finger, middle, up/down
			[-5, 5] if relaxed else [-0, 0], # index finger, middle, right/left
			[-5, 5] if relaxed else [-0, 0], # index finger, middle, rolling left/right

			[-20, 90], # index finger, top, up/down
			[-5, 5] if relaxed else [-0, 0], # index finger, top, right/left
			[-5, 5] if relaxed else [-0, 0], # index finger, top, rolling left/right
			# ------------------------------------------------

			[-20, 100], # middle finger, root, up/down
			[-45, 45] if relaxed else [-30, 30], # middle finger, root, right/left
			[-50, 15] if relaxed else [-45,  0], # middle finger, root, rolling left/right
			# [-180, 180],
			# [-180, 180],
			# [-180, 180],

			[-15, 90], # middle finger, middle, up/down
			[-5, 5] if relaxed else [-0, 0], # middle finger, middle, right/left
			[-5, 5] if relaxed else [-0, 0], # middle finger, middle, rolling left/right

			[-15, 90], # middle finger, top, up/down
			[-5, 5] if relaxed else [-0, 0], # middle finger, top, right/left
			[-5, 5] if relaxed else [-0, 0], # middle finger, top, rolling left/right
			# ------------------------------------------------

			[-15, 100], # pinky  finger, root, up/down, pinky goes too down!!! with together with other pinky angles create awful deformations
			[-45, 45] if relaxed else [-35, 35], # pinky  finger, root, right/left
			[-55, 15] if relaxed else [-55,  0], # pinky  finger, root, rolling left/right, we may need to extend to 45
			# [-180, 180],
			# [-180, 180],
			# [-180, 180],

			[-10, 90], # pinky  finger, middle, up/down
			[-5, 5] if relaxed else [-0, 0], # pinky  finger, middle, right/left
			[-5, 5] if relaxed else [-0, 0], # pinky  finger, middle, rolling left/right

			[-10, 90], # pinky  finger, top, up/down
			[-5, 5] if relaxed else [-0, 0], # pinky  finger, top, right/left
			[-5, 5] if relaxed else [-0, 0], # pinky  finger, top, rolling left/right
			# ------------------------------------------------

			[-10, 100], # ring   finger, root, up/down
			[-45, 45] if relaxed else [-30, 30], # ring   finger, root, right/left
			[-50, 15] if relaxed else [-40,  0], # ring   finger, root, rolling left/right
			# [-180, 180],
			# [-180, 180],
			# [-180, 180],

			[-10, 90], # ring   finger, middle, up/down
			[-5, 5] if relaxed else [-0, 0], # ring   finger, middle, right/left
			[-5, 5] if relaxed else [-0, 0], # ring   finger, middle, rolling left/right

			[-10, 90], # ring   finger, top, up/down
			[-5, 5] if relaxed else [-0, 0], # ring   finger, top, right/left
			[-5, 5] if relaxed else [-0, 0], # ring   finger, top, rolling left/right
			# ------------------------------------------------

			[-55, 100] if relaxed else[-45, 100], # thumb  finger, root, up/down
			[-55, 55] if relaxed else [-45,  45], # thumb  finger, root, right/left (with respect to right hand)
			[-20, 110] if relaxed else [-0, 110], # thumb  finger, root, rolling left/right
			# [-180, 180],
			# [-180, 180],
			# [-180, 180],

			[-20, 90], # thumb  finger, middle, up/down
			[-5, 5] if relaxed else [-0, 0], # thumb  finger, middle, right/left
			[-5, 5] if relaxed else [-0, 0], # thumb  finger, middle, rolling left/right

			[-10, 90], # thumb  finger, top, up/down
			[-5, 5] if relaxed else [-0, 0], # thumb  finger, top, right/left
			[-5, 5] if relaxed else [-0, 0], # thumb  finger, top, rolling left/right
		]).to(device) * np.pi / 180
	else:
		constraints_right_hand = torch.FloatTensor([
			[-70, 70], # index finger, root, up/down
			[-30, 30], # index finger, root, right/left
			[-20,  0], # index finger, root, rolling left/right

			[-60, 60], # index finger, middle, up/down
			[-0,   0], # index finger, middle, right/left
			[-roll_eps,roll_eps], # index finger, middle, rolling left/right

			[-30, 60], # index finger, top, up/down
			[-0,   0], # index finger, top, right/left
			[-roll_eps,roll_eps], # index finger, top, rolling left/right

			[-70, 70], # middle finger, root, up/down
			[-30, 30], # middle finger, root, right/left
			[-20,  0], # middle finger, root, rolling left/right

			[-60, 60], # middle finger, middle, up/down
			[-0,0], # middle finger, middle, right/left
			[-roll_eps,roll_eps], # middle finger, middle, rolling left/right

			[-30, 60], # middle finger, top, up/down
			[-0,0], # middle finger, top, right/left
			[-roll_eps,roll_eps], # middle finger, top, rolling left/right

			# [-75, 75], # pinky  finger, root, up/down, the problem might be here
			# [-30, 30], # pinky  finger, root, right/left

			###### works somehow, but rotates finger around
			# [-max_, max_],  # pinky  finger, root, up/down
			# [-60, 60], # pinky  finger, root, right/left
			# [-80, 80], # pinky  finger, root, rolling left/right, we may need to extend to 45
			##############

			# [-max_, max_],  # pinky  finger, root, up/down
			[-60, 30] if is_conservative_pinky else [-60, 60], # pinky  finger, root, up/down, pinky goes too down!!! with together with other pinky angles create awful deformations
			# [-70, 70], # pinky  finger, root, up/down
			# [-80, 80], # pinky  finger, root, up/down
			# [-40, 40], # pinky  finger, root, right/left
			# [-35, 50], # pinky  finger, root, rolling left/right, we may need to extend to 45
			[-50, -15] if is_conservative_pinky else [-30, 30], # pinky  finger, root, right/left
			# [-60, 60], # pinky  finger, root, rolling left/right, we may need to extend to 45
			[-30, -10] if is_conservative_pinky else [-30, 20], # pinky  finger, root, rolling left/right, we may need to extend to 45
			# [-max_, max_],  # pinky  finger, root, up/down
			# [-max_, max_],  # pinky  finger, root, right/left
			# [-max_, max_],  # pinky  finger, root, rolling left/right, we may need to extend to 45

			# [-60, 60] if is_conservative_pinky else [-70, 80], # pinky  finger, middle, up/down
			[-20, 20] if is_conservative_pinky else [-70, 80], # pinky  finger, middle, up/down
			# [-80, 90], # pinky  finger, middle, up/down
			[-0,0], # pinky  finger, middle, right/left
			[-roll_eps,roll_eps], # pinky  finger, middle, rolling left/right
			# [-66, 66], # pinky  finger, middle, rolling left/right
			# [-66, 66], # pinky  finger, middle, rolling left/right

			[-20, 80] if is_conservative_pinky else [-20, 85], # pinky  finger, top, up/down
			# [-20, 90], # pinky  finger, top, up/down
			[-0,0], # pinky  finger, top, right/left
			[-roll_eps,roll_eps], # pinky  finger, top, rolling left/right


			# [-max_, max_], # pinky  finger, root, up/down
			# [-max_, max_], # pinky  finger, root, right/left
			# [-max_, max_], # pinky  finger, root, rolling left/right, we may need to extend to 45
			# [-max_, max_], # pinky  finger, middle, up/down
			# [-max_, max_], # pinky  finger, middle, right/left
			# [-max_, max_], # pinky  finger, middle, rolling left/right
			# [-max_, max_], # pinky  finger, top, up/down
			# [-max_, max_], # pinky  finger, top, right/left
			# [-max_, max_], # pinky  finger, top, rolling left/right

			[-70, 70], # ring   finger, root, up/down
			[-30, 30], # ring   finger, root, right/left
			[-25,  0], # ring   finger, root, rolling left/right

			[-60, 60], # ring   finger, middle, up/down
			[-0,0],    # ring   finger, middle, right/left
			[-roll_eps,roll_eps], # ring   finger, middle, rolling left/right

			[-30, 60], # ring   finger, top, up/down
			[-0,0],    # ring   finger, top, right/left
			[-roll_eps,roll_eps], # ring   finger, top, rolling left/right

			# [-70, 70], # thumb  finger, root, up/down
			# [-60, 60], # thumb  finger, root, right/left
			# [-60, 60], # thumb  finger, root, rolling left/right

			[-90, 90],  # thumb  finger, root, up/down
			[-90, 90],  # thumb  finger, root, right/left
			[-90, 90],  # thumb  finger, root, rolling left/right

			[-60, 60], # thumb  finger, middle, up/down
			[-60, 60], # thumb  finger, middle, right/left
			[-60, 60], # thumb  finger, middle, rolling left/right

			[-30, 60], # thumb  finger, top, up/down
			[  0,  0], # thumb  finger, top, right/left
			[  0,  0], # thumb  finger, top, rolling left/right
		]).to(device) * np.pi / 180
	constraints_left_hand = constraints_right_hand.clone()
	flip_indices = []
	flip_indices+= np.arange(0, constraints_left_hand.shape[0], 3).tolist()
	# flip_indices+= np.arange(2, constraints_left_hand.shape[0], 3).tolist() # no need to flip roll, since left for right hand is different from left for left hand
	constraints_left_hand[flip_indices] = -constraints_left_hand[flip_indices][:,[1,0]]
	assert (constraints_right_hand[:,0] <= constraints_right_hand[:,1]).all()
	assert (constraints_left_hand[:,0] <= constraints_left_hand[:,1]).all()
	return constraints_right_hand, constraints_left_hand
