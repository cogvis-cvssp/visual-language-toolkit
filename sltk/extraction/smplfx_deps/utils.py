import torch
import numpy as np
import matplotlib.pyplot as plt
import pdb
import torch.nn.functional as F

from pykeops.torch import LazyTensor

from .maths_utils import avgL2distance
from .vision3d import projectBatchP
from .utils_smplx import getSMPLXOut, getModelOut


class PrintColors:
	# https://stackoverflow.com/questions/287871/how-do-i-print-colored-text-to-the-terminal
	HEADER = '\033[95m'
	OKBLUE = '\033[94m'
	OKCYAN = '\033[96m'
	OKGREEN = '\033[92m'
	WARNING = '\033[93m'
	FAIL = '\033[91m'
	ENDC = '\033[0m'
	BOLD = '\033[1m'
	UNDERLINE = '\033[4m'

def getTemporalIndicesBasedKeys(sorted_keys, diff=2):
    """
    for diff = 2:
        sorted_keys_: N, sorted, e.g., 0, 2, 3, 10, 12, 13, 14, 20, 21, 22, 23, 24, 30, 33, 34
        output: sorted temporal indices K x 2, [[1, 2], [4, 5], [5, 6], [7, 8], [8, 9], [9, 10], [10, 11], [13, 14]]
    """
    assert sorted_keys.ndim == 1
    assert isinstance(sorted_keys, np.ndarray)
    
    # Array is smaller than the required difference
    if len(sorted_keys) < diff:
        print(PrintColors.WARNING + 'Array is smaller than the required difference' + PrintColors.ENDC)
        return np.empty((0, diff), dtype=int)

    j = 0
    temp_matrix = []
    diff_m1 = diff - 1
    
    while j < len(sorted_keys) - diff_m1:
        # Simplified condition: +1 and == diff is the same as == diff_m1
        if (sorted_keys[j+diff_m1] - sorted_keys[j]) == diff_m1:
            temp_matrix.append(np.arange(j, j+diff_m1+1))
        j += 1
        
    # No valid sequences were found
    if len(temp_matrix) == 0:
        print(PrintColors.WARNING + 'No valid sequences were found' + PrintColors.ENDC)
        return np.empty((0, diff), dtype=int)
         
    temp_matrix = np.stack(temp_matrix)
    
    assert temp_matrix.min() >= 0 and temp_matrix.max() <= len(sorted_keys)-1
    assert ((sorted_keys[temp_matrix][:,-1] - sorted_keys[temp_matrix][:,0]) == diff_m1).all()
    for kk in range(diff_m1): 
        assert ((sorted_keys[temp_matrix][:,kk+1] - sorted_keys[temp_matrix][:,kk]) == 1).all()
        
    return temp_matrix

def createBatchTemporalIndices(sorted_keys, NUM_ELEMENTS, batch_size, diff=2):
	batched_temp_indices = []
	for bs in range(0, NUM_ELEMENTS, batch_size):
		if sorted_keys is None:
			print(PrintColors.WARNING + 'keys are not provided! Assuming the difference between keys is 1' + PrintColors.ENDC)
			max_ = min(batch_size, NUM_ELEMENTS-bs)
			pdb.set_trace()
			if diff == 2:
				batched_temp_indices.append(np.stack([np.arange(0, max_-1), np.arange(1, max_)]))
			else:
				assert False
		else:
			batched_temp_indices.append(getTemporalIndicesBasedKeys(sorted_keys[bs:bs+batch_size], diff))
	return batched_temp_indices

def createChunkedTemporalIndices(sorted_keys, NUM_ELEMENTS, num_chunks, diff=2):
	"""
	Splits the data into 'num_chunks' segments (similar to torch.chunk) 
	and computes temporal indices for each chunk.
	"""
	batched_temp_indices = []

	assert num_chunks > 0
	chunk_size = (NUM_ELEMENTS + num_chunks - 1) // num_chunks

	# Iterate through the number of chunks
	for i in range(num_chunks):
		# Calculate start and end indices for the current chunk
		start_idx = i * chunk_size
		end_idx = min(start_idx + chunk_size, NUM_ELEMENTS)
		
		# Stop if we have run out of elements (e.g., requested more chunks than elements)
		if start_idx >= NUM_ELEMENTS:
			break

		current_chunk_len = end_idx - start_idx

		if sorted_keys is None:
			# Replicated logic from original: assume diff between keys is 1 if keys are missing
			print(PrintColors.WARNING + 'keys are not provided! Assuming the difference between keys is 1' + PrintColors.ENDC)
			pdb.set_trace() # Optional: keep if you need debugging
			
			if diff == 2:
				# Create indices relative to this chunk
				# [0, 1], [1, 2], ... up to current_chunk_len
				batched_temp_indices.append(
					np.stack([np.arange(0, current_chunk_len - 1), 
								np.arange(1, current_chunk_len)])
				)
			else:
				assert False, "Logic for diff != 2 with None keys is not implemented."
		else:
			batched_temp_indices.append(getTemporalIndicesBasedKeys(sorted_keys[start_idx:end_idx], diff))
			
	return batched_temp_indices

def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
	# https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/transforms/rotation_conversions.html#euler_angles_to_matrix
	"""
	Return the rotation matrices for one of the rotations about an axis
	of which Euler angles describe, for each value of the angle given.

	Args:
		axis: Axis label "X" or "Y or "Z".
		angle: any shape tensor of Euler angles in radians

	Returns:
		Rotation matrices as tensor of shape (..., 3, 3).
	"""
	cos = torch.cos(angle)
	sin = torch.sin(angle)
	one = torch.ones_like(angle)
	zero = torch.zeros_like(angle)

	if   axis == "X": R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
	elif axis == "Y": R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
	elif axis == "Z": R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
	else: raise ValueError("letter must be either X, Y or Z.")
	return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))

def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
	# assert len(convention) == euler_angles.numel()
	# euler_angles must be tensor of size: [..., NUM_ANGLES] or scalar
	if euler_angles.numel() == 1 or (len(euler_angles.shape) == 1 and len(euler_angles) > 3):
		NUM_ANGLES = 1
	else: NUM_ANGLES = euler_angles.shape[-1]
	assert NUM_ANGLES >= 1 and NUM_ANGLES <= 3 and len(convention) == NUM_ANGLES
	if NUM_ANGLES == 1: 
		if euler_angles.ndim > 1: euler_angles = euler_angles[...,0] # flatten last dimension
		return _axis_angle_rotation(convention[0], euler_angles)
	matrices = [
		_axis_angle_rotation(c, e)
		for c, e in zip(convention, torch.unbind(euler_angles, -1))
	]
	if len(matrices) == 2: return torch.matmul(matrices[0], matrices[1])
	else: return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])


def _angle_from_tan(axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool) -> torch.Tensor:
	"""
	Extract the first or third Euler angle from the two members of
	the matrix which are positive constant times its sine and cosine.

	Args:
		axis: Axis label "X" or "Y or "Z" for the angle we are finding.
		other_axis: Axis label "X" or "Y or "Z" for the middle axis in the
			convention.
		data: Rotation matrices as tensor of shape (..., 3, 3).
		horizontal: Whether we are looking for the angle for the third axis,
			which means the relevant entries are in the same row of the
			rotation matrix. If not, they are in the same column.
		tait_bryan: Whether the first and third axes in the convention differ.

	Returns:
		Euler Angles in radians for each matrix in data as a tensor
		of shape (...).
	"""

	i1, i2 = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
	if horizontal: i2, i1 = i1, i2
	even = (axis + other_axis) in ["XY", "YZ", "ZX"]
	if horizontal == even: return torch.atan2(data[..., i1], data[..., i2])
	if tait_bryan: return torch.atan2(-data[..., i2], data[..., i1])
	return torch.atan2(data[..., i2], -data[..., i1])

def _index_from_letter(letter: str) -> int:
	if letter == "X": return 0
	if letter == "Y": return 1
	if letter == "Z": return 2
	raise ValueError("letter must be either X, Y or Z.")

def matrix_to_euler_angles(matrix: torch.Tensor, convention: str) -> torch.Tensor:

	"""
	Convert rotations given as rotation matrices to Euler angles in radians.

	Args:
		matrix: Rotation matrices as tensor of shape (..., 3, 3).
		convention: Convention string of three uppercase letters.

	Returns:
		Euler angles in radians as tensor of shape (..., 3).
	"""
	if len(convention) != 3:
		raise ValueError("Convention must have 3 letters.")
	if convention[1] in (convention[0], convention[2]):
		# raise ValueError(f"Invalid convention {convention}.")
		raise ValueError("Invalid convention "+convention)
	for letter in convention:
		if letter not in ("X", "Y", "Z"):
			raise ValueError("Invalid letter "+letter+" in convention string.")
	if matrix.size(-1) != 3 or matrix.size(-2) != 3:
		raise ValueError("Invalid rotation matrix shape "+str(matrix.shape))
	i0 = _index_from_letter(convention[0])
	i2 = _index_from_letter(convention[2])
	tait_bryan = i0 != i2
	if tait_bryan:
		# central_angle = torch.asin(matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0))
		central_angle = torch.asin((matrix[..., i0, i2] * (-1.0 if i0 - i2 in [-1, 2] else 1.0)).clamp(-1.0, 1.0))
	else:
		# central_angle = torch.acos(matrix[..., i0, i0])
		central_angle = torch.acos(matrix[..., i0, i0].clamp(-1.0, 1.0))
	o = (
		_angle_from_tan(convention[0], convention[1], matrix[..., i2], False, tait_bryan),
		central_angle,
		_angle_from_tan(convention[2], convention[1], matrix[..., i0, :], True, tait_bryan),
	)
	return torch.stack(o, -1)


def convertMMPoseScores2WeightsOpenPose133(weights, face_idxs, hand_idxs, body_idxs, low_q_face=0.05, high_q_face=0.95, low_q_body=0.05, high_q_body=0.95, low_q_hand=0.05, high_q_hand=0.95, verbose=False, normalize_min_body=None, normalize_min_hand=None):
	assert weights.ndim == 3 or weights.ndim == 4, 'weights should have shape (B, T, 133) or (B, T, 133, 1)'
	weights[:,:,face_idxs] = convertMMPoseScores2Weights(weights[:,:,face_idxs], low_q=low_q_face, high_q=high_q_face, verbose=verbose)
	weights[:,:,hand_idxs] = convertMMPoseScores2Weights(weights[:,:,hand_idxs], low_q=low_q_hand, high_q=high_q_hand, verbose=verbose, normalize_min=normalize_min_hand)
	weights[:,:,body_idxs] = convertMMPoseScores2Weights(weights[:,:,body_idxs], low_q=low_q_body, high_q=high_q_body, verbose=verbose, normalize_min=normalize_min_body)
	return weights

def convertMMPoseScores2Weights(weights, normalize_min=None, normalize_max=None, low_q=0.05, high_q=0.95, gamma=1.0, verbose=False):
	original_min = weights.min().item()
	original_max = weights.max().item()
	show_plot = False
	# show_plot = True
	if show_plot:
		_, axs = plt.subplots(1, 2, figsize=(12,5))
		axs[0].set_title('before convertMMPoseScores2Weights')
		histogram = np.histogram(weights.cpu().numpy().flatten(), bins=100)
		axs[0].bar(histogram[1][:-1], histogram[0], width=histogram[1][1]-histogram[1][0])

	num_weights = weights.numel()
	if normalize_min is None:
		normalize_min = torch.sort(weights.flatten()).values[int(num_weights * low_q)].item()
	if normalize_max is None:
		normalize_max = torch.sort(weights.flatten()).values[int(num_weights * high_q)].item()
	assert normalize_max > normalize_min, 'normalize_max must be greater than normalize_min'
	weights = (weights - normalize_min) / (normalize_max - normalize_min)
	weights = weights.clamp(0, 1)
	weights = weights.pow(gamma)
	num_weights_0 = (weights < 1e-6).sum().item()
	num_weights_1 = (weights > 0.9999).sum().item()
	median_weight = weights.median().item()
	if show_plot:
		histogram = np.histogram(weights.cpu().numpy().flatten(), bins=100)
		axs[1].bar(histogram[1][:-1], histogram[0], width=histogram[1][1]-histogram[1][0])
		axs[1].set_title('after convertMMPoseScores2Weights')
		plt.show()

	if verbose:
		print('orig min %.4f' % original_min, 'orig max %.4f' % original_max,  'median_weight %.4f' % median_weight, 'ratio_0 %.4f' % (num_weights_0/weights.numel()), 'ratio_1 %.4f' % (num_weights_1/weights.numel()), 'used min %.4f' % normalize_min, 'used max %.4f' % normalize_max)

	# weights_zero = (weights < 1e-7).sum(-2)
	# for i in range(weights.shape[1]):
	# 	if weights_zero[i].sum().item() == weights.shape[-1]:
	# 		weights[i] = 1.0 # if all weights are zero, set them to 1
	return weights


def calculateInitialLogits(x, constraints, eps=1e-7):
	"""
	x : B x D
	constraints: D x 2
	x = sigmoid(y) * (constraints[:,1] - constraints[:,0]) + constraints[:,0]
	given x and constraints, calculate y
	"""
	assert x.ndim == 2 and constraints.ndim == 2
	assert constraints.shape[0] == x.shape[1] and constraints.shape[1] == 2

	min_v = constraints[:, 0].view(1, -1)
	diff_v = (constraints[:, 1] - constraints[:, 0]).view(1, -1)

	# Normalize x to [0, 1] based on constraints
	x_normalized = (x - min_v) / (diff_v + eps)
	x_normalized = torch.clamp(x_normalized, eps, 1.0 - eps)

	# Calculate initial logits using inverse sigmoid
	initial_logits = torch.log(x_normalized / (1.0 - x_normalized))

	### test ###
	# y = torch.sigmoid(initial_logits) * diff_v + min_v
	# assert torch.allclose(y, x, atol=1e-5), f"calculated initial logits are incorrect"
	# print('test is ok!!!')
	############

	return initial_logits

def fastKNN_batched(x, y, k, exclude_self=False):
    """
    x: B x N x D
    y: B x M x D
    output: B x N x k (indices), B x N x k (distances)
    """
    B, N, D = x.shape
    _, M, _ = y.shape

    # Create LazyTensors: shape (B, N, 1, D) and (B, 1, M, D)
    x_i = LazyTensor(x[:, :, None, :])  # (B, N, 1, D)
    y_j = LazyTensor(y[:, None, :, :])  # (B, 1, M, D)

    # Squared Euclidean distance: (B, N, M)
    dist_ij = ((x_i - y_j) ** 2).sum(-1)

    # Find k nearest neighbors
    dists_all, knn = dist_ij.Kmin_argKmin(k, dim=2)  # shape: (B, N, k)

    if exclude_self:
        dists_all = dists_all[:, :, 1:]
        knn = knn[:, :, 1:]

    dists_all = dists_all.sqrt()  # convert from squared distance

    return knn, dists_all

def interpolateTensors(tensor1, tensor2, target_length, is_rotation_mat):
    is_torch = torch.is_tensor(tensor1)
    if is_torch:
        linspace = torch.linspace(0, 1, target_length + 2).to(tensor1.device).to(tensor1.dtype)
    else:
        linspace = np.linspace(0, 1, target_length + 2)
    if tensor1.ndim == 1:
        linspace = linspace[:, None]
    elif tensor1.ndim == 2:
        linspace = linspace[:, None, None]
    elif tensor1.ndim == 3:
        linspace = linspace[:, None, None, None]
    else:
        assert False, f"Unsupported tensor shape for interpolation: {tensor1.shape}"

    if is_rotation_mat:
        assert tensor1.shape[-2:] == (3, 3), f"Expected last two dimensions to be (3, 3) for rotation matrices, got {tensor1.shape[-2:]}"
        assert tensor2.shape[-2:] == (3, 3), f"Expected last two dimensions to be (3, 3) for rotation matrices, got {tensor2.shape[-2:]}"

        # matrix_to_6d: Flatten the first two rows
        if is_torch:
            tensor1 = tensor1[..., :2, :].clone().reshape(*tensor1.shape[:-2], 6)
            tensor2 = tensor2[..., :2, :].clone().reshape(*tensor2.shape[:-2], 6)
        else:
            tensor1 = tensor1[..., :2, :].copy().reshape(*tensor1.shape[:-2], 6)
            tensor2 = tensor2[..., :2, :].copy().reshape(*tensor2.shape[:-2], 6)

        linspace = linspace.squeeze(-1) # flatten 2 dim to 1

    tensor = (1 - linspace) * tensor1[None] + linspace * tensor2[None]
    tensor = tensor[1:-1] # not include the endpoints

    if is_rotation_mat:
        if not is_torch:
            tensor = torch.from_numpy(tensor).type(torch.float32)

        d6 = tensor.view(*tensor.shape[:-1], 2, 3)
        a1, a2 = d6[..., 0, :], d6[..., 1, :]
        
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        
        # Stack as rows
        tensor = torch.stack((b1, b2, b3), dim=-2)

        if not is_torch:
            tensor = tensor.numpy().astype(tensor1.dtype)
    return tensor

def getError(smplx_params, poses_2d, poses_2d_weights, mapper, smplx_kwargs, K, RT, str_name='', device='cuda'):
    assert K.shape == (3, 3) and RT.shape == (3, 4)
    assert poses_2d.ndim == 3
    assert poses_2d_weights.ndim == 2

    with torch.no_grad():
        if isinstance(smplx_kwargs, dict):
            smplx_out, _ = getSMPLXOut(smplx_kwargs, device, smplx_params, BS=512, run_with_verts=False, to_cpu=True)
        else:
            smplx_out = getModelOut(smplx_kwargs, smplx_params, BS=512, with_vertices=False, device=device, to_cpu=True)

        proj = projectBatchP(K @ RT, smplx_out['joints'][:,mapper.smplx_idxs])

    body2d_err = avgL2distance(proj[:, mapper.body_subidxs], poses_2d[:, mapper.idxs][:, mapper.body_subidxs].to(proj.device), poses_2d_weights[:, mapper.idxs][:, mapper.body_subidxs].to(proj.device)).item()
    hand2d_err = avgL2distance(proj[:, mapper.hand_subidxs], poses_2d[:, mapper.idxs][:, mapper.hand_subidxs].to(proj.device), poses_2d_weights[:, mapper.idxs][:, mapper.hand_subidxs].to(proj.device)).item()
    face2d_err = avgL2distance(proj[:, mapper.face_subidxs], poses_2d[:, mapper.idxs][:, mapper.face_subidxs].to(proj.device), poses_2d_weights[:, mapper.idxs][:, mapper.face_subidxs].to(proj.device)).item()
    print(f"2D Reprojection Error - Body: {body2d_err:.4f}, Hands: {hand2d_err:.4f}, Face: {face2d_err:.4f} for {str_name}")
    return avgL2distance(proj, poses_2d[:, mapper.idxs], poses_2d_weights[:, mapper.idxs])

def adjust_hand_shapes(smplx_kwargs, betas, mano_params, MAX_ITERS, lr, device, min_lr, reg_w_vertices, reg_w_betas, mano_model_path, mano_model_vertex_ids_path):
    betas_in_device = betas.device
    from .smpl_fx.body_models import SMPLFX
    import smplx, pickle
    mano_betas = torch.cat([mano_params['betas_r'], mano_params['betas_l']], dim=0).median(dim=0).values[None]
    mano_model = smplx.create(model_path=mano_model_path, model_type='mano', flat_hand_mean=smplx_kwargs['flat_hand_mean'])

    # Official MANO<->SMPL-X vertex correspondence: for each MANO vertex i (0..777),
    # {left,right}_hand[i] gives the matching SMPL-X vertex index. This preserves MANO's
    # vertex ordering, unlike np.unique(segmentation) which returns the same 778 vertices
    # but SORTED, scrambling the per-vertex correspondence with mano_out.vertices.
    mano_smplx = pickle.load(open(mano_model_vertex_ids_path, 'rb'), encoding='latin1')
    r_hand_idxs = np.asarray(mano_smplx['right_hand'])
    l_hand_idxs = np.asarray(mano_smplx['left_hand'])

    with torch.no_grad():
        mano_out = mano_model(betas=mano_betas)

    # Align by the hand-vertex CENTROID, not the wrist joint. MANO's wrist (joint 0) and
    # SMPL-X's wrists (joints 20/21) come from different joint regressors, so anchoring on
    # them injects a ~1.5cm rigid offset into every vertex (mean err 0.015 -> 0.003 when
    # switching to centroid). Centroid alignment is a pure, translation-invariant shape match.
    mano_hand = (mano_out.vertices - mano_out.vertices.mean(dim=1, keepdim=True)).to(device)
    smplx_model = SMPLFX(**smplx_kwargs).to(device)

    betas = betas.clone().detach().to(device).requires_grad_(True)
    # Anchor toward the INITIAL betas (which carry the face/body identity from the detectors),
    # NOT toward zero. betas are shared across the whole SMPL-X mesh, so a pull-to-zero prior
    # neutralises the face identity while chasing the near-neutral MANO hand shape.
    betas_init = betas.clone().detach()

    optimizer = torch.optim.Adam([betas], lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.8, patience=2, min_lr=min_lr)
    other_vertices_idxs = None
    vertex_weights = None

    for i in range(MAX_ITERS):
        optimizer.zero_grad()
        smplx_out = smplx_model(betas=betas)
        if other_vertices_idxs is None:
            # vertices is (B, V, 3): the vertex count is dim 1. Using shape[0] (=batch=1) made
            # other_vertices_idxs == [0], so the "keep body/face fixed" reg watched a single vertex.
            other_vertices_idxs = list(set(list(range(smplx_out.vertices.shape[-2]))) - set(list(r_hand_idxs) + list(l_hand_idxs)))
            other_vertices_copy = smplx_out.vertices[:, other_vertices_idxs].clone().detach()
            # Per-vertex confidence from the residual that survives centroid alignment at init.
            # MANO's wrist stump/cap (ring verts ~33-44, 106-122) has no true SMPL-X counterpart
            # -- it blends into the forearm -- so those verts cannot be matched by any betas.
            # Down-weight them (Cauchy weight, scale = 90th-pct residual) so they stop dominating.
            with torch.no_grad():
                r0 = smplx_out.vertices[:, r_hand_idxs]
                res = (r0 - r0.mean(dim=1, keepdim=True) - mano_hand).norm(dim=-1)[0]  # (778,)
                scale = torch.quantile(res, 0.90)
                vertex_weights = (scale ** 2 / (res ** 2 + scale ** 2))[None, :, None]  # (1,778,1)

        smplx_r_hand = smplx_out.vertices[:, r_hand_idxs]
        smplx_r_hand = smplx_r_hand - smplx_r_hand.mean(dim=1, keepdim=True)
        smplx_l_hand = smplx_out.vertices[:, l_hand_idxs]
        smplx_l_hand = smplx_l_hand - smplx_l_hand.mean(dim=1, keepdim=True)
        smplx_l_hand[...,0] *= -1

        loss = (torch.abs(smplx_r_hand - mano_hand) * vertex_weights).mean() * 0.5 \
             + (torch.abs(smplx_l_hand - mano_hand) * vertex_weights).mean() * 0.5

        # mean (not sum) now that this spans ~9700 body/face vertices, so its scale is
        # comparable to the hand loss. This is the term that keeps the face/body identity.
        reg_loss = torch.abs(smplx_out.vertices[:, other_vertices_idxs] - other_vertices_copy).mean()

        # deviation from the initial betas, NOT ||betas|| -> does not pull the face to neutral.
        reg_loss_betas = torch.abs(betas - betas_init).mean()

        loss = loss + reg_w_vertices * reg_loss + reg_w_betas * reg_loss_betas
        loss.backward()
        optimizer.step()
        scheduler.step(loss)

        to_break = optimizer.param_groups[0]['lr'] <= min_lr

        if i == 0 or i == MAX_ITERS - 1 or to_break:
            print(f'Hand shape optimization: iter {i}, loss {loss.item():.7f} reg loss {reg_loss.item():.7f} reg loss on betas {reg_loss_betas.item():.7f} betas norm %.4f' % torch.linalg.norm(betas, dim=-1).mean().item())

            # from drawer import plotPoses, getEdgesPairs
            # plotPoses([smplx_r_hand[0], smplx_l_hand[0], mano_hand[0]], None, s=2.0, show=False, legend=['smplx right hand', 'smplx left hand', 'mano left hand'])
            # plotPoses([torch.cat((smplx_r_hand[0], mano_hand[0]))], getEdgesPairs(mano_hand.shape[-2]), s=1.0, show=False)
            # plotPoses([smplx_out.vertices[:, other_vertices_idxs][0], other_vertices_copy[0]], None, s=2.0, show=True, legend=['before', 'after'], elev=100, azim=-90)

        if to_break:
            break

    return betas.detach().to(betas_in_device)