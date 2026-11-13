import torch, numpy as np
from . import rotation_conversions



def project3DPoints(Ps_, points_3D_):
	NUM_VIEWS = len(Ps_)
	points_3D = points_3D_ if points_3D_.shape[0] == 3 else points_3D_.T
	Ps = np.concatenate((Ps_)).reshape(NUM_VIEWS, 3, 4)
	images_points = Ps[:,:3,:3] @ points_3D + Ps[:,:,-1].reshape(NUM_VIEWS, 3, 1)
	images_points = images_points[:, :2] / images_points[:, 2].reshape(NUM_VIEWS, 1, -1)
	return images_points.transpose(0,2,1)



def projectBatchP(P, poses):
	# P is B x 3 x 4
	# pose is B x PTS x 3
	# out is B x PTS x 2
	poses_2d = torch.matmul(P[..., :3, :3], poses.transpose(-1,-2)) + P[..., :,  [-1]]
	return (poses_2d[...,:2,:] / poses_2d[...,[2],:]).transpose(-1,-2)

def projectBatchK(K, poses):
	# K is ... x 3 x 3
	# pose is ... x PTS x 3
	# out is ... x PTS x 2
	assert K.shape[-1] == K.shape[-2] == 3
	poses_2d = torch.matmul(K[..., :3, :3], poses.transpose(-1,-2))
	return (poses_2d[...,:2,:] / (1e-10 + poses_2d[...,[2],:])).transpose(-1,-2)


def projectP(P, poses, with_depth=False):
	# P is CAM x 3 x 4
	# pose is N x PTS x 3
	# out is N x CAM x PTS x 2
	# while P.ndim < poses.ndim: P = P[None]
	# poses_2d = torch.matmul(P[..., :3, :3], poses.transpose(-1,-2)[:, None]) + P[..., :,  [-1]]

	if poses.ndim == 3:
		if P.ndim == 3:
			poses_2d = torch.matmul(P[None, :, :3, :3], poses.transpose(-1,-2)[:, None]) + P[None, :, :,  [-1]]
		elif P.ndim == 4:
			poses_2d = torch.matmul(P[:, :, :3, :3], poses.transpose(-1,-2)[:, None]) + P[:, :, :,  [-1]]
		else: assert False
	elif poses.ndim == 4:
		poses_2d = torch.matmul(P[None, None, :, :3, :3], poses.transpose(-1,-2)[..., None, :, :]) + P[None, None, :, :,  [-1]]
	else: assert False
	depths = poses_2d[...,[2],:]
	pts2d = (poses_2d[...,:2,:] / (depths + 1e-10)).transpose(-1,-2)
	if with_depth:
		return pts2d, depths.squeeze(-2)
	return pts2d

def project(pose, K, rigid_angles, T):
	# K	: 3 x 3
	# rigid_angles : C x 3
	# T : C x 3 x 1
	# pose : B x N x 3
	# return : B x C x N x 2
	# K [R t] * X = K [RX + t]
	poses_2d_est = K @ (rotation_conversions.euler_angles_to_matrix(rigid_angles, "ZXY") @ pose.transpose(1,2)[:, None] + T)
	return (poses_2d_est[:,:,:2] / poses_2d_est[:,:,[2]]).transpose(2,3)


def rigidTransform(pts, R, t):
	"""
	pts : B x N x 3
	R : 1 x 3 x 3 or B x 3 x 3
	t: 1 x 1 x 3 or B x 1 x 3
	or

	pts : B x 1 x N x 3
	R : 1 x K x 3 x 3
	t: 1 x K x 1 x 3
	"""
	pts_new = (R @ pts.transpose(-1, -2)).transpose(-1,-2)
	if t is not None:
		pts_new = pts_new + t
	return pts_new

def rigidTransformRT(pts, Rt):
	"""
	pts : ... x N x 3
	Rt : ... x 3 x 4
	"""
	# assert pts.ndim == Rt.ndim
	return (Rt[...,:3] @ pts.transpose(-1, -2) + Rt[...,[-1]]).transpose(-1,-2)


import math
def intrinsic_matrix_from_field_of_view(fov_degrees, imshape, to_torch=False):
	# imshape is (height, width)
	fov_radians = fov_degrees * np.pi / 180.
	larger_side = max(imshape[0], imshape[1])
	focal_length = larger_side / (math.tan(fov_radians / 2.) * 2.)
	K = np.array([[focal_length, 0, imshape[1] / 2.], [0, focal_length, imshape[0] / 2.], [0, 0, 1]])
	if to_torch:
		K = torch.from_numpy(K).float()
	return K

def batched_fov_from_intrinsics(K):
    """
    Calculates Field of View in degrees from a batched intrinsic matrix K.

    Args:
        K (torch.Tensor): Intrinsic matrices of shape (B, 3, 3).

    Returns:
        torch.Tensor: FoV in degrees of shape (B,).
    """
    # Extract batched parameters
    focal_length = K[:, 0, 0]  # Shape: (B,)
    cx = K[:, 0, 2]            # Shape: (B,)
    cy = K[:, 1, 2]            # Shape: (B,)

    # Infer the larger side for each item in the batch
    # We multiply by 2.0 since the principal point is half the image dimension
    larger_side = torch.max(cx, cy) * 2.0  # Shape: (B,)

    # Calculate FoV in radians using PyTorch's batched atan
    fov_radians = 2.0 * torch.atan(larger_side / (2.0 * focal_length))

    # Convert to degrees
    fov_degrees = fov_radians * (180.0 / math.pi)

    return fov_degrees

def batched_intrinsics_from_fov(fov_degrees, pp):
    """
    Calculates batched intrinsic matrices K from FoV and principal points.

    Args:
        fov_degrees (torch.Tensor): Field of Views in degrees, shape (B,).
        pp (torch.Tensor): Principal points (cx, cy) of shape (B, 2).

    Returns:
        torch.Tensor: Intrinsic matrices K of shape (B, 3, 3).
    """
    B = fov_degrees.shape[0]
    device = fov_degrees.device
    dtype = fov_degrees.dtype

    # Convert FoV to radians
    fov_radians = fov_degrees * (math.pi / 180.0)

    # Extract batched cx and cy
    cx = pp[:, 0]
    cy = pp[:, 1]

    # Infer the larger side dynamically from the principal points
    larger_side = torch.max(cx, cy) * 2.0

    # Calculate batched focal lengths
    focal_length = larger_side / (2.0 * torch.tan(fov_radians / 2.0))

    # Initialize an empty batched K matrix (B, 3, 3)
    K = torch.zeros((B, 3, 3), device=device, dtype=dtype)

    # Populate the matrix across the entire batch simultaneously
    K[:, 0, 0] = focal_length      # fx
    K[:, 1, 1] = focal_length      # fy
    K[:, 0, 2] = cx                # cx
    K[:, 1, 2] = cy                # cy
    K[:, 2, 2] = 1.0               # Scale factor

    return K

def nearest_rotation_batch(A: torch.Tensor) -> torch.Tensor:
    """
    Enforce each 3x3 matrix in batch A to be a valid rotation via SVD.
    A: (..., 3, 3)
    Returns R with det(R)=+1 and R^T R = I
    """
    U, _, Vt = torch.linalg.svd(A)
    R = U @ Vt
    det = torch.det(R)
    # Flip last column if det is negative
    mask = det < 0
    if mask.any():
        U[mask, :, -1] *= -1
        R = U @ Vt
    return R

def reoptimizeRT(X_world, x_proj, R, T, K, lr=1e-3, steps=100, with_R=False, batch_size=4096, device='cuda', conv='ZYX', min_lr=1e-6, PRINT_FREQ=10):
	"""
	X_world : B x N x 3
	x_proj : B x N x 2 (original projection)
	R: B x 3 x 3 or 1 x 3 x 3 or in euler B x 3 or 1 x 3
	T: B x 3 x 1 or 1 x 3 x 1
	K: B x 3 x 3 or 1 x 3 x 3
	returns:
	R_opt : B x 3 x 3 or 1 x 3 x 3
	T_opt : B x 3 x 1 or 1 x 3 x 1
	"""
	assert X_world.ndim == 3 and x_proj.ndim == 3
	assert X_world.shape[:2] == x_proj.shape[:2]
	assert X_world.shape[2] == 3 and x_proj.shape[2] == 2
	if R.ndim == 2:
		is_input_euler = True
		if len(R) == 1:
			assert R.shape[-1] == 3
		else:
			assert len(R) == len(X_world)
	else:
		is_input_euler = False
		assert R.ndim == 3 and R.shape[1] == 3 and R.shape[2] == 3
	assert T.ndim == 3 and T.shape[1] == 3 and T.shape[2] == 1
	assert K.ndim == 3 and K.shape[1] == 3 and K.shape[2] == 3

	num_chunks = (len(X_world) + batch_size - 1) // batch_size
	X_world = torch.chunk(X_world.detach().cpu() if num_chunks > 1 else X_world, num_chunks)
	x_proj = torch.chunk(x_proj.detach().cpu() if num_chunks > 1 else x_proj, num_chunks)

	T_opt = T.clone().detach().to(device).requires_grad_(True)
	is_single_RT = len(R) == 1
	if is_single_RT:
		assert len(T) == len(K) == 1
	if not is_single_RT:
		T_opt = torch.chunk(T_opt.detach(), num_chunks) # keep on GPU, its impact negiligible
		T_opt = [T_opt[i].detach().requires_grad_(True) for i in range(num_chunks)] # set again to ensure requires_grad is True for each chunk
	
	opt_list = [{'params': T_opt, 'lr': lr, 'name': 'T'}]
	from utils import matrix_to_euler_angles, euler_angles_to_matrix
	if with_R:
		if is_input_euler:
			R_opt = R.clone().detach().to(device).requires_grad_(True)
		else:
			R_opt = matrix_to_euler_angles(R.clone().detach().to(device), conv).requires_grad_(True)
		if not is_single_RT:
			R_opt = torch.chunk(R_opt.detach(), num_chunks) # keep on GPU, its impact negiligible
			R_opt = [R_opt[i].detach().requires_grad_(True) for i in range(num_chunks)] # set again to ensure requires_grad is True for each chunk
		opt_list.append({'params': R_opt, 'lr': lr, 'name': 'R'})
	else:
		if not is_single_RT:
			R = torch.chunk(R, num_chunks)

	K = K.to(device) # keep on GPU, its impact negiligible
	if not is_single_RT:
		K = torch.chunk(K, num_chunks) # offload to cpu

	optimizer = torch.optim.Adam(opt_list, lr=lr)
	scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.8, patience=0, min_lr=min_lr)
	best_loss = 1e10
	R_best, T_best = R, T
	for it in range(steps):
		loss_sum = 0.0
		for ci in range(num_chunks):
			optimizer.zero_grad()
			if with_R:
				R_curr = euler_angles_to_matrix(R_opt if is_single_RT else R_opt[ci], conv)
			else:
				R_curr = R if is_single_RT else R[ci]

			if is_single_RT:
				x_proj_est = projectBatchP(torch.cat([K @ R_curr, K.to(device) @ T_opt], dim=-1), X_world[ci].to(device))
			else:
				x_proj_est = projectBatchP(torch.cat([K @ R_curr, K[ci] @ T_opt[ci]], dim=-1), X_world[ci].to(device))
			loss = (x_proj_est - x_proj[ci].to(device)).abs().mean()
			loss.backward()
			if it % PRINT_FREQ == 0:
				print('Iter %04d, Loss: %.6f' % (it, loss.item()), 'lr %.6f' % optimizer.param_groups[0]['lr'])
			optimizer.step()
			loss_sum += loss.item()

		scheduler.step(loss_sum)
		if loss_sum < best_loss:
			best_loss = loss_sum
			if with_R:
				R_best = (R_opt if is_single_RT else torch.cat(R_opt)).clone().detach().cpu()
			T_best = (T_opt if is_single_RT else torch.cat(T_opt)).clone().detach().cpu()
		if abs(optimizer.param_groups[0]['lr'] - min_lr) < 1e-9:
			break

	R_best_euler = None
	if with_R:
		R_best_euler = R_best.clone().detach().cpu()
		R_best = euler_angles_to_matrix(R_best.to(device), conv).detach().cpu() # convert euler angles back to rotation matrix

	return R_best, T_best, R_best_euler


def sideViewCamera(points, RT, angle_deg=90.0):
	"""Extrinsics for a virtual camera orbited `angle_deg` around the subject's own vertical axis.

	The side view used to be made by yawing the body and keeping the scene camera. That is a true
	side view only while the camera is level: any rotation in the extrinsics is applied *after* the
	yaw, so it tips the side-on subject over rather than foreshortening a front-on one, and the
	pose reads as bent when it is not. --root_tilt_to_camera deliberately parks the subject's tilt
	in the extrinsics, so that assumption no longer holds.

	A look-at camera orbited about the subject is correct wherever the tilt is parked: it keeps the
	subject's own vertical vertical in the image, so the lean you see is the body's.

	Args:
		points: (T, N, 3) or (N, 3) world-space points -- SMPL-X vertices or joints, BEFORE the
			extrinsics are applied. Only their centroid is used, to place the orbit.
		RT: (3, 4) extrinsics of the scene camera; its up axis and its distance to the subject are
			reused, so the side view stays levelled to the scene.
	Returns:
		(3, 4) extrinsics looking at the subject from the side.
	"""
	assert points.shape[-1] == 3 and points.ndim in (2, 3), f"expected (T, N, 3) or (N, 3) points, got {tuple(points.shape)}"
	assert RT.shape == (3, 4), f"expected (3, 4) extrinsics, got {tuple(RT.shape)}"
	points, RT = points.detach().cpu().float(), RT.detach().cpu().float()
	R, t = RT[:, :3], RT[:, 3]

	centre = points.reshape(-1, 3).mean(0)
	# Level to the SCENE, taken from the camera (+Y_cam is down the image), never to the subject's
	# own root -- the root is the thing whose tilt is in question, so levelling to it cancels
	# exactly the posture the view exists to show and makes every configuration look alike.
	up = torch.nn.functional.normalize(-R.transpose(0, 1)[:, 1], dim=0)

	eye_old = -R.transpose(0, 1) @ t                      # scene camera centre, in world
	orbit = rotation_conversions.axis_angle_to_matrix(up * float(np.radians(angle_deg)))
	eye = centre + orbit @ (eye_old - centre)

	# Look-at, in this codebase's pinhole convention: +Z_cam forward, +Y_cam down the image.
	z_c = torch.nn.functional.normalize(centre - eye, dim=0)
	y_c = torch.nn.functional.normalize(-up + (up @ z_c) * z_c, dim=0)
	x_c = torch.cross(y_c, z_c, dim=0)
	R_side = torch.stack([x_c, y_c, z_c], dim=0)
	return torch.cat([R_side, (-R_side @ eye)[:, None]], dim=-1)
