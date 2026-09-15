import torch
import torch.nn.functional as F
import numpy as np

from .utils_smplx import getSMPLXOut
from .vision3d import batched_fov_from_intrinsics, batched_intrinsics_from_fov, projectP

def triangulateAllPoints(Ps, images_points, weights=None):
	# P			 is of shape NUM_IMAGES x 3		  x 4
	# images_points is of shape NUM_IMAGES x NUM_POINTS x 2
	# weights	   is of shape NUM_IMAGES x NUM_POINTS x 1 or None
	# output: NUM_POINTS x 3
	assert len(images_points.shape) == 3 and images_points.shape[-1] == 2 and len(Ps) == len(images_points)
	if weights is not None: assert weights.ndim == images_points.ndim
	NUM_CAMS, NUM_PTS, _ = images_points.shape
	if not torch.is_tensor(images_points): Ps, images_points = torch.tensor(Ps, dtype=torch.float32), torch.tensor(images_points, dtype=torch.float32)
	A = torch.zeros((NUM_PTS, 2*NUM_CAMS,4), dtype=images_points.dtype, device=images_points.device)
	cam_idxs = 2*np.arange(NUM_CAMS)
	if weights is None:
		A[:,cam_idxs  ] = (images_points[:,:,[0]] * Ps[:,None,2] - Ps[:,None,0]).transpose(0,1)
		A[:,cam_idxs+1] = (images_points[:,:,[1]] * Ps[:,None,2] - Ps[:,None,1]).transpose(0,1)
	else:
		A[:,cam_idxs  ] = (images_points[:,:,[0]] * Ps[:,None,2] - Ps[:,None,0]).transpose(0,1) * weights.transpose(0,1)
		A[:,cam_idxs+1] = (images_points[:,:,[1]] * Ps[:,None,2] - Ps[:,None,1]).transpose(0,1) * weights.transpose(0,1)
	_, _, vh = torch.linalg.svd(A, full_matrices=True)
	return (vh[:,-1] / vh[:,[-1],-1])[:,:3]

def triangulateAllPointsHelper(Ps, images_points, weights=None):
	# P			 is of shape NUM_IMAGES x 3		  x 4
	# images_points is of shape B x NUM_IMAGES x NUM_POINTS x 2
	B, NUM_CAMS, NUM_PTS, _ = images_points.shape
	images_points_reshaped = images_points.transpose(0,1).reshape(Ps.shape[0], -1, 2)
	if weights is not None: weights_reshaped = weights.transpose(0,1).reshape(Ps.shape[0], -1, 1)
	else: weights_reshaped = None
	poses_3d = triangulateAllPoints(Ps, images_points_reshaped, weights_reshaped)
	poses_3d = poses_3d.reshape(B, NUM_PTS, 3)
	return poses_3d


def triangulate_dlt_batched_with_conf(P, x, conf, thr):
    """
    Batched DLT with confidence masking.
    P: (C, 3, 4)
    x: (T, C, N, 2)
    conf: (T, C, N)
    Returns: (T, N, 3) 3D points, and (T, N) valid mask
    """
    T, C, N, _ = x.shape
    device = x.device
    
    # (T, C, N) mask based on threshold
    valid_cams = (conf > thr).float() 
    
    A = torch.zeros((T, N, C * 2, 4), device=device, dtype=P.dtype)
    for i in range(C):
        weight = valid_cams[:, i, :].unsqueeze(-1) # (T, N, 1)
        
        # Build A matrix and zero out rows for low-confidence cameras
        A[:, :, i*2, 0:3]   = (x[:, i, :, 0:1] * P[i, 2:3, :3] - P[i, 0:1, :3]) * weight
        A[:, :, i*2, 3:4]   = (x[:, i, :, 0:1] * P[i, 2:3, 3:] - P[i, 0:1, 3:]) * weight
        
        A[:, :, i*2+1, 0:3] = (x[:, i, :, 1:2] * P[i, 2:3, :3] - P[i, 1:2, :3]) * weight
        A[:, :, i*2+1, 3:4] = (x[:, i, :, 1:2] * P[i, 2:3, 3:] - P[i, 1:2, 3:]) * weight

    # Flatten T and N for SVD
    A_flat = A.view(T * N, C * 2, 4)
    _, _, V = torch.linalg.svd(A_flat)
    
    X = V[:, -1, :] # (T*N, 4)
    X_3d = X[:, :3] / (X[:, 3:4] + 1e-8)
    X_3d = X_3d.view(T, N, 3)
    
    # Point is valid only if seen by at least 2 cameras
    is_valid = (valid_cams.sum(dim=1) >= 2) 
    
    return X_3d, is_valid

def triangulate_one_camera(P, pts_2d, confs, thr, smplx_kwargs, smplx_params, smplx_idxs):
    assert P.ndim == 3 and P.shape[0] == 1, "This function is for single camera triangulation fallback"
    assert pts_2d.ndim == 4, "Expected shape (T, 1, N, 2)"
    assert confs.ndim == 3, "Expected shape (T, 1, N)"
    
    T, _, N = pts_2d.shape[:3]
    device = 'cuda'
    
    # Get prior
    target_3d = getSMPLXOut(smplx_kwargs, device, smplx_params, BS=512, run_with_verts=False, to_cpu=False)[0]['joints'][:, smplx_idxs]

    # P_matrices is (1, 3, 4)
    # Pseudo-inverse of P gives a mapping from 2D homogeneous to 3D homogeneous world coords
    P_pinv = torch.linalg.pinv(P[0]) # Shape: (4, 3)

    # 1. Get 3D point on the image plane in world coordinates
    homo_2d = torch.cat([pts_2d[:, 0, :, :], torch.ones((T, N, 1), device=device)], dim=-1) # (T, N, 3)
    X_img_plane = torch.matmul(homo_2d, P_pinv.T) # (T, N, 4)
    X_img_plane = X_img_plane[..., :3] / (X_img_plane[..., 3:] + 1e-8) # Convert homogeneous to 3D

    # 2. Get the Camera Center in world coordinates
    # Camera center C is the null space of P (where P * C = 0)
    _, _, V = torch.linalg.svd(P) # V is (1, 4, 4)
    C = V[0, -1, :] # Last row of V
    camera_center = (C[:3] / C[3]).view(1, 1, 3) # (1, 1, 3)

    # 3. The true World Ray direction
    ray_dir = F.normalize(X_img_plane - camera_center, dim=-1)

    # 4. Calculate the new 3D positions based on ray + depth prior
    ray_3d = camera_center + ray_dir * target_3d[..., 2:3]
    
    # 5. Apply Confidence Thresholding (The Fix)
    # Mask shape: (T, N) -> (T, N, 1) -> (T, N, 3) to match 3D coordinates
    valid_mask = (confs[:, 0, :] > thr).unsqueeze(-1).expand_as(ray_3d)
    
    # Safely overwrite ONLY the points where the 2D detector is confident
    target_3d = torch.where(valid_mask, ray_3d, target_3d)

    assert not torch.isnan(target_3d).any(), "NaNs detected in triangulated 3D points"
    assert not torch.isinf(target_3d).any(), "Infs detected in triangulated 3D points"
    return target_3d

def finetune_intrinsics(K, joints_3d, joints_2d, weights_2d, RT, MAX_ITERS=500, lr=5e-3, chunk_size=2048, min_lr=1e-5, PRINT_FREQ=10, patience=10, is_focal=False):
    """
    K : C x 3 x 3
    RT : C x 3 x 4
    joints_3d : B x N x 3
    joints_2d : B x C x N x 2
    """
    if is_focal:
        param = ((K[:, 0, 0] + K[:, 1, 1]) / 2.0).requires_grad_(True)
    else:
        param = batched_fov_from_intrinsics(K).requires_grad_(True)

    optimizer = torch.optim.Adam([param], lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, min_lr=min_lr, factor=0.8, patience=patience)
    # loss_fn = torch.nn.HuberLoss(reduction='none')
    for iter in range(MAX_ITERS):
        total_loss = 0.0
        for ch in range(0, joints_3d.shape[0], chunk_size):
            optimizer.zero_grad()
            K_curr = K.clone()
            if is_focal:
                K_curr[:, 0, 0] = param
                K_curr[:, 1, 1] = param
            else:
                K_curr = batched_intrinsics_from_fov(param, K[:, :2, 2])

            proj_2d = projectP(K_curr @ RT, joints_3d[ch:ch+chunk_size].to(K.device))
            # loss = loss_fn(proj_2d, joints_2d[ch:ch+chunk_size].to(K.device))
            loss = torch.abs(proj_2d - joints_2d[ch:ch+chunk_size].to(K.device))

            loss = (loss * weights_2d[ch:ch+chunk_size].to(K.device)).sum() / (weights_2d[ch:ch+chunk_size].to(K.device).sum() + 1e-8)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if iter % PRINT_FREQ == 0:
            if is_focal:
                focal = param.detach()
                fov = batched_fov_from_intrinsics(batched_intrinsics_from_fov(param.detach(), K[:, :2, 2]))
            else:
                fov = param.detach()
                focal = ((K_curr[:, 0, 0] + K_curr[:, 1, 1]) / 2.0).detach()

            print(f"Iter {iter}/{MAX_ITERS}, Loss: {total_loss:.6f} lr {optimizer.param_groups[0]['lr']:.3e}", 'focal', focal, 'fov', fov)

        scheduler.step(total_loss)

    if is_focal:
        K[:, 0, 0] = K[:, 1, 1] = param.detach()
    else:
        K = batched_intrinsics_from_fov(param.detach(), K[:, :2, 2])

    return K
