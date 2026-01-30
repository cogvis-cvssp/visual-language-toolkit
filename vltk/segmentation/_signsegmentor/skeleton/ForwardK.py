import numpy as np, torch


class ForwardK:
    @staticmethod
    def angles2rotsBackward(angles, skeleton, R_nodes):
        """
		angles: B x A
		R_nodes: list, the leaf nodes are full : B x N x 3 x 3, other will be filled
		"""
        angular_tensor = skeleton.getAnglesTensor(angles)

        def appendR(node_idx, R):
            if R_nodes[node_idx] is not None:
                if isinstance(R_nodes[node_idx], list):
                    R_nodes[node_idx] += [R]
                else:
                    R_nodes[node_idx] = [R_nodes[node_idx], R]
            else:
                R_nodes[node_idx] = R

        def recursiveBFS(nodes):
            if len(nodes) == 0:
                return
            new_nodes = []
            for node in nodes:
                for child in node.children:
                    # print(node.idx, 'child', child.idx, 'len child children', len(child.children))
                    if len(child.children) == 0:  # child is leaf
                        if child.dependent_ori:
                            if len(child.ori) != 0:
                                # print('fill', node.idx)
                                appendR(
                                    node.idx,
                                    torch.matmul(
                                        R_nodes[child.idx],
                                        euler_angles_to_matrix(
                                            angular_tensor[
                                                :, child.idx, child.mask_ori
                                            ],
                                            child.ori,
                                        ).transpose(-1, -2),
                                    ),
                                )
                            else:
                                # print('fill no ori', node.idx)
                                appendR(node.idx, R_nodes[child.idx])

                new_nodes += node.children

            recursiveBFS(new_nodes)
            for node in nodes:
                for child in node.children:
                    if len(child.children) != 0:
                        if child.dependent_ori:
                            if len(child.ori) != 0:
                                # print('after fill', node.idx)
                                appendR(
                                    node.idx,
                                    torch.matmul(
                                        R_nodes[child.idx],
                                        euler_angles_to_matrix(
                                            angular_tensor[
                                                :, child.idx, child.mask_ori
                                            ],
                                            child.ori,
                                        ).transpose(-1, -2),
                                    ),
                                )
                            else:
                                # print('after fill no ori', node.idx)
                                appendR(node.idx, R_nodes[child.idx])
                        elif len(child.ori) != 0:
                            # print('after fill not dependent', node.idx)
                            appendR(
                                node.idx,
                                euler_angles_to_matrix(
                                    angular_tensor[:, child.idx, child.mask_ori],
                                    child.ori,
                                ).transpose(-1, -2),
                            )

        recursiveBFS(skeleton.roots)

    @staticmethod
    def forward(angles, pose, offsets_, nodes, R_list=None):
        """
		offsets should be either B x N x 3 x 1 or N x 3 x 1
		pose is B x N x 3
		angles is B x N x 3
		"""
        assert angles.ndim == 3
        if R_list is None:
            R_list = np.array([None for i in range(pose.shape[1])])
            # todo: convert rotations in advance, fix multiplication over children (not in indices)
            for node in nodes:
                if np.sum(node.mask_ori) == 0:
                    R_list[node.idx] = (
                        torch.tensor(
                            np.identity(3), dtype=angles.dtype, device=angles.device
                        )
                        .view(-1, 3, 3)
                        .repeat(angles.shape[0], 1, 1)
                    )
                else:
                    R_list[node.idx] = euler_angles_to_matrix(
                        angles[:, node.idx, node.mask_ori], node.ori
                    )
        offsets = offsets_[None, :] if offsets_.ndim == 3 else offsets_
        assert offsets.ndim == 4  # offsets are B x N x 3 x 1
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                children_idxs = []
                for child in node.children:
                    if child.dependent_ori:
                        if len(child.ori) != 0:
                            R_list[child.idx] = torch.matmul(
                                R_list[node.idx],
                                euler_angles_to_matrix(
                                    angles[:, child.idx, child.mask_ori], child.ori
                                ),
                            )
                        else:
                            R_list[child.idx] = R_list[node.idx]
                    elif len(child.ori) != 0:
                        R_list[child.idx] = euler_angles_to_matrix(
                            angles[:, child.idx, child.mask_ori], child.ori
                        )
                    children_idxs.append(child.idx)
                if children_idxs != []:
                    # print('children', children_idxs, 'node', node.idx)
                    pose[:, children_idxs] = (
                        torch.matmul(
                            torch.stack(list(R_list[children_idxs]), 1),
                            offsets[:, children_idxs],
                        )[..., 0]
                        + pose[:, None, node.idx]
                    )
                new_nodes += node.children
            nodes = new_nodes
        return R_list

    """
	# slower
	def forward(self, angles, pose, offsets_, nodes):
		R = euler_angles_to_matrix(angles, 'ZXY')
		offsets = offsets_[None,:] if offsets_.ndim == 3 else offsets_
		while len(nodes) > 0:
			new_nodes = []
			for node in nodes:
				children_idxs, multiply_idxs = [], []
				for child in node.children:
					if child.dependent_ori:
						if len(child.ori) != 0:
							multiply_idxs.append(child.idx)
						else:
							R[:,child.idx] = R[:,node.idx]
					children_idxs.append(child.idx)
				R[:,multiply_idxs] = R[:,[node.idx]] @ R[:,multiply_idxs]
				if children_idxs != []:
					# print('children', children_idxs, 'node', node.idx)
					pose[:, children_idxs] = torch.matmul(R[:,children_idxs], offsets[:,children_idxs])[:,:,:,0] + pose[:, None, node.idx]
				new_nodes += node.children
			nodes = new_nodes
		return R
	"""

    @staticmethod
    def forwardPoseSimple(skeleton, angles, offsets, origin=None):
        """
		angles: B x A
		offsets: O or B x O
		origin: None or B x K x 3
		"""
        assert angles.ndim == 2
        pose = torch.zeros(
            (len(angles), skeleton.num_nodes, 3),
            dtype=angles.dtype,
            device=angles.device,
        )
        if origin is not None:
            pose[..., skeleton.getRootIdxs(), :] = origin
        ForwardK.forward(
            skeleton.getAnglesTensor(angles),
            pose,
            skeleton.getOffsetsFull(offsets),
            skeleton.roots,
        )
        return pose

    @staticmethod
    def forwardAll(skeleton, angles, offsets_, origin=None, scale=None, angles_R=None):
        pose = torch.zeros(
            (len(angles), skeleton.num_nodes, 3),
            dtype=angles.dtype,
            device=angles.device,
        )
        if origin is not None:
            pose[:, skeleton.getRootIdxs()] = origin
        offsets = offsets_ if scale is None else offsets_ * scale
        ForwardK.forward(
            skeleton.getAnglesTensor(angles),
            pose,
            skeleton.getOffsetsFull(offsets),
            skeleton.roots,
        )
        return skeleton.subSamplePose(pose)

    @staticmethod
    def getRot(skeleton, angles_, local_to_global):
        nodes = skeleton.roots
        if local_to_global:
            angles = skeleton.getAnglesTensor(angles_)
        else:
            angles = angles_
            if len(angles.shape) == 3:
                assert len(angles.shape) == 3 and angles.shape[-1] == 3
                R = euler_angles_to_matrix(angles, "ZXY")
            elif len(angles.shape) == 4:
                assert angles.shape[-1] == 3 and angles.shape[-2] == 3
                R = angles

        R_list = np.array([None for i in range(angles.shape[1])])
        for node in nodes:
            if np.sum(node.mask_ori) == 0:
                R_list[node.idx] = (
                    torch.tensor(
                        np.identity(3), dtype=angles.dtype, device=angles.device
                    )
                    .view(-1, 3, 3)
                    .repeat(angles.shape[0], 1, 1)
                )
            else:
                if local_to_global:
                    R_list[node.idx] = euler_angles_to_matrix(
                        angles[:, node.idx, node.mask_ori], node.ori
                    )
                else:
                    R_list[node.idx] = R[:, node.idx]
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                for child in node.children:
                    if child.dependent_ori:
                        if len(child.ori) != 0:
                            if local_to_global:
                                R_list[child.idx] = R_list[
                                    node.idx
                                ] @ euler_angles_to_matrix(
                                    angles[:, child.idx, child.mask_ori], child.ori
                                )
                            else:
                                R_list[child.idx] = (
                                    R[:, node.idx].transpose(1, 2) @ R[:, child.idx]
                                )
                        else:
                            R_list[child.idx] = R_list[node.idx]
                    elif len(child.ori) != 0:
                        if local_to_global:
                            R_list[child.idx] = euler_angles_to_matrix(
                                angles[:, child.idx, child.mask_ori], child.ori
                            )
                        else:
                            R_list[child.idx] = R[:, child.idx]
                new_nodes += node.children
            nodes = new_nodes
        R = torch.stack(list(R_list), 1)
        return R
        angles_3d = matrix_to_euler_angles(R, "ZXY")
        # print(angles_.isnan().sum(), R.isnan().sum(), angles_3d.isnan().sum())
        # with torch.no_grad(): angles_3d[angles_3d.isnan()] = 0.0
        return (
            angles_3d
            if local_to_global
            else angles_3d.view(angles_3d.shape[0], -1)[:, skeleton.angles_tensor_idxs]
        )

    @staticmethod
    def forwardPose(
        skeleton, angles, scale=None, T=None, R=None, offsets=None, origin=None
    ):
        # angles : NUM_BATCHES x NUM_ANGLES
        # offsets : 1d array, NUM_OFFSETS
        NUM_BATCHES = angles.shape[0]
        angles_idx, offsets_idx, scale_idx, origin_idx = 0, 0, 0, 0
        poses_all = []
        for skeleton_ in skeleton.skeletons:
            pose = torch.zeros(
                (NUM_BATCHES, skeleton_.num_nodes, 3),
                dtype=angles.dtype,
                device=angles.device,
            )
            if origin is not None:
                pose[:, skeleton_.getRootIdxs()] = origin[
                    :, origin_idx : origin_idx + len(skeleton_.getRootIdxs())
                ]
                origin_idx += len(skeleton_.getRootIdxs())
            if offsets is None:
                offsets_ = skeleton_.getOffsetsValues()
            else:
                offsets_ = offsets[
                    ...,
                    offsets_idx : offsets_idx + skeleton_.getOffsetsValues().numel(),
                ]
                offsets_idx += skeleton_.getOffsetsValues().numel()
            ForwardK.forward(
                skeleton_.getAnglesTensor(
                    angles[:, angles_idx : angles_idx + skeleton_.getNumberOfAngles()]
                ),
                pose,
                skeleton_.getOffsetsFull(offsets_),
                skeleton_.roots,
            )
            pose = skeleton_.subSamplePose(pose)
            angles_idx += skeleton_.getNumberOfAngles()
            poses_all.append(pose)
        pose = skeleton.concatePoses(torch.cat(poses_all, 1))
        if R is not None:
            # assert R.shape == (NUM_BATCHES, 3, 3)
            pose = torch.matmul(R, pose.transpose(1, 2)).transpose(1, 2)
        if T is not None:
            # assert T.shape == torch.Size([NUM_BATCHES, 1, 3])
            pose = pose + T
        if scale is not None:
            pose *= scale.view(-1, 1, 1)
        # pose is NUM_BATCHES x NUM_POINTS x 3
        return pose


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

    if axis == "X":
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("letter must be either X, Y or Z.")
    return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))


def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    # assert len(convention) == euler_angles.numel()
    # euler_angles must be tensor of size: [..., NUM_ANGLES] or scalar
    if euler_angles.numel() == 1 or (
        len(euler_angles.shape) == 1 and len(euler_angles) > 3
    ):
        NUM_ANGLES = 1
    else:
        NUM_ANGLES = euler_angles.shape[-1]
    assert 1 <= NUM_ANGLES <= 3 and len(convention) == NUM_ANGLES
    if NUM_ANGLES == 1:
        if euler_angles.ndim > 1:
            euler_angles = euler_angles[..., 0]  # flatten last dimension
        return _axis_angle_rotation(convention[0], euler_angles)
    matrices = [
        _axis_angle_rotation(c, e)
        for c, e in zip(convention, torch.unbind(euler_angles, -1))
    ]
    if len(matrices) == 2:
        return torch.matmul(matrices[0], matrices[1])
    else:
        return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])
