import sys, traceback
import torch, numpy as np, pdb, copy
from enum import Enum
from matplotlib import pyplot as plt


class SKELETON_PART(Enum):
    BODY = 0
    HAND = 1
    HAND_LEFT = 2
    HAND_RIGHT = 3
    FULL = 4
    UNKNOWN = -1
    HAND_RIGHT_BACKWARDS = 5


class Joint:
    def __init__(
        self,
        idx,
        children,
        mask_ori,
        dependent_ori=False,
        Rx=[-180, 180],
        Ry=[-180, 180],
        Rz=[-180, 180],
        name="",
    ):
        # ori is orientation is any combination of X Y Z of length 0 to 3
        # children is list
        self.idx = idx
        self.children = children
        self.dependent_ori = dependent_ori
        self.ori = ""
        self.mask_ori = mask_ori
        self.setOri(mask_ori)
        self.ori_constraints = [Rz, Rx, Ry]  # Z X Y convension must follow
        self.name = name

    def setOri(self, mask_ori):
        assert len(mask_ori) == 3
        self.mask_ori = mask_ori
        self.ori = ""
        if mask_ori[0]:
            self.ori += "Z"
        if mask_ori[1]:
            self.ori += "X"
        if mask_ori[2]:
            self.ori += "Y"


def getNumNodes(root):
    nodes = [root]
    num_nodes = 0
    while len(nodes) > 0:
        num_nodes += len(nodes)
        new_nodes = []
        for node in nodes:
            new_nodes += node.children
        nodes = new_nodes
    return num_nodes


def getOrderedNodes(nodes, num_nodes):
    nodes_ordered = [None for i in range(num_nodes)]
    parents_idxs = torch.zeros(num_nodes, dtype=torch.int) - 1

    leaves = []
    while len(nodes) > 0:
        new_nodes = []
        for node in nodes:
            nodes_ordered[node.idx] = node
            if len(node.children) == 0:
                leaves.append(node.idx)
            else:
                new_nodes += node.children
                for child in node.children:
                    parents_idxs[child.idx] = node.idx
        nodes = new_nodes
    return nodes_ordered, parents_idxs, torch.tensor(leaves, dtype=int)


class Skeleton:
    def __init__(self, device, dtype=torch.float32):
        self.convention = "ZXY"
        self.device = device
        self.dtype = dtype
        self.num_virtual_nodes = 0
        self.sk_part = SKELETON_PART.UNKNOWN

    def setOffsets(self, roots, num_nodes, offsets_dict):
        self.angles_constraints, self.offsets_sign, self.offsets_idxs, self.values_idxs, self.offsets_vals = (
            [],
            [],
            [],
            [],
            [],
        )
        self.angles_tensor_idxs, self.angles_values_range = [], []
        self.node_angle_indexing = {}
        self.angle_idx2joint = []

        self.nodes_ordered, self.parents_idxs, self.leaves = getOrderedNodes(
            roots, num_nodes
        )
        self.root_idxs = [root.idx for root in self.roots]
        self.root_angles_idxs = []
        self.node2names = {}
        self.name2nodes = {}
        self.num_root_angles = np.sum([np.sum(node.mask_ori) for node in roots])
        for node in self.nodes_ordered:
            self.node2names[node.idx] = node.name
            self.name2nodes[node.name] = node.idx
            for k_ori, is_ori in enumerate(node.mask_ori):
                if is_ori:
                    # print(len(self.angles_tensor_idxs), ') idx', node.idx * 3 + k_ori, 'node', node.idx, 'constraint', node.ori_constraints[k_ori])
                    if node.idx not in self.node_angle_indexing:
                        self.node_angle_indexing[node.idx] = {}
                    self.node_angle_indexing[node.idx][k_ori] = len(
                        self.angles_tensor_idxs
                    )
                    if node.idx in self.root_idxs:
                        self.root_angles_idxs.append(
                            self.node_angle_indexing[node.idx][k_ori]
                        )
                    self.angles_tensor_idxs.append(node.idx * 3 + k_ori)
                    self.angle_idx2joint.append((node.idx, k_ori))
                    self.angles_constraints.append(node.ori_constraints[k_ori])
        self.root_angles_mask = torch.zeros(len(self.angles_constraints), dtype=bool)
        self.root_angles_mask[self.root_angles_idxs] = True
        # print('------------------------------------------------')
        offsets_key_to_val_idx = {}
        for k, key in enumerate(offsets_dict.keys()):
            self.offsets_vals.append(offsets_dict[key][0])
            offsets_key_to_val_idx[key] = (offsets_dict[key][0], k)
            if key[-1] == "y":
                shift = 1
            elif key[-1] == "z":
                shift = 2
            elif key[-1] == "x":
                shift = 0
            else:
                assert False
            for (joint_idx, sign) in offsets_dict[key][1]:
                self.values_idxs.append(k)
                self.offsets_idxs.append(joint_idx * 3 + shift)
                self.offsets_sign.append(sign)

        self.proportions_constraints = []

        self.proportions_idxs = []
        self.proportions_sign = []
        self.values_idxs_for_proportions = []
        self.offsets_idxs_proportions = []

        self.proportions_idxs_double = []
        self.proportions_sign_double = []
        self.values_idxs_for_proportions_double = []
        self.offsets_idxs_proportions_double = []

        has_offsets_constraints_defined = hasattr(self, "offsets_constraints")
        if hasattr(self, "proportions"):
            proportions_keys_idxs = {}
            for i, proportion in enumerate(self.proportions):
                proportions_keys_idxs[proportion["name"]] = (
                    len(offsets_key_to_val_idx) + i
                )

            if not has_offsets_constraints_defined:
                self.offsets_constraints = []
                for v in self.offsets_vals:
                    assert v > 0
                    self.offsets_constraints.append([1e-2 * v, 1e2 * v])

            for proportion in self.proportions:
                ref = proportion["ref"]
                key = proportion["name"]
                if key[-1] == "y":
                    shift = 1
                elif key[-1] == "z":
                    shift = 2
                elif key[-1] == "x":
                    shift = 0
                else:
                    assert False

                self.offsets_vals.append(0.5 * (proportion["min"] + proportion["max"]))
                self.proportions_constraints.append(
                    [proportion["min"], proportion["max"]]
                )
                # print(proportion['name'], proportion['ref'], proportion['min'], proportion['max'])
                # self.offsets_vals.append(offsets_key_to_val_idx[ref][0])
                assert len(proportion["nodes"]) == len(proportion["signs"])
                for node, sign in zip(proportion["nodes"], proportion["signs"]):
                    if ref in offsets_key_to_val_idx:
                        self.proportions_idxs.append(len(self.offsets_vals) - 1)
                        self.values_idxs_for_proportions.append(
                            offsets_key_to_val_idx[ref][1]
                        )
                        self.offsets_idxs_proportions.append(node * 3 + shift)
                        self.proportions_sign.append(sign)
                    else:
                        # had to be double reference
                        assert ref in proportions_keys_idxs
                        self.proportions_idxs_double.append(len(self.offsets_vals) - 1)
                        self.values_idxs_for_proportions_double.append(
                            proportions_keys_idxs[ref]
                        )
                        self.offsets_idxs_proportions_double.append(node * 3 + shift)
                        self.proportions_sign_double.append(sign)

                    # self.offsets_idxs.append(proportion['node'] * 3 + shift)
                    # self.values_idxs.append(offsets_key_to_val_idx[ref][1])
                    # self.offsets_sign.append((proportion['max'] + proportion['min'])*.5)
            self.proportions_sign = torch.tensor(
                self.proportions_sign, dtype=self.dtype
            )
            if len(self.proportions_sign_double) > 0:
                self.proportions_sign_double = torch.tensor(
                    self.proportions_sign_double, dtype=self.dtype
                )
            self.offsets_constraints = torch.tensor(
                self.offsets_constraints + self.proportions_constraints,
                dtype=self.dtype,
            )
        else:
            if not has_offsets_constraints_defined:
                self.offsets_constraints = self.computeOffsetsContraints(
                    self.offsets_vals
                )
        # pdb.set_trace()

        self.angles_tensor_idxs = torch.tensor(self.angles_tensor_idxs, dtype=int)
        self.angles_constraints = (
            torch.tensor(
                np.array(self.angles_constraints), dtype=self.dtype, device=self.device
            )
            * np.pi
            / 180
        )
        self.offsets_vals = torch.tensor(
            self.offsets_vals, dtype=self.dtype, device=self.device
        )
        self.offsets_idxs = torch.tensor(self.offsets_idxs, dtype=int)
        self.offsets_sign = torch.tensor(
            self.offsets_sign, dtype=self.dtype, device=self.device
        )
        self.values_idxs = torch.tensor(self.values_idxs, dtype=int)
        self.offsets_init = torch.zeros(
            (self.num_nodes, 3, 1), dtype=self.dtype, device=self.device
        )
        # self.num_offsets = len(offsets_dict.keys())
        self.num_offsets = len(self.offsets_vals)
        self.neg_offsets_mask = self.offsets_vals < 0

        # self.edges_pairs1, self.edges_pairs2_upper, self.edges_pairs2_lower, self.idxs_edges_order = self.computeEdges()

        self.offsets_edges = {}
        for key in offsets_dict:
            self.offsets_edges[key] = []
            for (node, _) in offsets_dict[key][1]:
                self.offsets_edges[key].append([self.parents_idxs[node], node])
            if key[-1] == "x":
                axis = 0
            elif key[-1] == "y":
                axis = 1
            elif key[-1] == "z":
                axis = 2
            else:
                assert False
            self.offsets_edges[key] = (
                torch.tensor(self.offsets_edges[key], dtype=torch.long),
                axis,
            )

    def to(self, device, deepcopy=True):
        copy_ = copy.deepcopy(self) if deepcopy else self
        copy_.device = device
        if copy_.getName() == "body_mediapipe":
            return copy_
        if copy_.getName() == "mediapipe_orig":
            copy_.skeleton_body = copy_.skeleton_body.to(device, deepcopy)
            copy_.skeleton_hand = copy_.skeleton_hand.to(device, deepcopy)
            return copy_
        if copy_.getName() == "human3.6_full":
            copy_.skeleton_body = copy_.skeleton_body.to(device, deepcopy)
            return copy_
        copy_.angles_constraints = copy_.angles_constraints.to(device)
        copy_.offsets_vals = copy_.offsets_vals.to(device)
        copy_.offsets_sign = copy_.offsets_sign.to(device)
        copy_.offsets_init = copy_.offsets_init.to(device)
        copy_.offsets_constraints = copy_.offsets_constraints.to(device)
        if isinstance(copy_, HumanSkeleton):
            if hasattr(copy_, "skeleton_hand"):
                copy_.skeleton_hand = copy_.skeleton_hand.to(device, deepcopy)
            if hasattr(copy_, "skeleton_body"):
                copy_.skeleton_body = copy_.skeleton_body.to(device, deepcopy)
        return copy_

    def cpu(self, deepcopy=True):
        return self.to("cpu", deepcopy)

    def getEdges(self):
        raise NotImplementedError

    def computeOffsetsContraints(self, offsets_vals, min_scale=5e-2, max_scale=15):
        # assert offsets_vals.ndim == 1

        offsets_constraints = []
        for ii, (k, v) in enumerate(self.offsets_dict.items()):
            v = v[0]
            constraint = [min_scale * v, max_scale * v]
            offsets_constraints.append(constraint if v > 0 else constraint[::-1])
        return torch.tensor(
            offsets_constraints + self.proportions_constraints, dtype=self.dtype
        )

    def getLeaves(self):
        return self.leaves

    def getAnglesTensor(self, angles_values, angles=None):
        if angles is None:
            if angles_values.ndim == 1:
                angles = torch.zeros(
                    (1, self.num_nodes, 3),
                    dtype=self.dtype,
                    device=angles_values.device,
                )
            else:
                angles = torch.zeros(
                    (angles_values.shape[0], self.num_nodes, 3),
                    dtype=self.dtype,
                    device=angles_values.device,
                )
        # assert angles_values.shape[1] == self.angles_tensor_idxs.numel()
        angles.view(angles.shape[0], -1)[:, self.angles_tensor_idxs] = angles_values
        return angles

    def getNumberOfAngles(self):
        return self.angles_tensor_idxs.numel()

    def getOffsetsValues(self, is_grad=False):
        return self.offsets_vals.clone().requires_grad_(is_grad)

    def getOffsetsFull(self, offsets_values, offsets_init=None):
        """
		offsets_values: B x D or D
		"""
        # off2 = offsets_values.clone()
        assert offsets_values.shape[-1] == len(self.offsets_vals)
        if offsets_values.ndim == 1:
            offsets = self.offsets_init.clone()
            offsets = offsets.to(offsets_values.device)
            if self.proportions_idxs:
                offsets.flatten()[self.offsets_idxs] = offsets_values[self.values_idxs]
                offsets.flatten()[self.offsets_idxs_proportions] = (
                    self.proportions_sign.to(offsets_values.device)
                    * offsets_values[self.proportions_idxs]
                    * offsets_values[self.values_idxs_for_proportions]
                )
                if len(self.offsets_idxs_proportions_double) > 0:
                    # torch.linalg.norm(off2 - offsets_values) # should be zero
                    # todo: could be done more efficient, x = a * p1, y = a * p1 * p2
                    off2 = offsets_values.clone()
                    off2[self.proportions_idxs] *= offsets_values[
                        self.values_idxs_for_proportions
                    ]
                    offsets.flatten()[self.offsets_idxs_proportions_double] = (
                        self.proportions_sign_double.to(offsets_values.device)
                        * off2[self.proportions_idxs_double]
                        * off2[self.values_idxs_for_proportions_double]
                    )
            else:
                offsets.flatten()[self.offsets_idxs] = (
                    self.offsets_sign.to(offsets_values.device)
                    * offsets_values[self.values_idxs]
                )
        elif offsets_values.ndim == 2:
            offsets = (
                offsets_init.clone()
                if offsets_init is not None
                else self.offsets_init.clone()[None, :].repeat(
                    offsets_values.shape[0], 1, 1, 1
                )
            ).to(offsets_values.device)
            if self.proportions_idxs:
                offsets.view(offsets.shape[0], -1)[
                    :, self.offsets_idxs
                ] = offsets_values[:, self.values_idxs]
                offsets.view(offsets.shape[0], -1)[:, self.offsets_idxs_proportions] = (
                    self.proportions_sign.view(1, -1).to(offsets_values.device)
                    * offsets_values[:, self.proportions_idxs]
                    * offsets_values[:, self.values_idxs_for_proportions]
                )
            else:
                offsets.view(offsets.shape[0], -1)[:, self.offsets_idxs] = (
                    self.offsets_sign.view(1, -1).to(offsets_values.device)
                    * offsets_values[:, self.values_idxs]
                )
        else:
            assert False
        return offsets

    def getOffsets(self, is_grad=False):
        return self.getOffsetsFull(self.getOffsetsValues(is_grad))

    def getRootIdxs(self):
        return self.root_idxs

    def subSamplePose(self, pose):
        return pose

    def extendProbs(self, probs):
        return probs

    def extendPose(self, poses):
        return poses

    def concatePoses(self, poses):
        return poses

    def centralizePose(self, poses):
        raise NotImplementedError

    def getJointWeight(self):
        raise NotImplementedError

    def getZeroPose(self, batch_size=1):
        return torch.zeros(
            (batch_size, self.num_nodes, 3), dtype=self.dtype, device=self.device
        )

    def getRootAnglesIdxs(self):
        return self.root_angles_idxs

    def normalizeMLP(self, poses):
        raise NotImplementedError

    def getConnections(self):
        raise NotImplementedError

    def getConnectionsVirtual(self):
        return self.getConnections()

    def computeEdges(self):
        """
		out:
		edges_pairs1 : num_offsets - 1
		edges_pairs2_upper, edges_pairs2_lower : (num_offsets-1) * (num_offsets-2) / 2
		"""
        edges_pairs1 = torch.tensor(
            [(i, 0) for i in range(1, self.num_offsets)], dtype=int
        )
        edges_pairs2_upper = []
        edges_pairs2_lower = []
        idxs_order = []
        cnt1 = cnt2 = 0
        for i in range(1, self.num_offsets):
            for j in range(1, self.num_offsets):
                if j > i:
                    edges_pairs2_upper.append([i, j])
                    idxs_order.append(cnt1)
                    cnt1 += 1
                elif j < i:
                    edges_pairs2_lower.append([i, j])
                    idxs_order.append(
                        cnt2 + int((self.num_offsets - 1) * (self.num_offsets - 2) / 2)
                    )
                    cnt2 += 1

        idxs_order = []
        edges_pairs2_upper = torch.tensor(edges_pairs2_upper, dtype=int)
        total = torch.cat((edges_pairs2_upper, edges_pairs2_upper[:, [1, 0]]))
        for i in range(1, self.num_offsets):
            for j in range(1, self.num_offsets):
                if i != j:
                    idxs_order.append(
                        torch.where((total == torch.tensor([i, j])).sum(-1) == 2)[
                            0
                        ].item()
                    )
        idxs_order = torch.tensor(idxs_order, dtype=int)
        assert idxs_order.numel() == idxs_order.unique().numel()
        return (
            edges_pairs1,
            edges_pairs2_upper,
            torch.tensor(edges_pairs2_lower, dtype=int),
            idxs_order,
        )

    def multiplyEdges(self, params, scale=1.0):
        """
		params:
		for every except first multiply every except first and itself + symmetry
		of size B x (num_offsets - 1) * (num_offsets - 2) / 2 + (num_offsets - 1)
		"""

        offsets = (
            torch.ones(len(params), self.num_offsets, device=params.device) * scale
        )
        offsets[:, 1:] *= params[:, : self.num_offsets - 1]
        offsets_upper = (
            offsets[:, self.edges_pairs2_upper[:, 1]]
            * params[:, self.num_offsets - 1 :]
        )
        offsets_lower = (
            offsets[:, self.edges_pairs2_upper[:, 0]]
            / params[:, self.num_offsets - 1 :]
        )
        # for k, (x,y) in enumerate(self.edges_pairs2_upper):
        # 	if self.offsets_vals[x] / self.offsets_vals[y] < 0:
        # 		assert (params[:,self.num_offsets-1+ k] < 0).all()
        # 	else:
        # 		assert (params[:,self.num_offsets-1+ k] > 0).all()
        # 	assert (offsets_upper[:,k] * offsets[:,x] > 0).all()
        # 	assert (offsets_lower[:,k] * offsets[:,y] > 0).all()

        offsets_symm = torch.cat((offsets_upper, offsets_lower), -1)[
            :, self.idxs_edges_order
        ].view(-1, self.num_offsets - 1, self.num_offsets - 2)
        offsets[:, 1:] = (offsets_symm.sum(-1) + offsets[:, 1:]) / (
            self.num_offsets - 1
        )

        # assert torch.logical_xor(offsets < 0, self.neg_offsets_mask[None,:]).sum() == 0
        # assert torch.logical_xor(params[:, :self.num_offsets-1] < 0, self.neg_offsets_mask[None,1:]).sum() == 0
        return offsets


class Human36Skeleton(Skeleton):
    free_joint = [-180, 180]
    spine_around = [-80, 80]
    spine_left_right = [-60, 60]
    spine_bottom_up = [-155, 45]
    elbow_joint = [0, 160]
    ankle_joint = [-160, 0]
    elbow_bottom_up = [-80, 180]
    elbow_left_right = [-180, 45]
    elbow_around = [-45, 90]
    ankle_joint_bottom_up = [-70, 110]
    ankle_joint_left_right = [-80, 45]
    ankle_joint_around = [-90, 60]
    shoulder_bottom_up = [-60, 50]
    shoulder_left_right = [-40, 50]
    headtop_around = [-90, 90]
    headtop_left_right = [-80, 80]
    headtop_bottom_up = [-90, 75]

    def __init__(self, device, dtype=torch.float32, offsets_dict=None):
        super().__init__(device, dtype)
        self.JOINTS = {
            "HipCenter": 0,
            "RHip": 1,
            "RKnee": 2,
            "RFoot": 3,
            "LHip": 4,
            "LKnee": 5,
            "LFoot": 6,
            "Spine": 7,
            "Neck": 8,
            "HeadCenter": 9,
            "HeadTop": 10,
            "LShoulder": 11,
            "LElbow": 12,
            "LWrist": 13,
            "RShoulder": 14,
            "RElbow": 15,
            "RWrist": 16,
        }
        self.BONES = [
            ["HipCenter", "RHip"],
            ["RHip", "RKnee"],
            ["RKnee", "RFoot"],
            ["HipCenter", "LHip"],
            ["LHip", "LKnee"],
            ["LKnee", "LFoot"],
            ["HipCenter", "Spine"],
            ["Spine", "Neck"],
            ["Neck", "HeadCenter"],
            ["HeadCenter", "HeadTop"],
            ["Neck", "LShoulder"],
            ["LShoulder", "LElbow"],
            ["LElbow", "LWrist"],
            ["Neck", "RShoulder"],
            ["RShoulder", "RElbow"],
            ["RElbow", "RWrist"],
        ]
        self.EDGES = [[self.JOINTS[s], self.JOINTS[e]] for s, e in self.BONES]
        if offsets_dict is None:
            self.offsets_dict = {
                "Shoulder_x": [
                    0.1510,
                    [(self.JOINTS["RShoulder"], -1), (self.JOINTS["LShoulder"], 1)],
                ],
                "Elbow_z": [
                    0.2789,
                    [(self.JOINTS["RElbow"], -1), (self.JOINTS["LElbow"], -1)],
                ],
                "Wrist_z": [
                    0.2517,
                    [(self.JOINTS["RWrist"], -1), (self.JOINTS["LWrist"], -1)],
                ],
                "Spine_z": [0.2335, [(self.JOINTS["Spine"], 1)]],
                "Hip_x": [
                    0.1329,
                    [(self.JOINTS["RHip"], -1), (self.JOINTS["LHip"], 1)],
                ],
                "Knee_z": [
                    0.4429,
                    [(self.JOINTS["RKnee"], -1), (self.JOINTS["LKnee"], -1)],
                ],
                "Foot_z": [
                    0.4542,
                    [(self.JOINTS["RFoot"], -1), (self.JOINTS["LFoot"], -1)],
                ],
                "Neck_z": [0.2571, [(self.JOINTS["Neck"], 1)]],
                "HeadCenter_z": [0.1211, [(self.JOINTS["HeadCenter"], 1)]],
                "HeadTop_y": [0.1150, [(self.JOINTS["HeadTop"], 1)]],
            }
        else:
            self.offsets_dict = offsets_dict

        full_rot = [True, True, True]
        no_rot = [False, False, False]
        ankle_elbow_rot = [False, True, False]  # onle one rotation for wrist
        shoulder_rot = [True, False, True]
        # shoulder_joint_x = shoulder_joint_y = shoulder_joint_z = deg90_joint = elbow_joint = shoulder_shoulder_z = hip_hip_z = hip_z = hip_y = hip_x = free_joint

        wrist_r = Joint(
            16,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_joint),
            name="wrist r",
        )
        wrist_l = Joint(
            13,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_joint),
            name="wrist l",
        )

        elbow_r = Joint(
            15,
            [wrist_r],
            full_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_bottom_up),
            Ry=-np.flip(Human36Skeleton.elbow_left_right),
            Rz=Human36Skeleton.elbow_around,
            name="elbow r",
        )
        elbow_l = Joint(
            12,
            [wrist_l],
            full_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_bottom_up),
            Ry=Human36Skeleton.elbow_left_right,
            Rz=-np.flip(Human36Skeleton.elbow_around),
            name="elbow l",
        )

        shoulder_r = Joint(
            14,
            [elbow_r],
            shoulder_rot,
            True,
            Ry=-np.flip(Human36Skeleton.shoulder_bottom_up),
            Rz=Human36Skeleton.shoulder_left_right,
            name="shoulder r",
        )
        shoulder_l = Joint(
            11,
            [elbow_l],
            shoulder_rot,
            True,
            Ry=Human36Skeleton.shoulder_bottom_up,
            Rz=-np.flip(Human36Skeleton.shoulder_left_right),
            name="shoulder l",
        )

        foot_r = Joint(
            3,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.ankle_joint),
            name="foot r",
        )
        foot_l = Joint(
            6,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.ankle_joint),
            name="foot l",
        )

        knee_r = Joint(
            2,
            [foot_r],
            full_rot,
            True,
            Rx=-np.flip(Human36Skeleton.ankle_joint_bottom_up),
            Ry=-np.flip(Human36Skeleton.ankle_joint_left_right),
            Rz=Human36Skeleton.ankle_joint_around,
            name="knee r",
        )
        knee_l = Joint(
            5,
            [foot_l],
            full_rot,
            True,
            Rx=-np.flip(Human36Skeleton.ankle_joint_bottom_up),
            Ry=Human36Skeleton.ankle_joint_left_right,
            Rz=-np.flip(Human36Skeleton.ankle_joint_around),
            name="knee l",
        )

        hip_r = Joint(1, [knee_r], no_rot, True, name="hip r")
        hip_l = Joint(4, [knee_l], no_rot, True, name="hip l")

        head_top = Joint(
            10, [], [False, True, False], True, Rx=[0, 15], name="head top"
        )
        head_center = Joint(
            9,
            [head_top],
            full_rot,
            True,
            Rz=Human36Skeleton.headtop_around,
            Rx=-np.flip(Human36Skeleton.headtop_bottom_up),
            Ry=Human36Skeleton.headtop_left_right,
            name="head center",
        )
        # neck = Joint(8, [shoulder_r, shoulder_l, head_center], full_rot, True, Rz=[-10, 10], Rx=[-40,0], Ry=[-15,15])# probably redundant joint angles
        neck = Joint(
            8,
            [shoulder_r, shoulder_l, head_center],
            [False, True, False],
            True,
            Rx=[0, 40],
            name="neck",
        )
        spine = Joint(
            7,
            [neck],
            full_rot,
            True,
            Rz=Human36Skeleton.spine_around,
            Rx=-np.flip(Human36Skeleton.spine_bottom_up),
            Ry=Human36Skeleton.spine_left_right,
            name="spine",
        )

        self.root = Joint(
            0,
            [hip_r, hip_l, spine],
            full_rot,
            Rx=Human36Skeleton.free_joint,
            Ry=Human36Skeleton.free_joint,
            Rz=Human36Skeleton.free_joint,
            name="hip center",
        )

        self.roots = [self.root]
        self.num_nodes = len(self.JOINTS)
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.skeletons = [self]
        self.num_virtual_nodes = 0
        self.skeleton_body = self

    def getConnections(self):
        return self.EDGES

    def getName(self):
        return "human3.6"

    def centralizePose(self, poses):
        assert poses.shape[-2] == self.num_nodes
        return poses - poses[..., [self.root.idx], :]

    def transformPose(self, poses):
        raise NotImplementedError

    def getJointWeight(self):
        weights = torch.ones(self.num_nodes, dtype=self.dtype)
        weights[[self.name2nodes["hip l"], self.name2nodes["hip r"]]] *= 5  # weight hip
        weights[
            [self.name2nodes["wrist l"], self.name2nodes["wrist r"]]
        ] *= 4  # weight wrists
        return weights

    def getAngularWeights(self):
        weights = torch.ones(len(self.angles_constraints), dtype=self.dtype)
        weights[:3] *= 10
        return weights


class HandSkeleton(Skeleton):
    ###########################################
    ############## constraints ################
    ###########################################
    free_joint = [-180, 180]
    full_rot = [True, True, True]
    no_rot = [False, False, False]
    # accordingly to this bottom part does not have roll angle, in total should be 26 DoF for the hand.
    # https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=6347551
    bottom_rot = [True, True, False]
    # right / left hand: Z - bottom-up,  Y - around, X - right-left
    finger_rot = [True, False, False]
    deg90_top = [-90, 5]
    deg135_middle = [-135, 0]
    deg90_bottom = [-90, 0]
    # deg135_middle = [-135, 8]; deg90_bottom = [-90, 20]
    # deg135_middle = [-135, 135]; deg90_bottom = [-90, 90]
    pinky_bottom_rx = [-15, 40]
    finger_bottom_ry = [-15, 15]
    thumb_bottom_rz = [-25, 25]
    thumb_bottom_ry = [-60, 15]
    thumb_bottom_rx = [-40, 5]
    ring_bottom_rx = [-17, 17]
    middle_bottom_rx = [-25, 25]
    index_bottom_rx = [-40, 25]
    ###########################################

    @staticmethod
    def getOffsets_():
        return {
            "thumb_start_y": [1.13, [(2, 1)]],
            "thumb_middle_y": [0.93, [(3, 1)]],
            "thumb_top_y": [1.25, [(4, 1)]],
            "finger_start_y": [1.07, [(6, 1), (10, 1), (14, 1)]],
            "finger_middle_y": [0.98, [(7, 1), (11, 1), (15, 1)]],
            "finger_top_y": [0.88, [(8, 1), (12, 1), (16, 1)]],
            "pinky_start_y": [0.93, [(18, 1)]],
            "pinky_middle_y": [0.82, [(19, 1)]],
            "pinky_top_y": [0.75, [(20, 1)]],
            "thumb_x": [0.19, [(1, 1)]],
            "thumb_y": [0.8, [(1, 1)]],
            "thumb_z": [-0.3, [(1, 1)]],
            "index_x": [-0.1, [(5, 1)]],
            "index_y": [2.7, [(5, 1)]],
            "index_z": [-0.01, [(5, 1)]],
            "middle_x": [-0.17, [(9, 1)]],
            "middle_y": [2.8, [(9, 1)]],
            "middle_z": [0.48, [(9, 1)]],
            "ring_x": [-0.09, [(13, 1)]],
            "ring_y": [2.5, [(13, 1)]],
            "ring_z": [0.84, [(13, 1)]],
            "pinky_x": [-0.07, [(17, 1)]],
            "pinky_y": [2.3, [(17, 1)]],
            "pinky_z": [1.15, [(17, 1)]],
        }

    @staticmethod
    def getRightHandRoot(enforce_wrist_constraints):
        finger_rot = HandSkeleton.finger_rot
        deg135_middle = HandSkeleton.deg135_middle
        deg90_top = HandSkeleton.deg90_top
        pinky_top = Joint(
            20,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="pinky_top r",
        )
        ring_top = Joint(
            16,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="ring_top r",
        )
        middle_top = Joint(
            12,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="middle_top r",
        )
        index_top = Joint(
            8,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="index_top r",
        )
        thumb_top = Joint(
            4,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="thumb_top r",
        )

        pinky_middle = Joint(
            19,
            [pinky_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="pinky_middle r",
        )
        ring_middle = Joint(
            15,
            [ring_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="ring_middle r",
        )
        middle_middle = Joint(
            11,
            [middle_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="middle_middle r",
        )
        index_middle = Joint(
            7,
            [index_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="index_middle r",
        )
        thumb_middle = Joint(
            3,
            [thumb_top],
            HandSkeleton.full_rot,
            True,
            Rx=[-5, 5],
            Ry=[-7, 7],
            Rz=[-70, 0],
            name="thumb_middle r",
        )

        pinky_bottom = Joint(
            18,
            [pinky_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=HandSkeleton.pinky_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=HandSkeleton.deg90_bottom,
            name="pinky_bottom r",
        )
        ring_bottom = Joint(
            14,
            [ring_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=HandSkeleton.ring_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=HandSkeleton.deg90_bottom,
            name="ring_bottom r",
        )
        middle_bottom = Joint(
            10,
            [middle_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=HandSkeleton.middle_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=HandSkeleton.deg90_bottom,
            name="middle_bottom r",
        )
        index_bottom = Joint(
            6,
            [index_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=HandSkeleton.index_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=HandSkeleton.deg90_bottom,
            name="index_bottom r",
        )
        thumb_bottom = Joint(
            2,
            [thumb_middle],
            HandSkeleton.full_rot,
            True,
            Rx=HandSkeleton.thumb_bottom_rx,
            Ry=HandSkeleton.thumb_bottom_ry,
            Rz=HandSkeleton.thumb_bottom_rz,
            name="thumb_bottom r",
        )

        pinky = Joint(17, [pinky_bottom], HandSkeleton.no_rot, True, name="pinky r")
        ring = Joint(13, [ring_bottom], HandSkeleton.no_rot, True, name="ring r")
        middle = Joint(9, [middle_bottom], HandSkeleton.no_rot, True, name="middle r")
        index = Joint(5, [index_bottom], HandSkeleton.no_rot, True, name="index r")
        thumb = Joint(1, [thumb_bottom], HandSkeleton.no_rot, True, name="thumb r")

        if enforce_wrist_constraints:
            return Joint(
                0,
                [pinky, ring, index, middle, thumb],
                HandSkeleton.full_rot,
                True,
                Rz=[-80, 80],
                Rx=[-45, 45],
                Ry=[-180, 90],
                name="hand wrist r",
            )
        else:
            return Joint(
                0,
                [pinky, ring, index, middle, thumb],
                HandSkeleton.full_rot,
                Rx=HandSkeleton.free_joint,
                Ry=HandSkeleton.free_joint,
                Rz=HandSkeleton.free_joint,
                name="hand wrist r",
            )

    def __init__(
        self,
        device,
        dtype=torch.float32,
        offsets_dict=None,
        enforce_wrist_constraints=False,
    ):
        super().__init__(device, dtype=dtype)
        # assert False, 'it is deprecated'
        self.sk_part = SKELETON_PART.HAND
        if offsets_dict is None:
            self.offsets_dict = HandSkeleton.getOffsets_()
        else:
            self.offsets_dict = copy.deepcopy(offsets_dict)

        self.root = HandSkeleton.getRightHandRoot(enforce_wrist_constraints)
        self.root_left = copy.deepcopy(self.root)
        if enforce_wrist_constraints:
            self.root_left.ori_constraints[2] = -np.flip(self.root.ori_constraints[2])

        self.num_hand_pts = 21
        nodes = [self.root_left]
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                node.ori_constraints[0] = [
                    -node.ori_constraints[0][1],
                    -node.ori_constraints[0][0],
                ]  # change Z range
                node.idx += self.num_hand_pts
                new_nodes += node.children
                node.name = node.name[:-1] + "l"
            nodes = new_nodes
        for k in self.offsets_dict.keys():
            # TODO: do not change angle (constraint) but add scale -1 for this angle (it simplifies constraint as well). Reason: With training network, we do not need separate angles for two different hand, but it's enough to have one universal set of angles for both hands
            s = -1 if k[-1] == "x" else 1
            self.offsets_dict[k][1] += [
                (v[0] + self.num_hand_pts, s * v[1]) for v in self.offsets_dict[k][1]
            ]

        # print(self.offsets_dict, 'hand offsets after')
        self.num_nodes = 2 * self.num_hand_pts
        self.roots = [self.root, self.root_left]
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.num_hand_angles = len(self.angles_constraints) // 2

        flip_hand_angles_idxs = []
        for i in range(self.num_hand_angles):
            if not (
                self.angles_constraints[i]
                == self.angles_constraints[i + self.num_hand_angles]
            ).all():
                # print('angle', i, 'constraint', self.angles_constraints[i], self.angles_constraints[i+self.num_hand_angles], self.angle_idx2joint[i])
                flip_hand_angles_idxs.append(i)
                joint = self.angle_idx2joint[i][0]
                if 2 in self.node_angle_indexing[joint]:  # add also roll angle
                    flip_hand_angles_idxs.append(self.node_angle_indexing[joint][2])
        flip_hand_angles_idxs += [0, 2, 3, 5]

        # pdb.set_trace()
        self.flip_hand_angles_idxs = torch.tensor(
            flip_hand_angles_idxs, dtype=torch.long
        )
        self.root_angles_idxs = list(self.node_angle_indexing[self.root.idx].values())

    @staticmethod
    def getConnectionsHand_():
        return [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (9, 13),
            (13, 14),
            (14, 15),
            (15, 16),
            (13, 17),
            (17, 18),
            (18, 19),
            (19, 20),
            (17, 0),
        ]

    def getConnectionsHand(self):
        return HandSkeleton.getConnectionsHand_()

    def getConnections(self):
        hand1 = self.getConnectionsHand()
        hands = hand1 + [
            (v[0] + self.num_hand_pts, v[1] + self.num_hand_pts) for v in hand1
        ]
        return hands

    def getName(self):
        return "hands"

    def centralizePose(self, poses):
        if poses.shape[-2] == self.num_hand_pts:
            return poses - poses[..., [0], :]
        elif poses.shape[-2] == self.num_nodes:
            return torch.cat(
                (
                    poses[..., : self.num_hand_pts, :] - poses[..., [0], :],
                    poses[..., self.num_hand_pts :, :]
                    - poses[..., [self.num_hand_pts], :],
                ),
                -2,
            )
        assert False

    def extendPose(self, poses):
        return poses

    def extendProbs(self, weights):
        return weights

    def getJointWeight(self):
        weights = torch.ones(self.num_nodes, dtype=self.dtype)
        weights[
            [5, 17, self.num_hand_pts + 5, self.num_hand_pts + 17]
        ] *= 10  # weight index and pinky that determines orientation of a wrist
        return weights

    def getAngularWeights(self):
        weights = torch.ones(self.num_hand_angles, dtype=self.dtype)
        weights[self.root_angles_idxs] *= 10
        return torch.cat((weights, weights))

    def colorsLeft(self):
        return np.array([[255, 0, 0]]).repeat(self.num_hand_pts, 0)

    def colorsLeftEdges(self):
        return np.array([[100, 0, 0]]).repeat(len(self.getConnections()) // 2, 0)

    def colorsRight(self):
        return np.array([[0, 255, 0]]).repeat(self.num_hand_pts, 0)

    def colorsRightEdges(self):
        return np.array([[200, 50, 50]]).repeat(len(self.getConnections()) // 2, 0)

    def normalizeMLP(self, poses):
        poses = self.centralizePose(poses)
        return poses / (1e-10 + poses.abs().max(-1)[0].max(-1)[0][..., None, None])


def setAnglesConstraints(root, angles_constraints):
    num_nodes = getNumNodes(root)
    nodes_ordered = getOrderedNodes([root], num_nodes)[0]
    cnt = 0
    for i in range(num_nodes):
        for k, is_ori in enumerate(nodes_ordered[i].mask_ori):
            if is_ori:
                nodes_ordered[i].ori_constraints[k] = angles_constraints[cnt]
                cnt += 1


class HandSkeletonNew(Skeleton):
    def changeProportions(self, proportions, key):
        for p in proportions:
            if p["name"] == key:
                p_key = p
                break
        for p in proportions:
            if p["name"] == key:
                continue
            print(
                p["name"],
                p["min"],
                p["max"],
                1 / p_key["min"],
                1 / p_key["max"],
                p["min"] * (1 / p_key["min"]),
                p["max"] * (1 / p_key["max"]),
            )

    @staticmethod
    def getOffsetsAndProportions(REMOVE_SCALE):
        # we define only one bone length while other would be derived by proportions.
        # it could be a bit dangerous to predict only one value, since all other will depend on it
        # however, it will be solved either by 1) removing the scale, 2) constraining the first value prediction by a-priori data.

        # take largest limb length to minimize errors
        offsets_dict = {"index_root_y": [0.1, [(5, 1)]]}
        offsets_constraints = [[1.0, 1.0]] if REMOVE_SCALE else [[0.03, 0.15]]
        proportions = []
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "thumb_root_y",
                "nodes": [1],
                "min": 0.35,
                "max": 0.55,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "thumb_start_y",
                "nodes": [2],
                "min": 0.34,
                "max": 0.54,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "thumb_middle_y",
                "nodes": [3],
                "min": 0.3,
                "max": 0.4,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "thumb_top_y",
                "nodes": [4],
                "min": 0.21,
                "max": 0.31,
                "signs": [1],
            }
        )

        proportions.append(
            {
                "ref": "index_root_y",
                "name": "index_start_y",
                "nodes": [6],
                "min": 0.40,
                "max": 0.56,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "index_middle_y",
                "nodes": [7],
                "min": 0.22,
                "max": 0.32,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "index_top_y",
                "nodes": [8],
                "min": 0.16,
                "max": 0.26,
                "signs": [1],
            }
        )

        proportions.append(
            {
                "ref": "index_root_y",
                "name": "middle_root_y",
                "nodes": [9],
                "min": 0.86,
                "max": 1.15,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "middle_start_y",
                "nodes": [10],
                "min": 0.47,
                "max": 0.65,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "middle_middle_y",
                "nodes": [11],
                "min": 0.24,
                "max": 0.34,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "middle_top_y",
                "nodes": [12],
                "min": 0.18,
                "max": 0.28,
                "signs": [1],
            }
        )

        proportions.append(
            {
                "ref": "index_root_y",
                "name": "ring_root_y",
                "nodes": [13],
                "min": 0.80,
                "max": 0.99,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "ring_start_y",
                "nodes": [14],
                "min": 0.42,
                "max": 0.58,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "ring_middle_y",
                "nodes": [15],
                "min": 0.21,
                "max": 0.31,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "ring_top_y",
                "nodes": [16],
                "min": 0.15,
                "max": 0.25,
                "signs": [1],
            }
        )

        proportions.append(
            {
                "ref": "index_root_y",
                "name": "pinky_root_y",
                "nodes": [17],
                "min": 0.76,
                "max": 0.95,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "pinky_start_y",
                "nodes": [18],
                "min": 0.33,
                "max": 0.6,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "pinky_middle_y",
                "nodes": [19],
                "min": 0.16,
                "max": 0.26,
                "signs": [1],
            }
        )
        proportions.append(
            {
                "ref": "index_root_y",
                "name": "pinky_top_y",
                "nodes": [20],
                "min": 0.11,
                "max": 0.21,
                "signs": [1],
            }
        )
        return offsets_dict, proportions, offsets_constraints

    @staticmethod
    def getAngles(enforce_wrist_constraints, angles_constraints=None):
        finger_rot = HandSkeleton.finger_rot
        deg90_top = HandSkeleton.deg90_top

        deg135_middle = [-135, 8]
        deg90_bottom = [-90, 20]
        pinky_top = Joint(
            20,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="pinky_top_r",
        )
        ring_top = Joint(
            16,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="ring_top_r",
        )
        middle_top = Joint(
            12,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="middle_top_r",
        )
        index_top = Joint(
            8,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="index_top_r",
        )
        thumb_top = Joint(
            4,
            [],
            finger_rot,
            True,
            Rz=deg90_top,
            Rx=deg90_top,
            Ry=deg90_top,
            name="thumb_top_r",
        )

        pinky_middle = Joint(
            19,
            [pinky_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="pinky_middle_r",
        )
        ring_middle = Joint(
            15,
            [ring_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="ring_middle_r",
        )
        middle_middle = Joint(
            11,
            [middle_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="middle_middle_r",
        )
        index_middle = Joint(
            7,
            [index_top],
            finger_rot,
            True,
            Rz=deg135_middle,
            Rx=deg135_middle,
            Ry=deg135_middle,
            name="index_middle_r",
        )
        thumb_middle = Joint(
            3,
            [thumb_top],
            HandSkeleton.full_rot,
            True,
            Rx=[-5, 20],
            Ry=[-30, 15],
            Rz=[-40, -3],
            name="thumb_middle_r",
        )

        thumb_bottom_rz = [-25, 25]
        thumb_bottom_rx = [5, 40]
        thumb_bottom_ry = [-60, -20]
        ring_bottom_rx = [-30, 30]
        pinky_bottom_rx = [-30, 25]
        index_bottom_rx = [-16, 40]
        pinky_bottom = Joint(
            18,
            [pinky_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=pinky_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=deg90_bottom,
            name="pinky_start_r",
        )
        ring_bottom = Joint(
            14,
            [ring_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=ring_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=deg90_bottom,
            name="ring_start_r",
        )
        middle_bottom = Joint(
            10,
            [middle_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=HandSkeleton.middle_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=deg90_bottom,
            name="middle_start_r",
        )
        index_bottom = Joint(
            6,
            [index_middle],
            HandSkeleton.bottom_rot,
            True,
            Rx=index_bottom_rx,
            Ry=HandSkeleton.finger_bottom_ry,
            Rz=deg90_bottom,
            name="index_start_r",
        )
        thumb_bottom = Joint(
            2,
            [thumb_middle],
            HandSkeleton.full_rot,
            True,
            Rx=thumb_bottom_rx,
            Ry=thumb_bottom_ry,
            Rz=thumb_bottom_rz,
            name="thumb_start_r",
        )
        # Z - up and down, X - left / right, Y - around
        # pinky = Joint(17, [pinky_bottom], HandSkeleton.full_rot, True, name='pinky r', Rx=[15,30], Ry=[10, 40], Rz=[-20, 10])
        # ring = Joint(13, [ring_bottom], HandSkeleton.full_rot, True, name='ring r', Rx=[0,15], Ry=[-10, 30], Rz=[-20, 10])
        # middle = Joint(9, [middle_bottom], HandSkeleton.full_rot, True, name='middle r', Rx=[-15,-5], Ry=[-10, 15], Rz=[-10, 10])
        # index = Joint(5, [index_bottom], HandSkeleton.full_rot, True, name='index r', Rx=[-30,-15], Ry=[-15, 15], Rz=[-10, 10])
        # thumb = Joint(1, [thumb_bottom], HandSkeleton.full_rot, True, name='thumb r', Rx=[-70,-60], Ry=[-15, 15], Rz=[-30, -10])

        pinky = Joint(
            17,
            [pinky_bottom],
            HandSkeleton.full_rot,
            True,
            name="pinky_root_r",
            Rx=[22, 48],
            Ry=[5, 50],
            Rz=[-22, 7],
        )
        ring = Joint(
            13,
            [ring_bottom],
            HandSkeleton.full_rot,
            True,
            name="ring_root_r",
            Rx=[12, 40],
            Ry=[-7, 34],
            Rz=[-10, 10],
        )
        middle = Joint(
            9,
            [middle_bottom],
            HandSkeleton.full_rot,
            True,
            name="middle_root_r",
            Rx=[-5, 20],
            Ry=[-19, 26],
            Rz=[-5, 17],
        )
        index = Joint(
            5,
            [index_bottom],
            HandSkeleton.full_rot,
            True,
            name="index_root_r",
            Rx=[-20, -3],
            Ry=[-22, 22],
            Rz=[-5, 16],
        )
        thumb = Joint(
            1,
            [thumb_bottom],
            HandSkeleton.full_rot,
            True,
            name="thumb_root_r",
            Rx=[-70, -20],
            Ry=[-40, 0],
            Rz=[-40, 10],
        )

        # more restrictive:
        # pinky = Joint(17, [pinky_bottom], HandSkeleton.full_rot, True, name='pinky r', Rx=[35,36], Ry=[-5, 30], Rz=[-22, 7])
        # ring = Joint(13, [ring_bottom], HandSkeleton.full_rot, True, name='ring r', Rx=[19,21], Ry=[-2, 2], Rz=[-10, 10])
        # middle = Joint(9, [middle_bottom], HandSkeleton.full_rot, True, name='middle r', Rx=[5,6], Ry=[-3, 3], Rz=[-5, 17])
        # index = Joint(5, [index_bottom], HandSkeleton.full_rot, True, name='index r', Rx=[-10,-9], Ry=[-4, 4], Rz=[-5, 16])
        # thumb = Joint(1, [thumb_bottom], HandSkeleton.full_rot, True, name='thumb r', Rx=[-31,-29], Ry=[-40, 0], Rz=[-40, 10])

        if enforce_wrist_constraints:
            root = Joint(
                0,
                [pinky, ring, index, middle, thumb],
                HandSkeleton.full_rot,
                True,
                Rz=[-80, 80],
                Rx=[-45, 45],
                Ry=[-180, 90],
                name="hand_wrist_r",
            )
        else:
            root = Joint(
                0,
                [pinky, ring, index, middle, thumb],
                HandSkeleton.full_rot,
                Rx=HandSkeleton.free_joint,
                Ry=HandSkeleton.free_joint,
                Rz=HandSkeleton.free_joint,
                name="hand_wrist_r",
            )

        if angles_constraints is not None:
            setAnglesConstraints(root, angles_constraints)
        return root

    def __init__(
        self,
        device,
        dtype=torch.float32,
        offsets_dict=None,
        proportions=None,
        offsets_constraints=None,
        angles_constraints=None,
        enforce_wrist_constraints=False,
        REMOVE_SCALE=False,
    ):
        super().__init__(device, dtype=dtype)
        self.num_hand_pts = 21
        # self.changeProportions(HandSkeletonNew.getOffsetsAndProportions()[1], 'index_root_y'); pdb.set_trace()
        self.offsets_dict, self.proportions, self.offsets_constraints = HandSkeletonNew.getOffsetsAndProportions(
            REMOVE_SCALE
        )
        if offsets_dict is not None:
            self.offsets_dict = copy.deepcopy(offsets_dict)
        if proportions is not None:
            self.proportions = copy.deepcopy(proportions)
        if offsets_constraints is not None:
            self.offsets_constraints = copy.deepcopy(offsets_constraints)
        self.scale_constraint = copy.deepcopy(self.offsets_constraints)

        key = list(self.offsets_dict.keys())[0]
        self.offsets_dict[key][1].append(
            (self.offsets_dict[key][1][0][0] + self.num_hand_pts, 1)
        )
        for k in range(len(self.proportions)):
            self.proportions[k]["nodes"].append(
                self.num_hand_pts + self.proportions[k]["nodes"][0]
            )
            self.proportions[k]["signs"].append(1)

        self.root = HandSkeletonNew.getAngles(
            enforce_wrist_constraints, angles_constraints
        )
        self.root_left = copy.deepcopy(self.root)

        # if enforce_wrist_constraints: # being flipped later
        # 	self.root_left.ori_constraints[2] = -np.flip(self.root.ori_constraints[2])

        nodes = [self.root_left]
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                node.ori_constraints[0] = -np.flip(
                    node.ori_constraints[0]
                )  # change Z range
                # node.ori_constraints[1] = -np.flip(node.ori_constraints[1])
                node.ori_constraints[2] = -np.flip(node.ori_constraints[2])
                node.idx += self.num_hand_pts
                new_nodes += node.children
                node.name = node.name[:-1] + "l"
            nodes = new_nodes

        # for k in range(len(self.root_left.children)):
        # 	self.root_left.children[k].ori_constraints[1] = -np.flip(self.root_left.children[k].ori_constraints[1])

        # print(self.offsets_dict, 'hand offsets after')
        self.num_nodes = 2 * self.num_hand_pts
        self.roots = [self.root, self.root_left]
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.num_hand_angles = len(self.angles_constraints) // 2

        # flip_hand_angles_idxs = []
        flip_hand_angles_idxs = set()
        for i in range(self.num_hand_angles):
            if not (
                self.angles_constraints[i]
                == self.angles_constraints[i + self.num_hand_angles]
            ).all():
                # print('angle', i, 'constraint', self.angles_constraints[i], self.angles_constraints[i+self.num_hand_angles], self.angle_idx2joint[i])
                flip_hand_angles_idxs.add(i)
                joint = self.angle_idx2joint[i][0]
                if 2 in self.node_angle_indexing[joint]:  # add also roll angle
                    flip_hand_angles_idxs.add(self.node_angle_indexing[joint][2])
        flip_hand_angles_idxs.add(0)
        flip_hand_angles_idxs.add(2)
        flip_hand_angles_idxs.add(6)
        flip_hand_angles_idxs.add(27)
        flip_hand_angles_idxs = list(flip_hand_angles_idxs)
        self.flip_hand_angles_idxs = torch.tensor(
            flip_hand_angles_idxs, dtype=torch.long
        )
        # print(flip_hand_angles_idxs)
        # pdb.set_trace()

        self.root_angles_idxs = list(self.node_angle_indexing[self.root.idx].values())

    def getEdges(self):
        return HandRightSkeletonNew.getEdges_()

    @staticmethod
    def getConnectionsHand_():
        return [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (5, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (9, 13),
            (13, 14),
            (14, 15),
            (15, 16),
            (13, 17),
            (17, 18),
            (18, 19),
            (19, 20),
            (17, 0),
        ]

    def getConnectionsHand(self):
        return HandSkeleton.getConnectionsHand_()

    def getConnections(self):
        hand1 = self.getConnectionsHand()
        hands = hand1 + [
            (v[0] + self.num_hand_pts, v[1] + self.num_hand_pts) for v in hand1
        ]
        return hands

    def getName(self):
        return "hands_new"

    def centralizePose(self, poses):
        if poses.shape[-2] == self.num_hand_pts:
            return poses - poses[..., [0], :]
        elif poses.shape[-2] == self.num_nodes:
            return torch.cat(
                (
                    poses[..., : self.num_hand_pts, :] - poses[..., [0], :],
                    poses[..., self.num_hand_pts :, :]
                    - poses[..., [self.num_hand_pts], :],
                ),
                -2,
            )
        assert False

    def extendPose(self, poses):
        return poses

    def extendProbs(self, weights):
        return weights

    def getJointWeight(self):
        weights = torch.ones(self.num_hand_pts, dtype=self.dtype)
        # weight wrist palm and finger tips
        weights[[0, 5, 17, 4, 8, 12, 16, 20]] *= 2
        pdb.set_trace()
        weights = torch.cat((weights, weights))
        return weights

    def getAngularWeights(self):
        weights = torch.ones(self.num_hand_angles, dtype=self.dtype)
        weights[self.root_angles_idxs] *= 10
        return torch.cat((weights, weights))

    def colorsLeft(self):
        return np.array([[255, 0, 0]]).repeat(self.num_hand_pts, 0)

    def colorsLeftEdges(self):
        return np.array([[100, 0, 0]]).repeat(len(self.getConnections()) // 2, 0)

    def colorsRight(self):
        return np.array([[0, 255, 0]]).repeat(self.num_hand_pts, 0)

    def colorsRightEdges(self):
        return np.array([[200, 50, 50]]).repeat(len(self.getConnections()) // 2, 0)

    def normalizeMLP(self, poses):
        poses = self.centralizePose(poses)
        return poses / (1e-10 + poses.abs().max(-1)[0].max(-1)[0][..., None, None])


class HandRightSkeletonNew(Skeleton):
    def __init__(
        self,
        device="cpu",
        dtype=torch.float32,
        offsets_dict=None,
        proportions=None,
        offsets_constraints=None,
        angles_constraints=None,
        enforce_wrist_constraints=False,
        REMOVE_SCALE=False,
    ):
        super().__init__(device, dtype=dtype)
        self.offsets_dict, self.proportions, self.offsets_constraints = HandSkeletonNew.getOffsetsAndProportions(
            REMOVE_SCALE
        )
        if offsets_dict is not None:
            self.offsets_dict = copy.deepcopy(offsets_dict)
        if proportions is not None:
            self.proportions = copy.deepcopy(proportions)
        if offsets_constraints is not None:
            self.offsets_constraints = copy.deepcopy(offsets_constraints)
        self.scale_constraint = copy.deepcopy(self.offsets_constraints)

        self.root = HandSkeletonNew.getAngles(
            enforce_wrist_constraints, angles_constraints
        )
        self.num_nodes = self.num_hand_pts = 21
        self.roots = [self.root]
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.num_hand_angles = len(self.angles_constraints)
        self.root_angles_idxs = list(self.node_angle_indexing[self.root.idx].values())
        self.sk_part = SKELETON_PART.HAND_RIGHT

    @staticmethod
    def getEdges_():
        return [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (0, 9),
            (9, 10),
            (10, 11),
            (11, 12),
            (0, 13),
            (13, 14),
            (14, 15),
            (15, 16),
            (0, 17),
            (17, 18),
            (18, 19),
            (19, 20),
        ]

    def getEdges(self):
        return HandRightSkeletonNew.getEdges_()

    def getConnections(self):
        return HandSkeleton.getConnectionsHand_()

    def getName(self):
        return "right_hand_new"

    def centralizePose(self, poses):
        if poses.shape[-2] == self.num_hand_pts:
            return poses - poses[..., [0], :]
        assert False

    def extendPose(self, poses):
        return poses

    def extendProbs(self, weights):
        return weights

    def getJointWeight(self):
        weights = torch.ones(self.num_nodes, dtype=self.dtype)
        weights[[0, 5, 17, 4, 8, 12, 16, 20]] *= 2
        return weights

    def getAngularWeights(self):
        weights = torch.ones(self.num_hand_angles, dtype=self.dtype)
        weights[self.root_angles_idxs] *= 10
        return weights


class HandRightSkeletonMesh(Skeleton):
    def __init__(
        self, device="cpu", dtype=torch.float32, enforce_wrist_constraints=False
    ):
        super().__init__(device, dtype=dtype)

        self.offsets_dict, self.proportions, self.offsets_constraints = HandSkeletonNew.getOffsetsAndProportions(
            False
        )
        self.scale_constraint = copy.deepcopy(self.offsets_constraints)

        self.root = HandSkeletonNew.getAngles(enforce_wrist_constraints, None)
        self.num_nodes = self.num_hand_pts = 21
        self.roots = [self.root]

        levels = [self.roots]
        nodes = self.roots
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                new_nodes += node.children
            nodes = new_nodes
            levels.append(nodes)

        num_v_nodes_finger = 7
        circle_splits = 10
        degrees = np.linspace(0, 2 * np.pi, circle_splits + 1)[
            :-1
        ]  # the first and last values for angles are the same
        nodes_cnt = self.num_nodes
        scale_range = np.linspace(0, 1, num_v_nodes_finger)
        circle_sc = 0.04
        # pdb.set_trace()
        self.new_connections = []
        for l, level in enumerate(levels[::-1]):
            print("level", l, "/", len(levels))
            for node in level:
                print(node.idx, "num children", len(node.children))
                f_node_name, f_node_part = node.name.split("_")[:2]
                # new_children = []
                for child in node.children:
                    f_child_name, f_child_part = child.name.split("_")[:2]
                    for i in range(num_v_nodes_finger):
                        print("y offset", scale_range[i])
                        # self.proportions.append({'ref': f'{f_child_name}_{f_child_part}_y', 'name': f'{f_node_name}_{f_node_part}_{i}_y', 'nodes': np.arange(nodes_cnt, nodes_cnt+num_v_nodes_finger).tolist(), 'min': scale_range[i], 'max': scale_range[i], 'signs': np.ones(num_v_nodes_finger).tolist()})
                        self.proportions.append(
                            {
                                "ref": f"{f_child_name}_{f_child_part}_y",
                                "name": f"{f_node_name}_{f_node_part}_{i}_y",
                                "nodes": np.arange(
                                    nodes_cnt, nodes_cnt + circle_splits
                                ).tolist(),
                                "min": scale_range[i],
                                "max": scale_range[i],
                                "signs": (-np.ones(circle_splits)).tolist(),
                            }
                        )
                        for d in range(circle_splits):
                            # print('to node', node.name, 'add new child', f'{f_node_name}_{f_node_part}_{i}_{d}', 'use reference', f'{f_child_name}_{f_child_part}_y')
                            joint = Joint(
                                nodes_cnt,
                                [],
                                HandSkeleton.no_rot,
                                True,
                                name=f"{f_node_name}_{f_node_part}_{i}_{d}",
                            )
                            x, y = np.sin(degrees[d]), np.cos(degrees[d])
                            self.proportions.append(
                                {
                                    "ref": f"{f_child_name}_{f_child_part}_y",
                                    "name": f"{f_node_name}_{f_node_part}_{i}_{d}_x",
                                    "nodes": [nodes_cnt],
                                    "min": circle_sc * abs(x),
                                    "max": circle_sc * abs(x),
                                    "signs": [np.sign(x)],
                                }
                            )
                            self.proportions.append(
                                {
                                    "ref": f"{f_child_name}_{f_child_part}_y",
                                    "name": f"{f_node_name}_{f_node_part}_{i}_{d}_z",
                                    "nodes": [nodes_cnt],
                                    "min": circle_sc * abs(y),
                                    "max": circle_sc * abs(y),
                                    "signs": [np.sign(y)],
                                }
                            )
                            # self.proportions.append({'ref': 'index_root_y', 'name': f'{f_node_name}_{f_node_part}_{i}_{d}_x', 'nodes': [nodes_cnt], 'min': circle_sc*abs(x), 'max': circle_sc*abs(x), 'signs': [np.sign(x)]})
                            # self.proportions.append({'ref': 'index_root_y', 'name': f'{f_node_name}_{f_node_part}_{i}_{d}_z', 'nodes': [nodes_cnt], 'min': circle_sc*abs(y), 'max': circle_sc*abs(y), 'signs': [np.sign(y)]})

                            if i != num_v_nodes_finger - 1:
                                self.new_connections.append(
                                    [nodes_cnt, nodes_cnt + circle_splits]
                                )

                            if d != circle_splits - 1:
                                self.new_connections.append([nodes_cnt, nodes_cnt + 1])
                            else:
                                self.new_connections.append(
                                    [nodes_cnt, nodes_cnt - circle_splits + 1]
                                )
                            nodes_cnt += 1
                            child.children.append(joint)
                            # new_children.append(joint)
                # node.children += new_children
            # if l == 2: break
        self.num_nodes = self.num_hand_pts = nodes_cnt

        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.num_hand_angles = len(self.angles_constraints)
        self.root_angles_idxs = list(self.node_angle_indexing[self.root.idx].values())
        self.sk_part = SKELETON_PART.HAND_RIGHT

    def getConnections(self):
        return self.new_connections
        return HandSkeleton.getConnectionsHand_()


class BodyMediaPipeSkeletonForSignLanguageNew(Skeleton):
    def __init__(
        self,
        device,
        dtype=torch.float32,
        offsets_dict=None,
        proportions=None,
        offsets_constraints=None,
        angles_constraints=None,
        REMOVE_SCALE=False,
        init=True,
    ):
        super().__init__(device, dtype)
        self.sk_part = SKELETON_PART.BODY
        # TODO: neck hip may not be constant so change it to (elbow-shoulder)
        self.offsets_dict = {"neck_hip_y": [0.6, [(19, 1)]]}
        self.proportions = []
        if not init:
            return
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "shoulder_x",
                "nodes": [3, 0],
                "min": 3.002e-01,
                "max": 3.949e-01,
                "signs": [1, -1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "wrist_y",
                "nodes": [2, 5],
                "min": 4.104e-01,
                "max": 5.704e-01,
                "signs": [1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "nose_y",
                "nodes": [8],
                "min": 3.067e-01,
                "max": 4.950e-01,
                "signs": [-1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "hip_x",
                "nodes": [6, 7],
                "min": 3.941e-01,
                "max": 4.949e-01,
                "signs": [-0.5, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "elbow_y",
                "nodes": [1, 4],
                "min": 4.913e-01,
                "max": 6.6532e-01,
                "signs": [1, 1],
            }
        )

        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "ear_x",
                "nodes": [16, 15],
                "min": 1.003e-01,
                "max": 2.663e-01,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "ear_y",
                "nodes": [16, 15],
                "min": 0.100e-03,
                "max": 8.286e-02,
                "signs": [1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "ear_z",
                "nodes": [16, 15],
                "min": 2.001e-03,
                "max": 2.363e-01,
                "signs": [1, 1],
            }
        )

        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "mouth_x",
                "nodes": [18, 17],
                "min": 0.495e-04,
                "max": 5.343e-02,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "mouth_y",
                "nodes": [18, 17],
                "min": 4.079e-02,
                "max": 8.741e-02,
                "signs": [1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "mouth_z",
                "nodes": [18, 17],
                "min": 0.305e-03,
                "max": 6.967e-02,
                "signs": [1, 1],
            }
        )

        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "eye_inner_x",
                "nodes": [14, 11, 9, 12],
                "min": 1.0e-05,
                "max": 3.4e-02,
                "signs": [-1, 1, -1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "eye_x",
                "nodes": [13, 10],
                "min": 5.193e-02,
                "max": 8.561e-02,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "eye_y",
                "nodes": [13, 10],
                "min": 3.363e-02,
                "max": 8.156e-02,
                "signs": [-1, -1],
            }
        )
        self.proportions.append(
            {
                "ref": "neck_hip_y",
                "name": "eye_z",
                "nodes": [13, 10],
                "min": 1.114e-03,
                "max": 8.651e-02,
                "signs": [1, 1],
            }
        )

        self.offsets_constraints = [[1.0, 1.0]] if REMOVE_SCALE else [[0.3, 0.8]]

        if offsets_dict is not None:
            self.offsets_dict = copy.deepcopy(offsets_dict)
        if proportions is not None:
            self.proportions = copy.deepcopy(proportions)
        if offsets_constraints is not None:
            self.offsets_constraints = copy.deepcopy(offsets_constraints)

        self.scale_constraint = copy.deepcopy(self.offsets_constraints)

        # old:
        # shoulder_shoulder_z = [-20, 45]
        # elbow_joint_y = [-90, 40]
        # shoulder_y = [-30, 60]

        # new:
        shoulder_shoulder_z = [-50, 45]
        elbow_joint_y = [-90, 45]
        shoulder_y = [-40, 60]

        free_joint = [-180, 180]
        elbow_joint_x = [-180, 80]
        elbow_joint_z = [-30, 160]
        deg90_joint = [-90, 90]
        elbow_joint = [-160, 0]
        hip_hip_z = [-25, 25]
        hip_x = [-60, 60]
        hip_y = [-45, 45]
        hip_z = [-15, 15]
        # shoulder_joint_x = shoulder_joint_y = shoulder_joint_z = deg90_joint = elbow_joint = shoulder_shoulder_z = hip_hip_z = hip_z = hip_y = hip_x = free_joint
        full_rot = [True, True, True]
        no_rot = [False, False, False]
        ankle_elbow_rot = [False, True, False]
        # TODO: check if removing was OK
        wrist_right = Joint(
            2,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_joint),
            name="wrist r",
        )
        wrist_left = Joint(
            5,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_joint),
            name="wrist l",
        )

        # wrist_right = Joint(2, [], ankle_elbow_rot, True, Rx=Human36Skeleton.elbow_joint, name='wrist r')
        # wrist_left  = Joint(5, [], ankle_elbow_rot, True, Rx=Human36Skeleton.elbow_joint, name='wrist l')

        eye_right_inner_left = Joint(12, [], no_rot, True)
        eye_right_inner_right = Joint(14, [], no_rot, True)
        eye_right = Joint(
            13, [eye_right_inner_left, eye_right_inner_right], no_rot, True
        )
        ear_right = Joint(16, [], no_rot, True)
        eye_left_inner_left = Joint(9, [], no_rot, True)
        eye_left_inner_right = Joint(11, [], no_rot, True)
        eye_left = Joint(10, [eye_left_inner_left, eye_left_inner_right], no_rot, True)
        ear_left = Joint(15, [], no_rot, True)
        mouth_right = Joint(18, [], no_rot, True)
        mouth_left = Joint(17, [], no_rot, True)
        hip_left = Joint(
            7, [], no_rot, True, name="hip_l"
        )  # Z -left-right X - bottom-up, Y is around
        hip_right = Joint(
            6, [], no_rot, True, name="hip_r"
        )  # Z -left-right X - bottom-up, Y is around
        nose = Joint(
            8,
            [mouth_left, mouth_right, ear_left, ear_right, eye_left, eye_right],
            full_rot,
            True,
            Rx=np.array(deg90_joint) + np.array([20, 20]),
            Ry=deg90_joint,
            Rz=np.array(deg90_joint),
        )

        elbow_right = Joint(
            1,
            [wrist_right],
            full_rot,
            True,
            Rx=elbow_joint_x,
            Ry=elbow_joint_y,
            Rz=elbow_joint_z,
        )  # Z-left-right, X - bottom-up, Y-around
        elbow_left = Joint(
            4,
            [wrist_left],
            full_rot,
            True,
            Rx=elbow_joint_x,
            Ry=-np.flip(elbow_joint_y),
            Rz=-np.flip(elbow_joint_z),
        )
        shoulder_left = Joint(
            3,
            [elbow_left],
            [True, False, True],
            True,
            Rz=-np.flip(shoulder_shoulder_z),
            Ry=-np.flip(shoulder_y),
        )
        shoulder_right = Joint(
            0,
            [elbow_right],
            [True, False, True],
            True,
            Rz=shoulder_shoulder_z,
            Ry=shoulder_y,
        )

        # elbow_right = Joint(1, [wrist_right], full_rot, True, Rx=-np.flip(shoulder_joint_x), Ry=-np.flip(shoulder_joint_y), Rz=-np.flip(shoulder_joint_z)) # Z-left-right, X - bottom-up, Y-around
        # elbow_left  = Joint(4, [wrist_left ], full_rot, True, Rx=-np.flip(shoulder_joint_x), Ry=-np.flip(shoulder_joint_y), Rz=-np.flip(shoulder_joint_z))
        # shoulder_left  = Joint(3, [elbow_left], [True, False, True], True, Rz=shoulder_shoulder_z, Ry=shoulder_y)
        # shoulder_right = Joint(0, [elbow_right], [True, False, True], True, Rz=shoulder_shoulder_z, Ry=np.array(shoulder_y)+np.pi)

        hip_center = Joint(
            19, [hip_left, hip_right], full_rot, True, Rx=hip_x, Ry=hip_y, Rz=hip_z
        )
        # self.root = Joint(20, [shoulder_right, shoulder_left, nose, hip_center], full_rot, False, Rx=[-25, 25], Ry=[-135, 135], Rz=[-25, 25]) # full rot for training mlp
        self.root = Joint(
            20,
            [shoulder_right, shoulder_left, nose, hip_center],
            full_rot,
            False,
            Rx=[-25, 25],
            Ry=[-135, 135],
            Rz=[-25, 25],
        )  # full rot for training mlp

        if angles_constraints is not None:
            setAnglesConstraints(self.root, angles_constraints)

        self.roots = [self.root]
        self.num_nodes = 21
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.skeletons = [self]
        self.subsample_points = np.ones((self.num_nodes), dtype=bool)
        self.subsample_points[[19, 20]] = False
        self.num_virtual_nodes = 2
        self.root_angles_idxs = list(self.node_angle_indexing[self.root.idx].values())
        self.num_non_virtual_nodes = self.num_nodes - self.num_virtual_nodes

    def subSamplePose(self, pose):
        # return pose[...,self.subsample_points,:]
        if pose.shape[-2] == self.num_nodes - self.num_virtual_nodes:
            return pose
        elif pose.shape[-2] == self.num_nodes:
            return pose[..., self.subsample_points, :]
        else:
            raise NotImplementedError

    def getEdges(self):
        return [
            (19, 20),
            (0, 20),
            (1, 2),
            (20, 8),
            (6, 7),
            (0, 1),
            (8, 15, 0),
            (8, 15, 1),
            (8, 15, 2),
            (8, 18, 0),
            (8, 18, 1),
            (8, 18, 2),
            (13, 14),
            (8, 10, 0),
            (8, 10, 1),
            (8, 10, 2),
        ]

    def getConnections(self):
        return [
            (0, 1),
            (1, 2),  # arm right
            (0, 3),  # shoulder-shoulder
            (3, 4),
            (4, 5),  # arm left
            (0, 6),
            (6, 7),
            (7, 3),  # shoulders-hips, hip-hip
            (8, 9),
            (9, 10),
            (10, 11),
            (11, 15),
            (8, 12),
            (12, 13),
            (13, 14),
            (14, 16),
            (17, 18),
        ]  # head

    def getName(self):
        return "body_mediapipe_sign"

    def getBodyOrder(self):
        return [12, 14, 16, 11, 13, 15, 24, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    def extendPose(self, poses):
        if poses.shape[-2] == self.num_non_virtual_nodes:
            return torch.cat(
                (
                    poses,
                    0.5 * (poses[..., [6], :] + poses[..., [7], :]),
                    0.5 * (poses[..., [0], :] + poses[..., [3], :]),
                ),
                -2,
            )
        else:
            return poses

    def extendProbs(self, weights):
        # weights should be ... x NUM_JOINTS x 1
        assert weights.shape[-1] == 1
        return torch.cat(
            (
                weights,
                weights[..., [6], :] * weights[..., [7], :],
                weights[..., [0], :] * weights[..., [3], :],
            ),
            -2,
        )

    def centralizePose(self, poses):
        # center origin in the middle of hips, and standard deviation for each pose is 1
        # return poses - poses[...,[19],:]
        # try origin point
        return poses - poses[..., [self.root.idx], :]

    def transformPose(self, poses):
        # poses is ... x NUM_POINTS x 2
        # mean = poses.mean(-2)[...,None,:] # mean over x and y
        # dist = 1.0 / torch.sqrt(torch.sum((poses - mean)**2,-1)).mean(-1)[...,None,None]
        # poses_new = poses * dist - mean * dist
        # poses_new = poses_new - poses_new[...,[19],:]
        if poses.shape[-2] == self.num_nodes:
            poses_new = self.centralizePose(poses)
        elif poses.shape[-2] == self.num_non_virtual_nodes:
            poses_new = self.centralizePose(self.extendPose(poses))
        else:
            assert False
        return poses_new / torch.std(poses_new, axis=[-2, -1])[..., None, None]

    def getJointWeight(self):
        weights = torch.ones(self.num_nodes, dtype=self.dtype)
        weights[[0, 3]] *= 5  # weight shoulder
        weights[[2, 5]] *= 5  # weight wrists
        weights[19] *= 3  # weight center of a hip
        head_pts = [i for i in range(8, 19, 1)]
        weights[head_pts] /= len(head_pts)  # decrease weight of head points
        return weights

    def getAngularWeights(self):
        weights = torch.ones(len(self.angles_constraints), dtype=self.dtype)
        weights[self.root_angles_idxs] *= 10
        return weights

    def getBody(self, pose):
        return pose

    def colors(self):
        colors = np.array([[0, 0, 255]]).repeat(self.num_nodes, 0)
        colors[[3, 4, 5, 7, 9, 10, 11, 15, 17]] = np.array([255, 0, 255])
        return colors

    def colorsEdges(self):
        colors = np.array([[100, 100, 0]]).repeat(len(self.getConnections()), 0)
        colors[[3, 4, 7, 9, 10, 11, 12]] = np.array([100, 0, 100])
        return colors

    def getWeightsFor2D(self):
        return torch.ones(self.num_nodes)

    def normalizeMLP(self, poses_in):
        if poses_in.shape[-2] == self.num_non_virtual_nodes:
            poses = self.centralizePose(self.extendPose(poses_in))
        else:
            poses = self.centralizePose(poses_in)
        return poses / (1e-10 + poses.abs()[..., 19, 1][..., None, None])


class BodyMediaPipeSkeletonForSignLanguageSpine(
    BodyMediaPipeSkeletonForSignLanguageNew
):
    def __init__(
        self,
        device,
        dtype=torch.float32,
        offsets_dict=None,
        proportions=None,
        offsets_constraints=None,
        angles_constraints=None,
        REMOVE_SCALE=False,
    ):
        super(BodyMediaPipeSkeletonForSignLanguageSpine, self).__init__(
            device, dtype, None, None, None, None, False, init=False
        )
        self.offsets_dict = {
            "elbow_y": [0.31, [(1, 1), (4, 1)]]
        }  # elbow-shoulder should be more fixed / constant and visible during the sequence than neck - hips
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "shoulder_x",
                "nodes": [3, 0],
                "min": 3.6923e-01,
                "max": 4.9955e-01,
                "signs": [1, -1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "wrist_y",
                "nodes": [2, 5],
                "min": 4.8334e-01,
                "max": 6.5394e-01,
                "signs": [1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "nose_y",
                "nodes": [8],
                "min": 4.6283e-01,
                "max": 6.2617e-01,
                "signs": [-1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "hip_x",
                "nodes": [6, 7],
                "min": 3.1431e-01,
                "max": 4.2525e-01,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "spine_y",
                "nodes": [19, 21],
                "min": 6.0538e-01,
                "max": 8.1904e-01,
                "signs": [1, 1],
            }
        )

        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "ear_x",
                "nodes": [16, 15],
                "min": 1.5104e-01,
                "max": 2.0434e-01,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "ear_y",
                "nodes": [16, 15],
                "min": 1.3126e-03,
                "max": 1.7758e-03,
                "signs": [1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "ear_z",
                "nodes": [16, 15],
                "min": 1.8669e-01,
                "max": 2.5258e-01,
                "signs": [1, 1],
            }
        )

        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "mouth_x",
                "nodes": [18, 17],
                "min": 4.9957e-02,
                "max": 6.7589e-02,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "mouth_y",
                "nodes": [18, 17],
                "min": 6.1739e-02,
                "max": 8.3529e-02,
                "signs": [1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "mouth_z",
                "nodes": [18, 17],
                "min": 2.3333e-04,
                "max": 3.1567e-04,
                "signs": [1, 1],
            }
        )

        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "eye_inner_x",
                "nodes": [14, 11, 9, 12],
                "min": 3.1348e-02,
                "max": 4.2412e-02,
                "signs": [-1, 1, -1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "eye_x",
                "nodes": [13, 10],
                "min": 8.0045e-02,
                "max": 1.0830e-01,
                "signs": [-1, 1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "eye_y",
                "nodes": [13, 10],
                "min": 7.4891e-02,
                "max": 1.0132e-01,
                "signs": [-1, -1],
            }
        )
        self.proportions.append(
            {
                "ref": "elbow_y",
                "name": "eye_z",
                "nodes": [13, 10],
                "min": 7.2010e-02,
                "max": 9.7426e-02,
                "signs": [1, 1],
            }
        )

        self.offsets_constraints = [[1.0, 1.0]] if REMOVE_SCALE else [[0.10, 0.5]]

        if offsets_dict is not None:
            self.offsets_dict = copy.deepcopy(offsets_dict)
        if proportions is not None:
            self.proportions = copy.deepcopy(proportions)
        if offsets_constraints is not None:
            self.offsets_constraints = copy.deepcopy(offsets_constraints)

        self.scale_constraint = copy.deepcopy(self.offsets_constraints)

        # new:
        shoulder_shoulder_z = [-50, 45]
        elbow_joint_y = [-90, 45]
        shoulder_y = [-40, 60]

        chest_rot = [-40, 25]

        elbow_joint_x = [-180, 80]
        elbow_joint_z = [-30, 160]
        deg90_joint = [-90, 90]
        hip_x = [-60, 60]
        hip_y = [-45, 45]
        hip_z = [-20, 20]
        # shoulder_joint_x = shoulder_joint_y = shoulder_joint_z = deg90_joint = elbow_joint = shoulder_shoulder_z = hip_hip_z = hip_z = hip_y = hip_x = free_joint
        full_rot = [True, True, True]
        no_rot = [False, False, False]
        ankle_elbow_rot = [False, True, False]
        wrist_right = Joint(
            2,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_joint),
            name="wrist r",
        )
        wrist_left = Joint(
            5,
            [],
            ankle_elbow_rot,
            True,
            Rx=-np.flip(Human36Skeleton.elbow_joint),
            name="wrist l",
        )

        eye_right_inner_left = Joint(12, [], no_rot, True, name="eye_right_inner_left")
        eye_right_inner_right = Joint(
            14, [], no_rot, True, name="eye_right_inner_right"
        )
        eye_right = Joint(
            13,
            [eye_right_inner_left, eye_right_inner_right],
            no_rot,
            True,
            name="eye_right",
        )
        ear_right = Joint(16, [], no_rot, True, name="ear_right")
        eye_left_inner_left = Joint(9, [], no_rot, True, name="eye_left_inner_left")
        eye_left_inner_right = Joint(11, [], no_rot, True, name="eye_left_inner_right")
        eye_left = Joint(
            10,
            [eye_left_inner_left, eye_left_inner_right],
            no_rot,
            True,
            name="eye_left",
        )
        ear_left = Joint(15, [], no_rot, True, name="ear_left")
        mouth_right = Joint(18, [], no_rot, True, name="mouth_right")
        mouth_left = Joint(17, [], no_rot, True, name="mouth_left")
        hip_left = Joint(
            7, [], no_rot, True, name="hip_left"
        )  # Z -left-right X - bottom-up, Y is around
        hip_right = Joint(
            6, [], no_rot, True, name="hip_right"
        )  # Z -left-right X - bottom-up, Y is around
        nose = Joint(
            8,
            [mouth_left, mouth_right, ear_left, ear_right, eye_left, eye_right],
            full_rot,
            True,
            Rx=np.array(deg90_joint) + np.array([20, 20]),
            Ry=deg90_joint,
            Rz=np.array(deg90_joint),
            name="nose",
        )

        elbow_right = Joint(
            1,
            [wrist_right],
            full_rot,
            True,
            Rx=elbow_joint_x,
            Ry=elbow_joint_y,
            Rz=elbow_joint_z,
            name="elbow_right",
        )  # Z-left-right, X - bottom-up, Y-around
        elbow_left = Joint(
            4,
            [wrist_left],
            full_rot,
            True,
            Rx=elbow_joint_x,
            Ry=-np.flip(elbow_joint_y),
            Rz=-np.flip(elbow_joint_z),
            name="elbow_left",
        )
        shoulder_left = Joint(
            3,
            [elbow_left],
            [True, False, True],
            True,
            Rz=-np.flip(shoulder_shoulder_z),
            Ry=-np.flip(shoulder_y),
            name="shoulder_left",
        )
        shoulder_right = Joint(
            0,
            [elbow_right],
            [True, False, True],
            True,
            Rz=shoulder_shoulder_z,
            Ry=shoulder_y,
            name="shoulder_right",
        )

        # hip_center = Joint(19, [hip_left, hip_right], full_rot, True, Rx=hip_x, Ry=hip_y, Rz=hip_z)
        # chest = Joint(21, [hip_center], ankle_elbow_rot, True, Rx=chest_rot, Ry=chest_rot, Rz=chest_rot)

        hip_center = Joint(
            19,
            [hip_left, hip_right],
            ankle_elbow_rot,
            True,
            Rx=chest_rot,
            Ry=chest_rot,
            Rz=chest_rot,
            name="hip_center",
        )
        chest = Joint(
            21, [hip_center], full_rot, True, Rx=hip_x, Ry=hip_y, Rz=hip_z, name="chest"
        )

        self.root = Joint(
            20,
            [shoulder_right, shoulder_left, nose, chest],
            full_rot,
            False,
            Rx=[-25, 25],
            Ry=[-135, 135],
            Rz=[-25, 25],
            name="root",
        )  # full rot for training mlp

        if angles_constraints is not None:
            setAnglesConstraints(self.root, angles_constraints)

        self.roots = [self.root]
        self.num_nodes = 22
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.skeletons = [self]
        self.subsample_points = np.ones((self.num_nodes), dtype=bool)
        self.subsample_points[[19, 20, 21]] = False
        self.num_virtual_nodes = 3
        self.root_angles_idxs = list(self.node_angle_indexing[self.root.idx].values())
        self.num_non_virtual_nodes = self.num_nodes - self.num_virtual_nodes

    def getEdges(self):
        return [
            (0, 1),
            (0, 20),
            (1, 2),
            (20, 8),
            (6, 7),
            (20, 21),
            (8, 15, 0),
            (8, 15, 1),
            (8, 15, 2),
            (8, 18, 0),
            (8, 18, 1),
            (8, 18, 2),
            (13, 14),
            (8, 10, 0),
            (8, 10, 1),
            (8, 10, 2),
        ]

    def getName(self):
        return "body_mediapipe_spine"

    def getConnectionsVirtual(self):
        connections = self.getConnections()
        connections.remove((0, 3))
        connections.remove((6, 7))
        connections.remove((0, 6))
        connections.remove((7, 3))
        connections.append((19, 21))
        connections.append((20, 21))
        connections.append((6, 19))
        connections.append((19, 7))
        connections.append((0, 20))
        connections.append((3, 20))
        return connections

    def extendPose(self, poses):
        if poses.shape[-2] == self.num_non_virtual_nodes:
            poses_ = torch.cat(
                (
                    poses,
                    0.5 * (poses[..., [6], :] + poses[..., [7], :]),
                    0.5 * (poses[..., [0], :] + poses[..., [3], :]),
                ),
                -2,
            )
            return torch.cat(
                (poses_, 0.5 * (poses_[..., [19], :] + poses_[..., [20], :])), -2
            )
        return poses

    def extendProbs(self, weights):
        # weights should be ... x NUM_JOINTS x 1
        assert weights.shape[-1] == 1
        weights_ = torch.cat(
            (
                weights,
                weights[..., [6], :] * weights[..., [7], :],
                weights[..., [0], :] * weights[..., [3], :],
            ),
            -2,
        )
        return torch.cat(
            (weights_, weights_[..., [19], :] * weights_[..., [20], :]), -2
        )

    def getJointWeight(self):
        weights = torch.ones(self.num_nodes, dtype=self.dtype)
        weights[[0, 3]] *= 5  # weight shoulder
        weights[[2, 5]] *= 5  # weight wrists
        weights[19] *= 3  # weight center of a hip
        head_pts = [i for i in range(8, 19, 1)]
        weights[head_pts] /= len(head_pts)  # decrease weight of head points
        return weights


class HumanSkeleton(Skeleton):
    def __init__(
        self,
        device,
        name: str,
        is_joint: bool,
        skeleton_body=None,
        skeleton_hand=None,
        enforce_hands_dependence=False,
    ):
        super().__init__(device)
        self.name = name
        self.sk_part = SKELETON_PART.FULL
        self.skeleton_hand = (
            HandSkeletonNew(device, enforce_wrist_constraints=enforce_hands_dependence)
            if skeleton_hand is None
            else skeleton_hand
        )
        if skeleton_body is None:
            self.skeleton_hand = (
                HandSkeletonNew(
                    device, enforce_wrist_constraints=enforce_hands_dependence
                )
                if skeleton_hand is None
                else skeleton_hand
            )
            if name == "mediapipe_new":
                # from media_pipe.skeleton_mediapipe import (
                # 	BodyMediaPipeSkeletonForSignLanguageNew,
                # )

                self.skeleton_body = BodyMediaPipeSkeletonForSignLanguageNew(device)
                self.num_virtual_nodes = self.skeleton_body.num_virtual_nodes
                # self.offsets_constraints = self.skeleton_body.offsets_constraints.tolist() + self.skeleton_hand.offsets_constraints.tolist()
            elif name == "mediapipe_spine":
                self.skeleton_body = BodyMediaPipeSkeletonForSignLanguageSpine(device)
                self.num_virtual_nodes = self.skeleton_body.num_virtual_nodes
            else:
                assert False
        else:
            self.skeleton_body = skeleton_body
        self.roots = copy.deepcopy(self.skeleton_body.roots)
        hand_roots = copy.deepcopy(self.skeleton_hand.roots)
        self.enforce_hands_dependence = enforce_hands_dependence
        if is_joint:
            for i in range(len(hand_roots)):
                hand_roots[i].dependent_ori = True
        nodes = hand_roots
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                node.idx += self.skeleton_body.num_nodes
                new_nodes += node.children
            nodes = new_nodes
        nodes = self.roots
        while len(nodes) > 0:
            new_nodes = []
            for node in nodes:
                if name == "openpose":
                    if node.idx == 4:
                        node.children.append(hand_roots[0])
                    if node.idx == 7:
                        node.children.append(hand_roots[1])
                elif (
                    name == "mediapipe"
                    or name == "mediapipe_virtual"
                    or name == "mediapipe_new"
                    or name == "mediapipe_spine"
                ):
                    if node.idx == 2:
                        node.children.append(hand_roots[0])
                    if node.idx == 5:
                        node.children.append(hand_roots[1])
                elif name == "panoptic":
                    if node.idx == 11:
                        node.children.append(hand_roots[0])
                    if node.idx == 5:
                        node.children.append(hand_roots[1])
                else:
                    assert False
                new_nodes += node.children
            nodes = new_nodes

        offsets_dict_hand = self.skeleton_hand.offsets_dict.copy()
        for k in offsets_dict_hand.keys():
            offsets_dict_hand[k] = [
                offsets_dict_hand[k][0],
                [
                    (v[0] + self.skeleton_body.num_nodes, v[1])
                    for v in offsets_dict_hand[k][1]
                ],
            ]

        if hasattr(self.skeleton_body, "proportions"):
            self.proportions = copy.deepcopy(self.skeleton_body.proportions)
        if hasattr(self.skeleton_hand, "proportions"):
            hand_proportions = copy.deepcopy(self.skeleton_hand.proportions)
            self.proportions = (
                [] if not hasattr(self, "proportions") else self.proportions
            )
            for hp in hand_proportions:
                for k in range(len(hp["nodes"])):
                    hp["nodes"][k] += self.skeleton_body.num_nodes
                self.proportions.append(hp)
        self.num_body_pts, self.num_hand_pts = (
            self.skeleton_body.num_nodes,
            self.skeleton_hand.num_hand_pts,
        )
        self.num_body_angles, self.num_hand_angles = (
            self.skeleton_body.getNumberOfAngles(),
            self.skeleton_hand.getNumberOfAngles(),
        )
        self.offsets_dict = {
            **self.skeleton_body.offsets_dict.copy(),
            **offsets_dict_hand,
        }
        if hasattr(self.skeleton_body, "scale_constraint") and hasattr(
            self.skeleton_hand, "scale_constraint"
        ):
            self.offsets_constraints = (
                self.skeleton_body.scale_constraint
                + self.skeleton_hand.scale_constraint
            )
        self.num_nodes = self.skeleton_body.num_nodes + self.skeleton_hand.num_nodes
        self.setOffsets(self.roots, self.num_nodes, self.offsets_dict)
        self.skeletons = (
            [self] if is_joint else [self.skeleton_body, self.skeleton_hand]
        )
        self.is_joint = is_joint

    # angles_tensor_idxs must be ordered!!!!!!!!!!
    def getBodyAngles(self, angles):
        if angles.shape[-1] == len(self.angles_tensor_idxs):
            return angles[..., : len(self.skeleton_body.angles_tensor_idxs)]
        else:
            assert False

    def getHandAngles(self, angles):
        if angles.shape[-1] == len(self.angles_tensor_idxs):
            return angles[..., len(self.skeleton_body.angles_tensor_idxs) :]
        else:
            assert False

    def getRightHandAngles(self, angles):
        if angles.shape[-1] == len(self.angles_tensor_idxs):
            return angles[
                ...,
                len(self.skeleton_body.angles_tensor_idxs) : len(
                    self.skeleton_body.angles_tensor_idxs
                )
                + len(self.skeleton_hand.angles_tensor_idxs) // 2,
            ]
        else:
            assert False

    def getBodyOrder(self):
        return [12, 14, 16, 11, 13, 15, 24, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    def getConnections_(self, with_virtual):
        connections_hand = self.skeleton_hand.getConnections()
        connections_body = self.skeleton_body.getConnections()
        num_pts_body = (
            self.skeleton_body.num_nodes
            if with_virtual
            else self.skeleton_body.num_nodes - self.skeleton_body.num_virtual_nodes
        )
        return connections_body + [
            (num_pts_body + x, num_pts_body + y) for (x, y) in connections_hand
        ]

    def getConnections(self):
        return self.getConnections_(False)

    def getConnectionsVirtual(self):
        return self.getConnections_(True)

    def getFaceConnections(self):
        face_connections = []
        if self.name == "openpose":
            for i in range(16):
                face_connections.append((i, i + 1))
            for i in range(17, 21, 1):
                face_connections.append((i, i + 1))
            for i in range(22, 26, 1):
                face_connections.append((i, i + 1))
            for i in range(27, 30, 1):
                face_connections.append((i, i + 1))
            for i in range(31, 35, 1):
                face_connections.append((i, i + 1))
            for i in range(36, 41, 1):
                face_connections.append((i, i + 1))
            face_connections.append((41, 36))
            for i in range(42, 47, 1):
                face_connections.append((i, i + 1))
            face_connections.append((47, 42))
            for i in range(48, 59, 1):
                face_connections.append((i, i + 1))
            face_connections.append((59, 48))
            for i in range(60, 67, 1):
                face_connections.append((i, i + 1))
            face_connections.append((67, 60))
            face_connections += [(48, 60), (54, 64)]
            face_connections += [(37, 68), (68, 38), (43, 69), (69, 44)]
        return face_connections

    def getConnectionsWithFace(self):
        connections = self.getConnections()
        face_connections = self.getFaceConnections()
        num_pose_pts = self.skeleton_body.num_nodes + self.skeleton_hand.num_nodes
        return connections + [
            (num_pose_pts + x, num_pose_pts + y) for (x, y) in face_connections
        ]

    def getName(self):
        return self.name

    def centralizePose(self, poses):
        assert (
            poses.shape[-2] == self.num_nodes
            or poses.shape[-2] == self.num_nodes - self.num_virtual_nodes
        )
        return self.skeleton_body.centralizePose(poses)

    def transformPose(self, poses):
        if poses.shape[-2] == self.num_nodes:
            poses_new = self.centralizePose(poses)
        elif poses.shape[-2] + self.num_virtual_nodes == self.num_nodes:
            poses_new = self.centralizePose(self.extendPose(poses))
        else:
            assert False
        return poses_new / torch.std(poses_new, axis=[-2, -1])[..., None, None]

    def extendPose(self, poses):
        return torch.cat(
            (
                self.skeleton_body.extendPose(
                    poses[
                        ...,
                        : self.num_body_pts - self.skeleton_body.num_virtual_nodes,
                        :,
                    ]
                ),
                poses[
                    ..., self.num_body_pts - self.skeleton_body.num_virtual_nodes :, :
                ],
            ),
            -2,
        )

    def subSamplePose(self, pose):
        return torch.cat(
            (
                self.skeleton_body.subSamplePose(pose[..., : self.num_body_pts, :]),
                self.skeleton_hand.subSamplePose(pose[..., self.num_body_pts :, :]),
            ),
            -2,
        )

    def colors(self):
        return np.concatenate(
            (
                self.skeleton_body.colors(),
                self.skeleton_hand.colorsRight(),
                self.skeleton_hand.colorsLeft(),
            )
        )

    def colorsEdges(self):
        return np.concatenate(
            (
                self.skeleton_body.colorsEdges(),
                self.skeleton_hand.colorsRightEdges(),
                self.skeleton_hand.colorsLeftEdges(),
            )
        )

    def concatePoses(self, poses):
        num_body_pts, num_hand_pts = (
            self.skeleton_body.num_nodes - self.skeleton_body.num_virtual_nodes,
            self.num_hand_pts,
        )
        if self.getName() == "openpose":
            idx_right_wrist, idx_left_wrist = 4, 7
        elif (
            self.getName() == "mediapipe"
            or self.getName() == "mediapipe_virtual"
            or self.getName() == "mediapipe_new"
            or self.getName() == "mediapipe_spine"
        ):
            idx_right_wrist, idx_left_wrist = 2, 5
        elif self.getName() == "panoptic":
            idx_right_wrist, idx_left_wrist = 11, 5
        else:
            assert False

        poses[..., num_body_pts : num_body_pts + num_hand_pts, :] -= (
            poses[..., [num_body_pts], :] - poses[..., [idx_right_wrist], :]
        )
        poses[..., num_body_pts + num_hand_pts :, :] -= (
            poses[..., [num_body_pts + num_hand_pts], :]
            - poses[..., [idx_left_wrist], :]
        )
        return poses

    def getBody(self, poses):
        if poses.shape[-2] == self.num_nodes:
            return poses[..., : self.num_body_pts, :]
        elif poses.shape[-2] == self.num_nodes - self.num_virtual_nodes:
            return poses[..., : self.num_body_pts - self.num_virtual_nodes, :]
        assert False

    def getHands(self, poses):
        if poses.shape[-2] == self.num_nodes:
            return poses[..., self.num_body_pts :, :]
        elif poses.shape[-2] == self.num_nodes - self.num_virtual_nodes:
            return poses[..., self.num_body_pts - self.num_virtual_nodes :, :]
        assert False

    def getBodyOffsets(self, offsets):
        return offsets[..., : self.skeleton_body.offsets_constraints.shape[0]]

    def getHandOffsets(self, offsets):
        return offsets[..., self.skeleton_body.offsets_constraints.shape[0] :]

    def getWeightsFor2D(self):
        # seems like uniform weights works the best for HRNet detector
        weights = torch.ones(
            self.skeleton_body.num_nodes + self.skeleton_hand.num_nodes
        )
        weights[self.skeleton_body.num_nodes :] *= 1.0
        return weights

    def extendProbs(self, probs):
        return torch.cat(
            (
                self.skeleton_body.extendProbs(self.getBody(probs)),
                self.skeleton_hand.extendProbs(self.getHands(probs)),
            ),
            -2,
        )

    """
    def getLeftHandAngles(self, angles):
        if angles.shape[-1] == len(self.angles_tensor_idxs):
            return angles[
                ...,
                len(self.skeleton_body.angles_tensor_idxs)
                + len(self.skeleton_hand.angles_tensor_idxs) // 2 :,
            ]
        else:
            assert False
    """

    def getLeftHandAngles(self, angles, flip=False):
        if angles.shape[-1] == len(self.angles_tensor_idxs):
            if flip:
                angles_ = angles[
                    ...,
                    len(self.skeleton_body.angles_tensor_idxs)
                    + len(self.skeleton_hand.angles_tensor_idxs) // 2 :,
                ].clone()
                angles_[..., self.skeleton_hand.flip_hand_angles_idxs] *= -1.0
                return angles_
            else:
                return angles[
                    ...,
                    len(self.skeleton_body.angles_tensor_idxs)
                    + len(self.skeleton_hand.angles_tensor_idxs) // 2 :,
                ]
        else:
            assert False

    def normalizeMLP(self, poses):
        return self.skeleton_body.normalizeMLP(
            torch.cat(
                (
                    self.skeleton_body.extendPose(self.getBody(poses)),
                    self.getHands(poses),
                ),
                -2,
            )
        )
