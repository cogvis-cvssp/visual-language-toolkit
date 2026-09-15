import numpy as np
import torch
import torch.nn as nn
from scipy.signal import savgol_filter

from .flame import FLAME, vertices2landmarks
from .flame.lbs import blend_shapes, find_dynamic_lmk_idx_and_bcoords, lbs, vertices2joints
from .mano import MANO
from .smplx import SMPLX
from .utils import rotation_converter as converter
from .utils.converter import axis_angles_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d


class EHM(nn.Module):
    def __init__(
        self,
        flame_assets_dir,
        smplx_assets_dir,
        mano_assets_dir,
        shared_assets_dir=None,
        n_shape=300,
        n_exp=50,
        with_texture=False,
        check_pose=True,
        use_pca=False,
        num_pca_comps=10,
        flat_hand_mean=False,
        hand_mod="smplx",
    ):
        super().__init__()

        self.smplx = SMPLX(
            smplx_assets_dir,
            flame_assets_dir=flame_assets_dir,
            shared_assets_dir=shared_assets_dir,
            n_shape=n_shape,
            n_exp=n_exp,
            check_pose=check_pose,
            with_texture=with_texture,
        )
        self.flame = FLAME(
            flame_assets_dir=flame_assets_dir,
            shared_assets_dir=shared_assets_dir,
            n_shape=n_shape,
            n_exp=n_exp,
            with_texture=with_texture,
        )
        self.mano = MANO(
            mano_assets_dir,
            use_pca=use_pca,
            num_pca_comps=num_pca_comps,
            flat_hand_mean=flat_hand_mean,
        )

        self.hand_mode = hand_mod

        v_template, v_head_template = self.smplx.v_template.clone(), self.flame.v_template.clone()
        tbody_joints = vertices2joints(self.smplx.J_regressor, v_template[None])
        flame_joints = vertices2joints(self.flame.J_regressor, v_head_template[None])
        v_template[self.smplx.smplx2flame_ind] = (
            v_head_template
            - flame_joints[0, 3:5].mean(dim=0, keepdim=True)
            + tbody_joints[0, 23:25].mean(dim=0, keepdim=True)
        )
        self.register_buffer("v_template", v_template)

        left_hand_center = self.v_template[self.smplx.smplx2mano_ind["left_hand"], :].mean(0)
        right_hand_center = self.v_template[self.smplx.smplx2mano_ind["right_hand"], :].mean(0)
        self.register_buffer("left_hand_center", left_hand_center)
        self.register_buffer("right_hand_center", right_hand_center)

    def forward(
        self,
        body_param_dict: dict,
        flame_param_dict: dict = None,
        mano_param_dict: dict = None,
        zero_expression=False,
        zero_jaw=False,
        zero_shape=False,
        proj_type="persp",
        pose_type="rotmat",
    ):

        # flame head model
        if flame_param_dict is not None:
            eye_pose_params = flame_param_dict["eye_pose_params"]
            shape_params = flame_param_dict["shape_params"]
            expression_params = flame_param_dict["expression_params"]
            global_pose_params = flame_param_dict.get("pose_params", None)
            jaw_params = flame_param_dict.get("jaw_params", None)
            eyelid_params = flame_param_dict.get("eyelid_params", None)
            head_scale = body_param_dict.get("head_scale", None)

            batch_size = shape_params.shape[0]

            if shape_params.shape[1] < self.flame.n_shape:
                shape_params = torch.cat(
                    [
                        shape_params,
                        torch.zeros(
                            shape_params.shape[0], self.flame.n_shape - shape_params.shape[1]
                        ).to(shape_params.device),
                    ],
                    dim=1,
                )

            if zero_expression:
                expression_params = torch.zeros_like(expression_params).to(shape_params.device)
            if zero_jaw:
                jaw_params = torch.zeros_like(jaw_params).to(shape_params.device)
            if zero_shape:
                shape_params = torch.zeros_like(shape_params).to(shape_params.device)

            neck_pose_params = self.flame.neck_pose.expand(batch_size, -1)

            global_pose_params = torch.zeros_like(global_pose_params).to(shape_params.device)
            neck_pose_params = torch.zeros_like(neck_pose_params).to(shape_params.device)

            betas = torch.cat([shape_params, expression_params], dim=1)
            full_pose = torch.cat(
                [global_pose_params, neck_pose_params, jaw_params, eye_pose_params], dim=1
            )

            template_vertices = self.flame.v_template.unsqueeze(0).expand(batch_size, -1, -1)

            head_vertices, head_joints = lbs(
                betas,
                full_pose,
                template_vertices,
                self.flame.shapedirs,
                self.flame.posedirs,
                self.flame.J_regressor,
                self.flame.parents,
                self.flame.lbs_weights,
                dtype=self.flame.dtype,
            )

            if eyelid_params is not None:
                head_vertices = (
                    head_vertices
                    + self.flame.r_eyelid.expand(batch_size, -1, -1) * eyelid_params[:, 1:2, None]
                )
                head_vertices = (
                    head_vertices
                    + self.flame.l_eyelid.expand(batch_size, -1, -1) * eyelid_params[:, 0:1, None]
                )
            if head_scale is not None:
                head_vertices = head_vertices * head_scale[:, None]
        else:
            head_vertices = None

        # mano hand replacement — only when hand_mode == 'mano'
        left_hand_vertices = right_hand_vertices = None
        left_hand_joints = right_hand_joints = None
        if self.hand_mode == "mano" and mano_param_dict is not None:
            left_hand_scale = body_param_dict.get("left_hand_scale", None)  # (B,)
            left_hand_pos_offset = body_param_dict.get("left_hand_pos_offset", None)  # (B, 3)
            right_hand_scale = body_param_dict.get("right_hand_scale", None)  # (B,)
            right_hand_pos_offset = body_param_dict.get("right_hand_pos_offset", None)  # (B, 3)

            for side, scale, pos_offset in (
                ("left_hand", left_hand_scale, left_hand_pos_offset),
                ("right_hand", right_hand_scale, right_hand_pos_offset),
            ):
                if side not in mano_param_dict:
                    continue
                hand_dict = mano_param_dict[side]
                h_pose = hand_dict.get("hand_pose", self.mano.hand_pose)

                b, n = h_pose.shape[:2]
                if h_pose.shape[-2] == 3 and h_pose.shape[-1] == 3:
                    h_pose = converter.batch_matrix2axis(h_pose.flatten(0, 1)).reshape(b, n, 3)

                # zero global orient — placement is done via template vertex substitution
                g_orient = torch.zeros(b, 1, 3, device=h_pose.device, dtype=h_pose.dtype)
                full_h_pose = torch.cat([g_orient, h_pose], dim=1)

                h_betas = torch.zeros(b, 10, device=h_pose.device, dtype=h_pose.dtype)

                h_verts, h_joints = lbs(
                    h_betas,
                    full_h_pose,
                    self.mano.v_template,
                    self.mano.shapedirs,
                    self.mano.posedirs,
                    self.mano.J_regressor,
                    self.mano.parents,
                    self.mano.lbs_weights,
                )

                if scale is not None:
                    h_verts = h_verts * scale[:, None, None]
                if pos_offset is not None:
                    h_verts = h_verts + pos_offset[:, None, :]

                if side == "left_hand":
                    left_hand_vertices = h_verts
                    left_hand_joints = h_joints
                else:
                    right_hand_vertices = h_verts
                    right_hand_joints = h_joints

        # body parameters — named to match generation.py / h5 key conventions
        betas = body_param_dict.get("shape")
        exp = body_param_dict.get("exp", None)
        global_orient = body_param_dict.get("global_pose", None)
        body_pose = body_param_dict.get("body_pose", None)
        jaw_pose = body_param_dict.get("jaw_pose", None)
        left_hand_pose = body_param_dict.get("left_hand_pose", None)
        right_hand_pose = body_param_dict.get("right_hand_pose", None)
        joints_offset = body_param_dict.get("joints_offset", None)
        batch_size = betas.shape[0]

        if exp is None:
            exp = self.smplx.expression_params.expand(batch_size, -1)
        if global_orient is None:
            global_orient = torch.zeros((batch_size, 1, 3)).to(betas.device)
        if jaw_pose is None:
            jaw_pose = torch.zeros((batch_size, 1, 3)).to(betas.device)
        if body_pose is None:
            body_pose = torch.zeros((batch_size, 21, 3)).to(betas.device)
        if len(global_orient.shape) == 2:
            global_orient = global_orient.unsqueeze(1)
        if len(jaw_pose.shape) == 2:
            jaw_pose = jaw_pose.unsqueeze(1)

        # Remap independent hand wrist orientations (WiLoR/HaMeR global_orient) into body_pose
        # so the LBS wrist joints align with the hand detector's world-space wrist frame.
        if mano_param_dict is not None:
            rh_orient = mano_param_dict.get("right_hand", {}).get("global_orient", None)
            lh_orient = mano_param_dict.get("left_hand", {}).get("global_orient", None)
            if rh_orient is not None and lh_orient is not None:
                # De-mirror left hand: WiLoR/HaMeR left hand is reflected through the YZ plane
                # (X-axis negated).  R' = M R M where M = diag(-1,1,1), so R'[i,j] = m[i]*m[j]*R[i,j].
                _m = torch.tensor([-1.0, 1.0, 1.0], device=lh_orient.device, dtype=lh_orient.dtype)
                lh_orient = lh_orient * (
                    _m.unsqueeze(-1) * _m.unsqueeze(-2)
                )  # (B, 3, 3) de-mirrored

                body_pose_rotmat = axis_angles_to_matrix(body_pose)  # (B, 21, 3, 3)
                go_rotmat = axis_angles_to_matrix(global_orient).squeeze(1)  # (B, 3, 3)
                body_pose_rotmat = remapIndependentHandToBody(
                    rh_orient,
                    lh_orient,
                    body_pose_rotmat,
                    go_rotmat,
                    hands_format="rot",
                    body_format="rot",
                    filter_wrist=True,
                    fps=30,
                )
                body_pose = matrix_to_axis_angle(body_pose_rotmat)  # (B, 21, 3)

        # Always zero jaw and eye for SMPLX body LBS.
        # In 'mano' mode also zero hand poses — MANO vertices replace them in the template,
        # so non-zero hand poses here would double-deform.
        # In 'smplx' mode keep the hand poses from body_param_dict so SMPLX LBS uses them.
        jaw_pose = torch.zeros((batch_size, 1, 3), device=betas.device)
        eye_pose = torch.zeros((batch_size, 2, 3), device=betas.device)
        if self.hand_mode == "mano":
            left_hand_pose = torch.zeros((batch_size, 15, 3), device=betas.device)
            right_hand_pose = torch.zeros((batch_size, 15, 3), device=betas.device)
        else:
            if left_hand_pose is None:
                left_hand_pose = torch.zeros((batch_size, 15, 3), device=betas.device)
            elif left_hand_pose.dim() == 4:  # (B, 15, 3, 3) rot-mat → axis-angle
                left_hand_pose = converter.batch_matrix2axis(left_hand_pose.flatten(0, 1)).reshape(
                    batch_size, 15, 3
                )
            if right_hand_pose is None:
                right_hand_pose = torch.zeros((batch_size, 15, 3), device=betas.device)
            elif right_hand_pose.dim() == 4:  # (B, 15, 3, 3) rot-mat → axis-angle
                right_hand_pose = converter.batch_matrix2axis(
                    right_hand_pose.flatten(0, 1)
                ).reshape(batch_size, 15, 3)

        if betas.shape[-1] < self.smplx.n_shape:
            t_betas = torch.cat(
                [
                    betas,
                    torch.zeros(betas.shape[0], self.smplx.n_shape - betas.shape[1]).to(
                        betas.device
                    ),
                ],
                dim=1,
            )
        else:
            t_betas = betas[:, : self.smplx.n_shape]

        shape_components = torch.cat([t_betas, exp], dim=1)
        full_pose = torch.cat(
            [global_orient, body_pose, jaw_pose, eye_pose, left_hand_pose, right_hand_pose], dim=1
        )

        template_vertices = self.smplx.v_template.unsqueeze(0).expand(batch_size, -1, -1)

        new_template_vertices = template_vertices + blend_shapes(
            shape_components, self.smplx.shapedirs
        )
        tbody_joints = vertices2joints(self.smplx.J_regressor, new_template_vertices)
        if joints_offset is not None:
            tbody_joints = tbody_joints + joints_offset

        if not hasattr(self, "head_index"):
            self.head_index = np.unique(self.flame.head_index)
        if head_vertices is not None:
            selected_head = new_template_vertices[:, self.smplx.smplx2flame_ind]
            selected_head[:, self.head_index] = (
                head_vertices[:, self.head_index]
                - head_joints[:, 3:5].mean(dim=1, keepdim=True)
                + tbody_joints[:, 23:25].mean(dim=1, keepdim=True)
            )
            new_template_vertices[:, self.smplx.smplx2flame_ind] = selected_head

        if self.hand_mode == "mano":
            if left_hand_vertices is not None:
                # centre at MANO wrist, flip X so right-hand mesh fits left slot
                t_ver = left_hand_vertices - left_hand_joints[:, 0:1, :]
                t_ver[..., 0] = -t_ver[..., 0]
                new_template_vertices[:, self.smplx.smplx2mano_ind["left_hand"]] = (
                    t_ver + tbody_joints[:, 20:21, :]
                )
            if right_hand_vertices is not None:
                new_template_vertices[:, self.smplx.smplx2mano_ind["right_hand"]] = (
                    right_hand_vertices - right_hand_joints[:, 0:1, :] + tbody_joints[:, 21:22, :]
                )

        vertices, joints = lbs(
            torch.zeros_like(shape_components),
            full_pose,
            new_template_vertices,
            self.smplx.shapedirs,
            self.smplx.posedirs,
            self.smplx.J_regressor,
            self.smplx.parents,
            self.smplx.lbs_weights,
            joints_offset=joints_offset,
            dtype=self.smplx.dtype,
        )

        head_vert = vertices[:, self.smplx.smplx2flame_ind]
        ret_dict = {}
        landmarksmp = vertices2landmarks(
            head_vert,
            self.smplx.flame_faces_tensor,
            self.smplx.mp_lmk_faces_idx.repeat(vertices.shape[0], 1),
            self.smplx.mp_lmk_bary_coords.repeat(vertices.shape[0], 1, 1),
        )
        ret_dict["face_lmk_mp"] = landmarksmp
        if self.smplx.using_lmk203:
            landmarks203 = vertices2landmarks(
                head_vert,
                self.smplx.flame_faces_tensor,
                self.smplx.lmk_203_faces_idx.repeat(vertices.shape[0], 1),
                self.smplx.lmk_203_bary_coords.repeat(vertices.shape[0], 1, 1),
            )
            ret_dict["face_lmk_203"] = landmarks203

        lmk_faces_idx = self.smplx.lmk_faces_idx.unsqueeze(dim=0).expand(batch_size, -1)
        lmk_bary_coords = self.smplx.lmk_bary_coords.unsqueeze(dim=0).expand(batch_size, -1, -1)
        dyn_lmk_faces_idx, dyn_lmk_bary_coords = find_dynamic_lmk_idx_and_bcoords(
            vertices,
            full_pose,
            self.smplx.dynamic_lmk_faces_idx,
            self.smplx.dynamic_lmk_bary_coords,
            self.smplx.head_kin_chain,
        )
        lmk_faces_idx = torch.cat([lmk_faces_idx, dyn_lmk_faces_idx], 1)
        lmk_bary_coords = torch.cat([lmk_bary_coords, dyn_lmk_bary_coords], 1)
        landmarks = vertices2landmarks(
            vertices, self.smplx.faces_tensor, lmk_faces_idx, lmk_bary_coords
        )

        final_joint_set = [joints, landmarks]
        if hasattr(self.smplx, "extra_joint_selector"):
            extra_joints = self.smplx.extra_joint_selector(vertices, self.smplx.faces_tensor)
            final_joint_set.append(extra_joints)
        joints = torch.cat(final_joint_set, dim=1)
        if self.smplx.use_joint_regressor:
            reg_joints = torch.einsum("ji,bik->bjk", self.smplx.extra_joint_regressor, vertices)
            joints[:, self.smplx.source_idxs.long()] = (
                joints[:, self.smplx.source_idxs.long()].detach() * 0.0
                + reg_joints[:, self.smplx.target_idxs.long()] * 1.0
            )

        landmarks = torch.cat([landmarks[:, -17:], landmarks[:, :-17]], dim=1)

        prediction = {
            "vertices": vertices,
            "face_kpt": landmarks,
            "joints": joints,
            "head_vertices": vertices[:, self.smplx.smplx2flame_ind][:, self.head_index],
            "head_ref_joint": joints[:, 23:25].mean(dim=1, keepdim=True),
            "left_hand_vertices": vertices[:, self.smplx.smplx2mano_ind["left_hand"]],
            "left_hand_ref_joint": joints[:, 20:21, :],
            "right_hand_vertices": vertices[:, self.smplx.smplx2mano_ind["right_hand"]],
            "right_hand_ref_joint": joints[:, 21:22, :],
        }

        ret_dict.update(prediction)
        return ret_dict

    @property
    def faces(self) -> np.ndarray:
        """Body mesh faces as a numpy int32 array (F, 3)."""
        return self.smplx.faces_tensor.cpu().numpy().astype(np.int32)

    def transform_points3d(self, points3d, M):
        R3d = torch.zeros_like(M)
        R3d[:, :2, :2] = M[:, :2, :2]
        scale = (M[:, 0, 0] ** 2 + M[:, 0, 1] ** 2) ** 0.5
        R3d[:, 2, 2] = scale
        trans = torch.zeros_like(M)[:, 0]
        trans[:, :2] = M[:, :2, 2]
        trans = trans.unsqueeze(1)
        return torch.bmm(points3d, R3d.mT) + trans


def remapIndependentHandToBody(
    right_hand_orient,
    left_hand_orient,
    body_pose,
    global_orient,
    hands_format,
    body_format,
    conv="ZYX",
    filter_wrist=False,
    fps=30,
):
    """
    Given hand poses extracted separately (e.g., HaMeR/WiLor) this code remaps their more accurate hand orientation to the body pose.
    Args:
        right_hand_orient/left_hand_orient of WiLor/HaMeR
        body_pose of NLF
        global_orient of NLF
    """
    assert hands_format in ["rot", "euler"]
    assert body_format in ["rot", "euler", "axis"]
    assert len(right_hand_orient) == len(left_hand_orient) == len(body_pose) == len(global_orient)

    if body_format == "euler":
        assert body_pose.ndim == 2
        assert global_orient.ndim == 2
        body_pose_mat = pytorch3d.transforms.euler_angles_to_matrix(
            body_pose.reshape(-1, 21, 3), conv
        )
        global_orient_mat = pytorch3d.transforms.euler_angles_to_matrix(global_orient, conv)
    elif body_format == "axis":
        assert body_pose.ndim == 2
        assert global_orient.ndim == 2
        body_pose_mat = axis_angles_to_matrix(body_pose.reshape(-1, 21, 3))
        global_orient_mat = axis_angles_to_matrix(global_orient)
    elif body_format == "rot":
        assert body_pose.ndim == 4  # B x 21 x 3 x 3
        assert global_orient.ndim == 3  # B x 3 x 3
        body_pose_mat = body_pose
        global_orient_mat = global_orient
    else:
        raise NotImplementedError

    # kinematic chain from global to wrist: global -> root -> whole body (2) -> upper spine (5) -> upper upper spine (8) -> right/left shoulder (12/13) -> right/left upper arm (15/16) -> right/left elbow (17/18)
    R_global_wrist_l = (
        global_orient_mat
        @ body_pose_mat[:, 2]
        @ body_pose_mat[:, 5]
        @ body_pose_mat[:, 8]
        @ body_pose_mat[:, 12]
        @ body_pose_mat[:, 15]
        @ body_pose_mat[:, 17]
    )
    R_global_wrist_r = (
        global_orient_mat
        @ body_pose_mat[:, 2]
        @ body_pose_mat[:, 5]
        @ body_pose_mat[:, 8]
        @ body_pose_mat[:, 13]
        @ body_pose_mat[:, 16]
        @ body_pose_mat[:, 18]
    )

    if hands_format == "euler":
        assert right_hand_orient.ndim == 2
        assert left_hand_orient.ndim == 2
        right_hand_orient_mat = pytorch3d.transforms.euler_angles_to_matrix(right_hand_orient, conv)
        left_hand_orient_mat = pytorch3d.transforms.euler_angles_to_matrix(left_hand_orient, conv)
    elif hands_format == "rot":
        right_hand_orient = right_hand_orient.reshape(-1, 3, 3)
        left_hand_orient = left_hand_orient.reshape(-1, 3, 3)
        assert right_hand_orient.ndim == 3
        assert left_hand_orient.ndim == 3
        right_hand_orient_mat = right_hand_orient
        left_hand_orient_mat = left_hand_orient
    else:
        raise NotImplementedError

    body_wrist_r = R_global_wrist_r.transpose(-1, -2) @ right_hand_orient_mat
    body_wrist_l = R_global_wrist_l.transpose(-1, -2) @ left_hand_orient_mat
    if filter_wrist:
        body_wrist_r = filterWrist(body_wrist_r, fps=fps)
        body_wrist_l = filterWrist(body_wrist_l, fps=fps)

    body_pose = body_pose.clone()
    if body_format == "euler":
        body_pose[..., 19 * 3 : 19 * 3 + 3] = pytorch3d.transforms.matrix_to_euler_angles(
            body_wrist_l, conv
        )  # left hand
        body_pose[..., 20 * 3 : 20 * 3 + 3] = pytorch3d.transforms.matrix_to_euler_angles(
            body_wrist_r, conv
        )  # right hand
    elif body_format == "rot":
        body_pose[..., 19, :, :] = body_wrist_l
        body_pose[..., 20, :, :] = body_wrist_r

    return body_pose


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
    if adaptive_winsize % 2 == 0:
        adaptive_winsize += 1  # keep it odd

    if B <= adaptive_winsize:
        return wrist_angles

    rot_6d = matrix_to_rotation_6d(wrist_angles).cpu().numpy()

    smoothed_6d = np.zeros_like(rot_6d)

    # Filter each of the 6 dimensions independently over time
    for i in range(6):
        smoothed_6d[:, i] = savgol_filter(
            rot_6d[:, i], window_length=adaptive_winsize, polyorder=polyorder
        )

    smoothed_6d_tensor = torch.from_numpy(smoothed_6d).to(wrist_angles.device)

    # --- Restore Orthogonality (Gram-Schmidt) ---
    a1, a2 = smoothed_6d_tensor[..., :3], smoothed_6d_tensor[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)

    smoothed_mats = torch.stack((b1, b2, b3), dim=-2)  # (B, 3, 3)
    assert (
        smoothed_mats.shape == wrist_angles.shape
    ), "Output shape mismatch after smoothing and re-orthogonalization"
    return smoothed_mats
