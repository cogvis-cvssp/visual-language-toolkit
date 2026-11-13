import torch
import smplx
import numpy as np
import time

from .drawer import getEdgesPairs, plotMesh, plotPoses
from .vision3d import projectP
from .losses import SegmentTriangleMeshIntersectionLossDualHands, getLossFnc, compute_pearson_depth_loss
from .temporal_losses import getAccelerationStats, getVelocityStats, getJerkStats
from .bspline_kernel import NeuralSplineFilterDecoder
from .smpl_fx.body_models import SMPLFX
from .maths_utils import avgL2distance, euler_to_6d_pytorch3d
from .utils import PrintColors, createChunkedTemporalIndices, getTemporalIndicesBasedKeys, matrix_to_euler_angles, euler_angles_to_matrix, calculateInitialLogits
from .utils_smplx import getContactWeights, Contacts, getModelOut
from .face_mesh_correspondence import buildFaceMeshEmbedding, evaluateFaceMeshLandmarks


def is_shape(x):
    return x == 'shape' or x == 'betas'

class SMPLXWrapper():
    def __init__(self, NUM_POSES, is_smplfx, smplx_kwargs, smplx_params_init, smplx_cp_params_init, chunk_size, optimize_shape, optimize_hands, optimize_smplx_rt, are_control_points, device, GLOBAL_ORIENT_ZERO_X, GLOBAL_ORIENT_FIX_Z, right_hand_constraints, left_hand_constraints, body_zero_angles_idxs, LRs, USE_SIGMOID_ACTIVATION, spacing, apply_constraints_before_decode, OPTIMIZE_FLAME_SHAPE, body_constraints, is_single_smplx_rt, OPTIMIZE_FACES, IS_BODY_POSE_6D, OPTIMIZE_BODY_POSE, J_REGRESSOR_FROZEN_JOINTS=(), J_REGRESSOR_CONSTRAIN_DEPTH=False, GLOBAL_ORIENT_PIN=None):
        self.are_control_points = are_control_points
        self.USE_SIGMOID_ACTIVATION = USE_SIGMOID_ACTIVATION
        if USE_SIGMOID_ACTIVATION:
            print(PrintColors.WARNING + "Using Sigmoid Activation for constraints enforcement seems worse than clamping!" + PrintColors.ENDC)

        self.device = device
        if is_smplfx:
            self.model = SMPLFX(**smplx_kwargs).to(device)
        else:
            self.model = smplx.create(**smplx_kwargs).to(device)
        for param in self.model.parameters():
            param.requires_grad = False

        self.LRs = LRs
        self.is_single_smplx_rt = is_single_smplx_rt
        self.smplx_params = {}
        self.OPTIM_J_REGRESSOR = LRs.get('J_regressor', 0) > 0
        J_regressor_copy = self.model.J_regressor.detach().clone().to(device)
        J_regressor_bool = J_regressor_copy > 0
        self.J_regressor_zero_mask = J_regressor_bool.type(torch.float32)
        if 'J_regressor' in smplx_params_init:
            J_regressor_init = smplx_params_init['J_regressor']
        elif self.OPTIM_J_REGRESSOR:
            J_regressor_init = J_regressor_copy
        else:
            J_regressor_init = None
        if J_regressor_init is None:
            self.J_regressor_log = None
        else:
            self.J_regressor_log = torch.log(J_regressor_init.detach().clone().to(device) + 1e-9).clone().requires_grad_(self.OPTIM_J_REGRESSOR)

        # ── Rows of J_regressor that must stay at their original values ──────────────
        # Optimising the regressor genuinely fixes the COCO-vs-SMPL-X shoulder mismatch:
        # measured on ASL Citizen at lr 1e-2 the projected shoulder width went from 13.2%
        # narrower than the detections to 8.5%, and R shoulder / R wrist error fell 21.6->17.1
        # and 35.9->32.7 px. But it also moved the HEAD joint 2.75 cm -- by far the largest
        # displacement of any joint that matters -- which dragged the whole face and cost 16%
        # on face2d while nearly tripling self-penetration. Freezing the head/face chain keeps
        # the body and hand gains without those costs. Pass [] to optimise every row.
        self.J_regressor_frozen_mask = None
        if self.J_regressor_log is not None and J_REGRESSOR_FROZEN_JOINTS:
            frozen = torch.as_tensor(list(J_REGRESSOR_FROZEN_JOINTS), dtype=torch.long)
            n_joints = J_regressor_copy.shape[0]
            assert int(frozen.max()) < n_joints, (
                f"frozen joint index {int(frozen.max())} >= {n_joints} joints")
            mask = torch.zeros(n_joints, dtype=torch.bool, device=device)
            mask[frozen.to(device)] = True
            self.J_regressor_frozen_mask = mask[:, None]                  # (J, 1), broadcasts
            self.J_regressor_frozen_values = J_regressor_copy.clone()
            if self.OPTIM_J_REGRESSOR:
                print(f"J_regressor: freezing {len(frozen)} rows {sorted(J_REGRESSOR_FROZEN_JOINTS)} "
                      f"(head/face chain), optimising the other {n_joints - len(frozen)}")

        # ── Depth-constrained regressor updates (monocular) ─────────────────────────
        # Measured on a single view: 89% of the joint displacement the regressor optimisation
        # produces is along the camera axis (L collar 97%, mean 89%), because 2D reprojection
        # cannot see motion along the viewing ray. That motion is nearly free to the 2D loss
        # but changes 3D hand-to-body proximity, which is why self-penetration rose.
        #
        # The regressor weights are scalars, not per-axis, so there is no z column to mask.
        # What CAN be masked is the effect: with W = softmax(L) and vertex depths z, the
        # joint's own depth is p_z = sum_k W_k z_k, and
        #     d p_z / d L_k = W_k (z_k - p_z)
        # so projecting the gradient onto the null space of that vector removes exactly the
        # depth component of the update and leaves the in-plane part untouched. The widening
        # that fixes the shoulder mismatch is in-plane, so it survives.
        #
        # 'Depth' here is the canonical anterior-posterior body axis, which coincides with the
        # camera axis for a camera-facing subject (the signing case, where GLOBAL_ORIENT is
        # pinned). It is NOT the right axis for a freely rotating subject -- hence the multi-view
        # path, where depth is genuinely observed, leaves this off.
        self.J_REGRESSOR_CONSTRAIN_DEPTH = J_REGRESSOR_CONSTRAIN_DEPTH and self.OPTIM_J_REGRESSOR
        if self.J_REGRESSOR_CONSTRAIN_DEPTH:
            v_rest = self.model.v_template.detach()
            self._jr_depth_coord = v_rest[:, 2].clone()                   # (V,)
            print("J_regressor: updates projected to the image plane "
                  "(depth component removed; monocular 2D cannot constrain it)")

        self.constraints = {'eyelid_params': torch.tensor([[0.0, 1.0], [0.0, 1.0]], device=device)}
        if right_hand_constraints is not None:
            assert right_hand_constraints.shape == (15*3, 2)
            self.constraints['right_hand_pose'] = right_hand_constraints.to(device)
        if left_hand_constraints is not None:
            assert left_hand_constraints.shape == (15*3, 2)
            self.constraints['left_hand_pose'] = left_hand_constraints.to(device)
        if GLOBAL_ORIENT_ZERO_X or GLOBAL_ORIENT_FIX_Z:
            # Degenerate intervals: a pinned axis is held exactly, it is not merely regularised.
            # GLOBAL_ORIENT_PIN overrides the canonical upright values, which assume a standing
            # subject square to the camera; a seated one has a pelvis pitched tens of degrees back,
            # and nothing else in the objective can recover that -- the 2D keypoints stop at the
            # shoulders, so the root's pitch is all but unobservable. Pinning it at the body-model
            # initialisation's own value keeps that estimate exactly, with no weight to tune.
            pin = None if GLOBAL_ORIENT_PIN is None else torch.as_tensor(GLOBAL_ORIENT_PIN, dtype=torch.float32, device=device).flatten()
            assert pin is None or pin.numel() == 3, f"GLOBAL_ORIENT_PIN must hold 3 euler angles, got {tuple(pin.shape)}"
            self.constraints['global_orient'] = torch.tensor([[-np.pi, np.pi], [-np.pi, np.pi], [-np.pi, np.pi]], device=device)
            if GLOBAL_ORIENT_ZERO_X:
                self.constraints['global_orient'][0,:] = 0.0 if pin is None else pin[0]
            if GLOBAL_ORIENT_FIX_Z:
                self.constraints['global_orient'][2,:] = np.pi if pin is None else pin[2]
        self.body_zero_angles_idxs = body_zero_angles_idxs
        if body_zero_angles_idxs is not None:
            if body_constraints is not None:
                assert body_constraints.shape == (21*3, 2)
                self.constraints['body_pose'] = body_constraints.to(device)
            else:
                self.constraints['body_pose'] = torch.tensor([[-np.pi, np.pi]], device=device).repeat(21*3,1)
            for idx in body_zero_angles_idxs:
                self.constraints['body_pose'][idx*3:idx*3+3,:] = 0.0

        self.constraints_diff = {k: v[:,1] - v[:,0] for k,v in self.constraints.items()}

        params_dim = {'transl': 3, 'global_orient': 3, 'body_pose': 21*3, 'left_hand_pose': 15*3, 'right_hand_pose': 15*3, 'jaw_pose': 3, 'expression': smplx_kwargs.get('num_expression_coeffs', 10), 'eyelid_params': 2, 'betas': smplx_kwargs.get('num_betas', 10)}
        params_optim = {'transl': optimize_smplx_rt, 'global_orient': optimize_smplx_rt, 'body_pose': OPTIMIZE_BODY_POSE, 'left_hand_pose': optimize_hands, 'right_hand_pose': optimize_hands, 'jaw_pose': OPTIMIZE_FACES, 'expression': OPTIMIZE_FACES, 'eyelid_params': OPTIMIZE_FACES, 'betas': optimize_shape}
        self.is_single = lambda x : is_shape(x) or (x == 'transl' and is_single_smplx_rt) or (x == 'global_orient' and is_single_smplx_rt)
        get_poses = lambda x : 1 if self.is_single(x) else NUM_POSES
        
        if LRs.get('expression', 1.0) == 0.0 and OPTIMIZE_FACES:
            print(PrintColors.WARNING + "Expression may change under Control Points configuration despite 0.0 learning rate! " + PrintColors.ENDC)
        if LRs.get('jaw_pose', 1.0) == 0.0 and OPTIMIZE_FACES:
            print(PrintColors.WARNING + "Jaw pose may change under Control Points configuration despite 0.0 learning rate! " + PrintColors.ENDC)
        if LRs.get('eyelid_params', 1.0) == 0.0 and OPTIMIZE_FACES:
            print(PrintColors.WARNING + "Eyelid params may change under Control Points configuration despite 0.0 learning rate! " + PrintColors.ENDC)

        if is_smplfx:
            params_dim['shape'] = self.model.FLAME.betas.shape[-1]
            params_optim['shape'] = OPTIMIZE_FLAME_SHAPE

        ### tmp ###
        # smplx_params_init_copy = {k: v.detach().clone() for k,v in smplx_params_init.items()}
        # with torch.no_grad(): init_poses = getModelOut(self.model, smplx_params_init_copy, BS=512, with_vertices=True)
        ###########

        for key in params_dim.keys():
            if key in smplx_params_init:
                if self.is_single(key):
                    self.smplx_params[key] = smplx_params_init[key].to(device).clone().detach().median(dim=0).values[None].requires_grad_(params_optim[key])
                else:
                    init_val = smplx_params_init[key].to(device).clone().detach()
                    # A per-frame parameter can legitimately arrive with a single row: 'transl' and
                    # 'global_orient' are produced collapsed by any stage that ran with
                    # is_single_smplx_rt=True. Optimising them per-frame afterwards (e.g. under
                    # --full_body) then built a B-spline over NUM_POSES frames on a length-1
                    # signal, and the decoder's knot sampling indexed past the end -- surfacing as
                    # an opaque device-side "index out of bounds" assert far from the cause.
                    # Broadcasting to the sequence length is the intended meaning of a single row.
                    if init_val.shape[0] == 1 and NUM_POSES > 1:
                        print(f"Broadcasting single-frame init for per-frame param '{key}' to {NUM_POSES} frames.")
                        init_val = init_val.expand(NUM_POSES, -1).contiguous()
                    assert init_val.shape[0] == NUM_POSES, (
                        f"per-frame SMPL-X param '{key}' has {init_val.shape[0]} frames but the "
                        f"sequence has {NUM_POSES}; a spline built over this would sample out of range")
                    self.smplx_params[key] = init_val.requires_grad_(params_optim[key])
                assert self.smplx_params[key].ndim == 2
            else:
                self.smplx_params[key] = torch.zeros((get_poses(key), params_dim[key]), device=device, requires_grad=params_optim[key])
            # print('smplx params', key, self.smplx_params[key].shape, 'optim:', params_optim[key])
            assert self.smplx_params[key].isnan().any() == False, f'SMPLX param {key} has NaNs!'
            assert self.smplx_params[key].isinf().any() == False, f'SMPLX param {key} has Infs!'

        self.IS_BODY_POSE_6D = IS_BODY_POSE_6D
        if IS_BODY_POSE_6D:
            if not are_control_points:
                print(PrintColors.WARNING + "Using 6D representation is optimal for control points! " + PrintColors.ENDC)
            params_dim['body_pose'] = 21*6
            assert body_constraints is None
            self.constraints.pop('body_pose', None)
            if self.smplx_params['body_pose'].shape[1] == 21*3:
                self.smplx_params['body_pose'] = euler_to_6d_pytorch3d(self.smplx_params['body_pose'])
            else:
                print('Body pose is already in 6D representation.')
            assert self.smplx_params['body_pose'].isnan().any() == False, f'SMPLX param body_pose has NaNs after 6D conversion!'
            assert self.smplx_params['body_pose'].isinf().any() == False, f'SMPLX param body_pose has Infs after 6D conversion!'
        else:
            if are_control_points and OPTIMIZE_BODY_POSE:
                print(PrintColors.WARNING + "For control points it is better to use 6D representation!" + PrintColors.ENDC)

        with torch.no_grad():
            self.smplx_params['global_orient'][:,2] = np.pi

        self.params_optim = params_optim
        self.optimized_params = {}
        if are_control_points:
            for key in self.smplx_params.keys():
                if (not self.is_single(key)) and params_optim[key]:
                    self.smplx_params[key] = self.smplx_params[key].detach().requires_grad_(False)
                    self.optimized_params[key] = NeuralSplineFilterDecoder(NUM_POSES, params_dim[key], chunk_size, spacing=spacing, constraints=self.constraints.get(key, None) if self.USE_SIGMOID_ACTIVATION else None, init_cp_params=smplx_cp_params_init.get(key, None), init_params=self.smplx_params[key], apply_constraints_before_decode=apply_constraints_before_decode).to(device)
                    self.num_chunks = self.optimized_params[key].num_chunks
                    self.knots_per_chunk = self.optimized_params[key].knots_per_chunk
                    self.total_knots = self.optimized_params[key].total_knots

                    if key in self.constraints and (not self.USE_SIGMOID_ACTIVATION):
                        for chunk_idx in range(self.num_chunks):
                            with torch.no_grad():
                                self.optimized_params[key].chunks[chunk_idx].clamp_(min=self.constraints[key][:,0][None,:,None], max=self.constraints[key][:,1][None,:,None])
                                assert not torch.isnan(self.optimized_params[key].chunks[chunk_idx]).any(), f'NaNs in optimized param {key} chunk {chunk_idx} after clamping!'
                                assert not torch.isinf(self.optimized_params[key].chunks[chunk_idx]).any(), f'Infs in optimized param {key} chunk {chunk_idx} after clamping!'

                    for chunk_idx in range(self.num_chunks):
                        with torch.no_grad():
                            test_decoded, _ = self.optimized_params[key](chunk_idx, get_loss=False)
                            assert not torch.isnan(test_decoded).any(), f'NaNs in optimized param {key} chunk {chunk_idx} test_decoded!'
                            assert not torch.isinf(test_decoded).any(), f'Infs in optimized param {key} chunk {chunk_idx} test_decoded!'
                            assert len(test_decoded) > 0, f'Empty test_decoded in optimized param {key} chunk {chunk_idx}!'

                        # if self.num_chunks == 1:
                        if False:
                            smplx_params_init_copy_copy = {k: v.detach().clone() for k,v in smplx_params_init_copy.items()}
                            smplx_params_init_copy_copy[key] = test_decoded
                            with torch.no_grad():
                                test_cp_output = getModelOut(self.model, smplx_params_init_copy_copy, BS=512, with_vertices=True)
                                errors = torch.linalg.norm(test_cp_output['joints'] - init_poses['joints'], dim=-1).mean(dim=-1)
                                print('max error for key', key, 'is', errors.max().item(), 'mean is', errors.mean().item(), 'median is', errors.median().item(), '0.95q', errors.quantile(0.95).item(), '0.99q', errors.quantile(0.99).item(), 'for chunk', chunk_idx)

                                # from drawer import plotPoses
                                # for idx in np.linspace(0, NUM_POSES-1, min(5, NUM_POSES), dtype=int):
                                #     plotPoses([init_poses['joints'][idx], test_cp_output['joints'][idx]], legend=['init', 'after decoder'], show=False)
                                # import matplotlib.pyplot as plt
                                # plt.show()

                    optimizer = torch.optim.Adam(self.optimized_params[key].parameters(), lr=3e-3)
                    min_lr = 1e-5
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=1, min_lr=min_lr)
                    start_time = time.time()
                    for it in range(1000):
                        loss_avg = 0.0
                        for chunk_idx in range(self.num_chunks):
                            optimizer.zero_grad()
                            test_decoded, _ = self.optimized_params[key](chunk_idx, get_loss=False)
                            loss = (test_decoded - self.smplx_params[key][chunk_idx*self.knots_per_chunk*spacing:(chunk_idx+1)*self.knots_per_chunk*spacing]).abs().mean()
                            loss.backward()
                            optimizer.step()
                            loss_avg += loss.item()
                        scheduler.step(loss_avg / self.num_chunks)
                        # if it % 50 == 0:
                        #     print('iter', it, 'loss', loss_avg / self.num_chunks, 'lr', optimizer.param_groups[0]['lr'], key)
                        if optimizer.param_groups[0]['lr'] <= min_lr:
                            # print('Early stopping at iter', it, 'due to reaching min lr')
                            break

                    # print('Time for optimization: ', time.time() - start_time)

                    # import pdb; pdb.set_trace() 
                    # diff_init = torch.linalg.norm(test_decoded - self.smplx_params[key][chunk_idx*self.knots_per_chunk*spacing:(chunk_idx+1)*self.knots_per_chunk*spacing], dim=-1)
                    # print('diff mean', diff_init.mean().item(), 'max', diff_init.max().item(), 'median', diff_init.median().item(), 'for key', key, 'chunk', chunk_idx)
        else:
            self.num_chunks = (NUM_POSES + chunk_size - 1) // chunk_size
            for key in self.smplx_params.keys():
                if (not self.is_single(key)) and params_optim[key]:
                    self.smplx_params[key] = self.smplx_params[key].detach().requires_grad_(False)
                    if key in self.constraints and self.USE_SIGMOID_ACTIVATION:
                        self.smplx_params[key] = calculateInitialLogits(self.smplx_params[key].clone(), self.constraints[key])
                        assert not torch.isnan(self.smplx_params[key]).any()
                        assert not torch.isinf(self.smplx_params[key]).any()
                    self.optimized_params[key] = torch.chunk(self.smplx_params[key].clone(), self.num_chunks, dim=0)
                    self.optimized_params[key] = [p.requires_grad_(True) for p in self.optimized_params[key]]

        for key in self.optimized_params.keys():
            # print('POP parameter', key)
            self.smplx_params.pop(key, None)
        
        for key in self.smplx_params.keys():
            if not self.is_single(key):
                self.smplx_params[key] = chunkTensor(self.smplx_params[key], are_control_points, self.num_chunks, self.knots_per_chunk if are_control_points else None, spacing)

        ### test ###
        if False:
        # if True:
            with torch.no_grad():
                test_params, _ = self.getSMPLXParams(chunk_idx=-1, get_loss=False)
                test_params.pop('global_orient', None)
                test_params.pop('transl', None)
                for key in self.optimized_params.keys():
                    smplx_params_init_copy_copy = {k: v.detach().clone() for k,v in smplx_params_init_copy.items()}
                    smplx_params_init_copy_copy[key] = test_params[key]
                    test_output = getModelOut(self.model, smplx_params_init_copy_copy, BS=512, with_vertices=True)
                    errors = torch.linalg.norm(test_output['joints'] - tmp_poses['joints'], dim=-1).mean(dim=-1)
                    print('max error for key', key, 'is', errors.max().item(), 'mean is', errors.mean().item(), 'median is', errors.median().item(), '0.95q', errors.quantile(0.95).item(), '0.99q', errors.quantile(0.99).item())
                    diff_vel = torch.linalg.norm(test_output['joints'][1:] - test_output['joints'][:-1], dim=-1).mean(-1)
                    diff_vel_tmp = torch.linalg.norm(tmp_poses['joints'][1:] - tmp_poses['joints'][:-1], dim=-1).mean(-1)
                    print('max velocity error for key', key, 'is', diff_vel.max().item(), 'mean is', diff_vel.mean().item(), 'median is', diff_vel.median().item(), '0.95q', diff_vel.quantile(0.95).item(), '0.99q', diff_vel.quantile(0.99).item())
                    print('orig max velocity error for key', key, 'is', diff_vel_tmp.max().item(), 'mean is', diff_vel_tmp.mean().item(), 'median is', diff_vel_tmp.median().item(), '0.95q', diff_vel_tmp.quantile(0.95).item(), '0.99q', diff_vel_tmp.quantile(0.99).item())

                    sorted_errors, sorted_idxs = torch.sort(errors, dim=0, descending=True)
                    from drawer import plotPoses
                    import pdb; pdb.set_trace()
                    idx = 3209
                    # # plotPoses([tmp_poses['joints'][idx], test_output['joints'][idx]], legend=['init', 'after decoder'], show=False)
                    plotPoses(test_output['joints'][idx-3:idx+3],  show=False)
                    plotPoses(tmp_poses['joints'][idx-3:idx+3],  show=True)
            # import pdb; pdb.set_trace()
        ############
    def constraints_activation(self, x, param_key):
        if (param_key not in self.constraints) or (not self.USE_SIGMOID_ACTIVATION) or (not self.params_optim[param_key]):
            return x
        return torch.sigmoid(x) * self.constraints_diff[param_key] + self.constraints[param_key][:,0]

    def activateJRegressor(self):
        act = torch.nn.functional.softmax(self.J_regressor_log * self.J_regressor_zero_mask + (1 - self.J_regressor_zero_mask) * (-1e9), dim=-1)
        if self.J_regressor_frozen_mask is not None:
            # torch.where against a constant also kills the gradient on those rows, so the
            # frozen joints are exactly the stock SMPL-X regressor, not merely initialised to it.
            act = torch.where(self.J_regressor_frozen_mask, self.J_regressor_frozen_values, act)
        return act

    def getOptimizableParamsList(self):
        params_list = []
        if self.OPTIM_J_REGRESSOR:
            # print(f"Optimizing J_regressor with lr {self.LRs['J_regressor']} device {self.J_regressor_log.device}")
            params_list.append({'params': self.J_regressor_log, 'lr': self.LRs['J_regressor'], 'name': 'J_regressor_log'})
        for key in self.smplx_params.keys():
            if self.params_optim[key]:
                # print(f"Optimizing SMPLX param: {key} with lr {self.LRs.get(key, self.LRs['lr'])} device {self.smplx_params[key].device}")
                params_list.append({'params': self.smplx_params[key], 'lr': self.LRs.get(key, self.LRs['lr']), 'name': key})
        for key in self.optimized_params.keys():
            if isinstance(self.optimized_params[key], NeuralSplineFilterDecoder):
                # print(f"Optimizing SMPLX control points param: {key} with lr {self.LRs.get(key, self.LRs['lr'])} device {self.optimized_params[key].chunks[0].device}")
                params_list.append({'params': self.optimized_params[key].parameters(), 'lr': self.LRs.get(key, self.LRs['lr']), 'name': key})
            else:
                # print(f"Optimizing SMPLX chunked param: {key} with lr {self.LRs.get(key, self.LRs['lr'])} device {self.optimized_params[key][0].device}")
                params_list.append({'params': self.optimized_params[key], 'lr': self.LRs.get(key, self.LRs['lr']), 'name': key})
        return params_list

    def apply_constraints(self, chunk_idx):
        if not self.USE_SIGMOID_ACTIVATION:
            with torch.no_grad():
                for key in self.constraints.keys():
                    if key in self.optimized_params.keys():
                        if self.are_control_points:
                            # chunks are (1, D, C) and constraints are (D), so unsqueeze accordingly to 1 x D x 1
                            self.optimized_params[key].chunks[chunk_idx].clamp_(min=self.constraints[key][:,0][None,:,None], max=self.constraints[key][:,1][None,:,None])
                            if chunk_idx-1 >= 0:
                                self.optimized_params[key].chunks[chunk_idx-1].clamp_(min=self.constraints[key][:,0][None,:,None], max=self.constraints[key][:,1][None,:,None])
                            if chunk_idx+1 < self.num_chunks:
                                self.optimized_params[key].chunks[chunk_idx+1].clamp_(min=self.constraints[key][:,0][None,:,None], max=self.constraints[key][:,1][None,:,None])
                        else:
                            self.optimized_params[key][chunk_idx].clamp_(min=self.constraints[key][:,0][None], max=self.constraints[key][:,1][None])
                    else:
                        if key in self.smplx_params.keys() and self.params_optim[key]:
                            self.smplx_params[key].clamp_(min=self.constraints[key][:,0][None], max=self.constraints[key][:,1][None])
                if self.IS_BODY_POSE_6D and self.body_zero_angles_idxs is not None and self.params_optim['body_pose']:
                    if self.are_control_points:
                        reshaped = self.optimized_params['body_pose'].chunks[chunk_idx].reshape(1, 21, 6, -1)
                        reshaped[:, self.body_zero_angles_idxs] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=self.device)[None,None,:,None]
                        if chunk_idx-1 >= 0:
                            reshaped1 = self.optimized_params['body_pose'].chunks[chunk_idx-1].reshape(1, 21, 6, -1)
                            reshaped1[:, self.body_zero_angles_idxs] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=self.device)[None,None,:,None]
                        if chunk_idx+1 < self.num_chunks:
                            reshaped2 = self.optimized_params['body_pose'].chunks[chunk_idx+1].reshape(1, 21, 6, -1)
                            reshaped2[:, self.body_zero_angles_idxs] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=self.device)[None,None,:,None]
                    else:
                        reshaped = self.optimized_params['body_pose'][chunk_idx].reshape(-1, 21, 6)
                        reshaped[:, self.body_zero_angles_idxs] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=self.device)[None,None,:]

    def projectJRegressorGradToImagePlane(self):
        """Remove the depth component from the pending J_regressor gradient, in place."""
        if not self.J_REGRESSOR_CONSTRAIN_DEPTH or self.J_regressor_log is None:
            return
        g = self.J_regressor_log.grad
        if g is None:
            return
        with torch.no_grad():
            W = self.activateJRegressor()                        # (J, V), rows sum to 1
            z = self._jr_depth_coord.to(W.device)                # (V,)
            p_z = (W * z[None]).sum(-1, keepdim=True)            # (J, 1) joint depth
            a = W * (z[None] - p_z)                              # (J, V) d p_z / d logit
            denom = (a * a).sum(-1, keepdim=True)
            # A row with no depth sensitivity (denominator ~0) has nothing to project out.
            coeff = torch.where(denom > 1e-20, (g * a).sum(-1, keepdim=True) / denom,
                                torch.zeros_like(denom))
            g.sub_(coeff * a)

    def getParams(self):
        smplx_params = self.getSMPLXParams(chunk_idx=-1, get_loss=False)[0]
        for key in smplx_params.keys():
            smplx_params[key] = smplx_params[key].detach().clone()

        if self.are_control_points:
            optimized_params = {}
            for key in self.optimized_params.keys():
                cp_params = []
                for chunk_idx in range(self.num_chunks):
                    cp_params.append(self.optimized_params[key].chunks[chunk_idx].detach().clone())
                optimized_params[key] = torch.cat(cp_params, dim=-1)
            return smplx_params, optimized_params
        else:
            return smplx_params, {}

    def getSMPLXParams(self, chunk_idx, get_loss=True):
        smplx_params_chunk = {}
        for key in self.smplx_params.keys():
            if self.is_single(key):
                smplx_params_chunk[key] = self.smplx_params[key]
            else:
                if chunk_idx == -1:
                    smplx_params_chunk[key] = torch.cat(self.smplx_params[key], dim=0)
                else:
                    smplx_params_chunk[key] = self.smplx_params[key][chunk_idx]
        if self.J_regressor_log is not None:
            smplx_params_chunk['J_regressor'] = self.activateJRegressor()

        extra_losses = {}
        if chunk_idx == -1:
            assert not get_loss # assume loss is not needed
            params_list = {key: [] for key in self.optimized_params.keys()}
            for c_idx in range(self.num_chunks):
                for key in self.optimized_params.keys():
                    if self.are_control_points:
                        params_list[key].append(self.optimized_params[key](c_idx, get_loss=False)[0])
                    else:
                        params_list[key].append(self.constraints_activation(self.optimized_params[key][c_idx], key))
            for key in params_list.keys():
                smplx_params_chunk[key] = torch.cat(params_list[key])
        else:
            if self.are_control_points:
                for key in self.optimized_params.keys():
                    smplx_params_chunk[key], loss_key = self.optimized_params[key](chunk_idx, get_loss=get_loss)
                    if len(loss_key) > 0 and get_loss:
                        extra_losses[key] = loss_key
            else:
                for key in self.optimized_params.keys():
                    smplx_params_chunk[key] = self.constraints_activation(self.optimized_params[key][chunk_idx], key)

        return smplx_params_chunk, extra_losses

    def __call__(self, chunk_idx, frame_idxs=None):
        """frame_idxs : optional LongTensor selecting which frames of the chunk to actually push
        through SMPL-X. Only the MODEL forward is subset -- the returned smplx_params_chunk stays
        the full chunk, so the parameter-space regularisers (body_angles_reg and its temporal
        orders) still see the whole sequence and keep the un-forwarded frames tied to the source.
        See SMPLXOptimizer's ACTIVE_FRAMES_ONLY for why this is exact for the contact loss."""
        smplx_params_chunk, extra_losses = self.getSMPLXParams(chunk_idx, get_loss=True)
        model_params = smplx_params_chunk
        if frame_idxs is not None:
            chunk_len = smplx_params_chunk['body_pose'].shape[0]
            # Subset only the genuinely per-frame tensors. 'J_regressor' is a model matrix whose
            # leading dim is a joint count, so exclude it explicitly rather than by shape.
            model_params = {k: (v[frame_idxs] if (k != 'J_regressor' and v.shape[0] == chunk_len) else v)
                            for k, v in smplx_params_chunk.items()}
        output = self.model(**model_params)
        return output, extra_losses, smplx_params_chunk


def chunkTensor(tensor, are_control_points, num_chunks, knots_per_chunk, spacing):
    if are_control_points:
        tensor_list = []
        for i in range(num_chunks):
            tensor_list.append(tensor[i*knots_per_chunk*spacing:(i + 1) * knots_per_chunk*spacing])
    else:
        tensor_list = torch.chunk(tensor, num_chunks, dim=0)
    return tensor_list

class SMPLXOptimizer():
    def __init__(self, smplx_kwargs, smplx_params_init, right_hand_constraints, left_hand_constraints, K, RT, mapper, poses_2d=None, poses_2d_weights=None, device='cuda', MAX_ITERS=10000, min_lr=5e-6, chunk_size=100000, loss_fn='huber', optimize_shape=True, optimize_hands=True, optimize_smplx_rt=True, OPTIMIZE_RT=True, OPTIMIZE_RT_FIX_CAM_0=True, MESH_INTERSECTION_LOSS_WEIGHT=0., other_params_init={}, lr=1e-3, SMOOTHNESS_TERMS=[], is_smplfx=True, keys=None, PRINT_EVERY=10, SCHEDULER_PATIENCE=20, GLOBAL_ORIENT_ZERO_X=False, GLOBAL_ORIENT_FIX_Z=True, body_zero_angles_idxs=None, LRs={}, are_control_points=False, REG_NORM_EXPRESSION_W=0.0, BETA_REG_W=1e-3, USE_SIGMOID_ACTIVATION=False, spacing=3, APPLY_SMOOTHNESS_ON_CP=True, apply_constraints_before_decode=False, ANGLES_REG_W=0.0, ANGLES_REG_IDXS=[2, 5, 8, 11, 14, 12, 13], OPTIMIZE_FLAME_SHAPE=True, body_constraints=None, is_single_smplx_rt=False, poses_3d=None, OPTIMIZE_FACES=True, IS_BODY_POSE_6D=False, OPTIMIZE_BODY_POSE=True, depths=None, depths_mask=None, DEPTH_LOSS_WEIGHT=0.0, z_3d=None, Z_3D_LOSS_WEIGHT=0.0, max_dist_contacts=0.075, loss_3d_weight=1.0, poses_3d_original_contacts=None, loss_original_contacts=0.0, body_angles_reg=None, body_angles_reg_weight=0.0, body_angles_reg_weight_first_order=0.0, body_angles_reg_weight_second_order=0.0, body_angles_reg_weight_third_order=0.0, poses_3d_weights=None, MAX_TIME_MINUTES=-1, keypoint_weights=None, MESH_INTERSECTION_EVERY_K=1, MESH_INTERSECTION_WARMUP_ITERS=0, ACTIVE_FRAMES_ONLY=False, ACTIVE_FRAMES_RECHECK_EVERY=10, CONTACT_CROSS_HANDS=False, CONTACT_BODY_JOINTS=False, CONTACT_WEIGHT_DECAY='binary', BODY_ANGLES_REG_JOINT_WEIGHTS=None, CONTACT_GROUP_NORMALISE=False, FULL_BODY=False, face_mesh_2d=None, face_mesh_weights=None, FACE_MESH_LOSS_WEIGHT=0.0, face_mesh_cam_idx=0, face_mesh_embedding_path=None, J_REGRESSOR_FROZEN_JOINTS=(12, 15, 22, 23, 24), J_REGRESSOR_CONSTRAIN_DEPTH=False, GLOBAL_ORIENT_PIN=None):
        """
        K : (C, 3, 3) camera intrinsics
        RT : (C, 3, 4) camera extrinsics
        poses_2d: (N, C, J, 2) 2D keypoints
        poses_2d_weights: (N, C, J, 1) weights for 2D keypoints
        poses_3d: (N, J, 3) 3D keypoints for optional 3D supervision
        depths: (N, C, J) relative depths for 2D keypoints
        """
        self.keypoint_weights = keypoint_weights
        if self.keypoint_weights is not None:
            self.keypoint_weights = self.keypoint_weights.to(device)
        if poses_2d is not None:
            NUM_POSES = poses_2d.shape[0]
        elif poses_3d is not None:
            NUM_POSES = poses_3d.shape[0]
        elif body_angles_reg is not None:
            NUM_POSES = body_angles_reg.shape[0]
        else:
            raise ValueError("Input poses must be provided!")

        self.mapper = mapper
        for triplet in SMOOTHNESS_TERMS:
            assert triplet[1] in ['velocity', 'acceleration', 'jerk']
            assert isinstance(triplet[2], float)

        self.smoothness_losses = {'velocity': getVelocityStats, 'acceleration': getAccelerationStats, 'jerk': getJerkStats}
        if len(SMOOTHNESS_TERMS) == 0:
            print(PrintColors.WARNING + "Smoothness terms are important for SMPLX optimization!" + PrintColors.ENDC)

        if K is not None:
            assert K.ndim == 3 and K.shape[1:] == (3, 3)
            self.K = K
        if RT is not None:
            assert RT.ndim == 3 and RT.shape[1:] == (3, 4)
            self.P = K @ RT

        self.conv = 'XYZ'

        if OPTIMIZE_RT:
            self.r_extrinsics, self.t_extrinsics = matrix_to_euler_angles(RT[...,:3,:3].detach().clone(), self.conv).requires_grad_(True), RT[...,-1].detach().clone().requires_grad_(True)

        self.input_kwargs = {'right_hand_constraints': right_hand_constraints, 'left_hand_constraints': left_hand_constraints, 'device': device, 'MAX_ITERS': MAX_ITERS, 'min_lr': min_lr, 'chunk_size': chunk_size, 'loss_fn': loss_fn, 'optimize_shape': optimize_shape, 'optimize_hands': optimize_hands, 'K': K, 'RT': RT, 'OPTIMIZE_RT': OPTIMIZE_RT, 'MESH_INTERSECTION_LOSS_WEIGHT': MESH_INTERSECTION_LOSS_WEIGHT, 'lr': lr, 'OPTIMIZE_RT_FIX_CAM_0': OPTIMIZE_RT_FIX_CAM_0, 'SMOOTHNESS_TERMS': SMOOTHNESS_TERMS, 'PRINT_EVERY': PRINT_EVERY, 'SCHEDULER_PATIENCE': SCHEDULER_PATIENCE, 'are_control_points': are_control_points, 'NUM_POSES': NUM_POSES, 'is_smplfx': is_smplfx, 'GLOBAL_ORIENT_ZERO_X': GLOBAL_ORIENT_ZERO_X, 'GLOBAL_ORIENT_FIX_Z': GLOBAL_ORIENT_FIX_Z, 'body_zero_angles_idxs': body_zero_angles_idxs, 'REG_NORM_EXPRESSION_W': REG_NORM_EXPRESSION_W, 'BETA_REG_W': BETA_REG_W, 'USE_SIGMOID_ACTIVATION': USE_SIGMOID_ACTIVATION, 'spacing': spacing, 'APPLY_SMOOTHNESS_ON_CP': APPLY_SMOOTHNESS_ON_CP, 'apply_constraints_before_decode': apply_constraints_before_decode, 'ANGLES_REG_W': ANGLES_REG_W, 'ANGLES_REG_IDXS': ANGLES_REG_IDXS, 'smplx_kwargs': smplx_kwargs, 'OPTIMIZE_FLAME_SHAPE': OPTIMIZE_FLAME_SHAPE, 'body_constraints': body_constraints, 'is_single_smplx_rt': is_single_smplx_rt, 'OPTIMIZE_FACES': OPTIMIZE_FACES, 'optimize_smplx_rt': optimize_smplx_rt, 'IS_BODY_POSE_6D': IS_BODY_POSE_6D, 'OPTIMIZE_BODY_POSE': OPTIMIZE_BODY_POSE, 'DEPTH_LOSS_WEIGHT': DEPTH_LOSS_WEIGHT, 'Z_3D_LOSS_WEIGHT': Z_3D_LOSS_WEIGHT, 'max_dist_contacts': max_dist_contacts, 'loss_3d_weight': loss_3d_weight, 'loss_original_contacts': loss_original_contacts, 'body_angles_reg_weight': body_angles_reg_weight, 'body_angles_reg_weight_first_order': body_angles_reg_weight_first_order, 'body_angles_reg_weight_second_order': body_angles_reg_weight_second_order, 'body_angles_reg_weight_third_order': body_angles_reg_weight_third_order, 'MAX_TIME_MINUTES': MAX_TIME_MINUTES, 'MESH_INTERSECTION_EVERY_K': MESH_INTERSECTION_EVERY_K, 'MESH_INTERSECTION_WARMUP_ITERS': MESH_INTERSECTION_WARMUP_ITERS, 'ACTIVE_FRAMES_ONLY': ACTIVE_FRAMES_ONLY, 'ACTIVE_FRAMES_RECHECK_EVERY': ACTIVE_FRAMES_RECHECK_EVERY, 'CONTACT_CROSS_HANDS': CONTACT_CROSS_HANDS, 'CONTACT_BODY_JOINTS': CONTACT_BODY_JOINTS, 'CONTACT_WEIGHT_DECAY': CONTACT_WEIGHT_DECAY, 'BODY_ANGLES_REG_JOINT_WEIGHTS': BODY_ANGLES_REG_JOINT_WEIGHTS, 'CONTACT_GROUP_NORMALISE': CONTACT_GROUP_NORMALISE, 'FULL_BODY': FULL_BODY, 'FACE_MESH_LOSS_WEIGHT': FACE_MESH_LOSS_WEIGHT, 'face_mesh_cam_idx': face_mesh_cam_idx, 'J_REGRESSOR_FROZEN_JOINTS': list(J_REGRESSOR_FROZEN_JOINTS), 'J_REGRESSOR_CONSTRAIN_DEPTH': J_REGRESSOR_CONSTRAIN_DEPTH}
    
        self.smplx_kwargs = smplx_kwargs

        if LRs is None: LRs = {}
        LRs['lr'] = lr
        self.model = SMPLXWrapper(NUM_POSES, is_smplfx, smplx_kwargs, smplx_params_init, other_params_init, chunk_size, optimize_shape, optimize_hands, optimize_smplx_rt, are_control_points, device, GLOBAL_ORIENT_ZERO_X, GLOBAL_ORIENT_FIX_Z, right_hand_constraints, left_hand_constraints, body_zero_angles_idxs, LRs, USE_SIGMOID_ACTIVATION, spacing, apply_constraints_before_decode, OPTIMIZE_FLAME_SHAPE, body_constraints, is_single_smplx_rt, OPTIMIZE_FACES, IS_BODY_POSE_6D, OPTIMIZE_BODY_POSE, J_REGRESSOR_FROZEN_JOINTS=J_REGRESSOR_FROZEN_JOINTS, J_REGRESSOR_CONSTRAIN_DEPTH=J_REGRESSOR_CONSTRAIN_DEPTH, GLOBAL_ORIENT_PIN=GLOBAL_ORIENT_PIN)

        if MESH_INTERSECTION_LOSS_WEIGHT > 0:
            self.mesh_intersector = SegmentTriangleMeshIntersectionLossDualHands(smplx_kwargs['model_path'], torch.LongTensor(self.model.model.faces_original.copy().astype(np.int32)), num_triangles_test=6, target_remove_unlikely_parts=True, far_centroid_thr=0.03, is_intersect_prob=0.5, intersection_tolerance=2e-3, full_body=FULL_BODY).to(device)

        self.num_chunks = self.model.num_chunks
        if poses_2d is not None:
            assert not poses_2d.isinf().any()
            assert not poses_2d.isnan().any()
            assert poses_2d.ndim == 4 and poses_2d.shape[-1] == 2 # (N, C, J, 2)
            assert poses_2d_weights.ndim == 4 and poses_2d_weights.shape == poses_2d.shape[:-1] + (1,)
            if poses_2d_weights.max() > 1.0 or poses_2d_weights.min() < 0.0:
                print('WARNING: Weights are not normalized between 0 and 1, normalizing by max value', poses_2d_weights.max().item())

            self.poses_2d_chunks = chunkTensor(poses_2d, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            self.poses_2d_weights_chunks = chunkTensor(poses_2d_weights, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
        else:
            self.poses_2d_chunks = None

        if poses_3d is not None:
            if poses_3d_weights is not None:
                assert poses_3d_weights.ndim == 3 and poses_3d_weights.shape == poses_3d.shape[:-1] + (1,)
                self.poses_3d_weights_chunks = chunkTensor(poses_3d_weights, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            assert poses_3d.ndim == 3 and poses_3d.shape[-1] == 3 # (N, J, 3)
            self.poses_3d_chunks = chunkTensor(poses_3d, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
        else:
            self.poses_3d_chunks, self.poses_3d_weights_chunks = None, None

        self.contacts = Contacts(is_1to1_connections=not CONTACT_CROSS_HANDS,
                                 with_body_joints=CONTACT_BODY_JOINTS)
        if CONTACT_CROSS_HANDS or CONTACT_BODY_JOINTS:
            print(f"Contact set: {len(self.contacts.contact_connections)} pairs "
                  f"(cross_hands={CONTACT_CROSS_HANDS}, body_joints={CONTACT_BODY_JOINTS})")
        # Boolean mask per contact group, for the per-group normalised contact loss.
        self.contact_group_masks = None
        if CONTACT_GROUP_NORMALISE:
            groups = torch.from_numpy(self.contacts.contact_groups).to(device)
            self.contact_group_masks = [(groups == i) for i in range(len(self.contacts.contact_group_names))]
            print(f"Contact loss normalised per group: {self.contacts.contact_group_names} "
                  f"({[int(m.sum()) for m in self.contact_group_masks]} pairs) -- each group's share of "
                  f"the gradient no longer depends on how many pairs it contains")
        if z_3d is not None:
            assert z_3d.ndim == 3 and z_3d.shape[-1] == 3 # (N, J, 3)
            # self.z_3d_chunks = chunkTensor(z_3d, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            z_3d_contacts = self.contacts.get_relative_contacts_joints(z_3d)
            z_3d_weights = getContactWeights(z_3d_contacts, max_dist_contact=self.input_kwargs['max_dist_contacts'], decay=self.input_kwargs['CONTACT_WEIGHT_DECAY']).squeeze(-1)
            self.z_3d_chunks = chunkTensor(z_3d_contacts[...,2], are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            self.z_3d_weights_chunks = chunkTensor(z_3d_weights, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
        else:
            self.z_3d_chunks = None

        if depths is not None:
            assert depths.shape == poses_2d.shape[:-1]
            assert depths_mask.shape == poses_2d.shape[:-1]
            if depths_mask.max() > 1.0 or depths_mask.min() < 0.0:
                print('WARNING: Depth weights are not normalized between 0 and 1, normalizing by max value', depths_mask.max().item())
            
            depths_mask = depths_mask * poses_2d_weights.squeeze(-1).to(depths_mask.device) # apply keypoint weights to depth mask
            self.depth_chunks = chunkTensor(depths, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            self.depth_mask_chunks = chunkTensor(depths_mask, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
        else:
            self.depth_chunks, self.depth_mask_chunks = None, None

        # ── Dense MediaPipe face landmarks ───────────────────────────────────────────────
        # The 24 COCO-WholeBody face keypoints this pipeline normally uses are 12 eye-contour
        # and 12 outer-lip points: the eyebrows and the inner lip carry NO supervision at all,
        # and both are linguistically meaningful in sign language (brow raise marks questions;
        # lip aperture carries mouthings). The MediaPipe embedding adds 105 landmarks including
        # 20/20 eyebrow and 20/20 inner-lip points.
        #
        # Each landmark is a fixed barycentric combination of three SMPL-X vertices, so this
        # is a gather plus a weighted sum -- no rasterisation, and differentiable in the
        # vertices for free (~0.1 ms for 105 landmarks x 74 frames).
        self.face_mesh_chunks = self.face_mesh_weight_chunks = None
        self.face_mesh_embedding = None
        if FACE_MESH_LOSS_WEIGHT > 0.0 and face_mesh_2d is not None:
            assert face_mesh_2d.ndim == 3 and face_mesh_2d.shape[-1] == 2, \
                f"face_mesh_2d must be (T, L, 2), got {tuple(face_mesh_2d.shape)}"
            assert face_mesh_weights is not None and face_mesh_weights.shape == face_mesh_2d.shape[:2], \
                "face_mesh_weights must be (T, L)"
            assert len(face_mesh_2d) == NUM_POSES, \
                f"face_mesh_2d has {len(face_mesh_2d)} frames but the sequence has {NUM_POSES}"
            self.face_mesh_embedding = buildFaceMeshEmbedding(
                self.model.model, smplx_kwargs['model_path'], embedding_path=face_mesh_embedding_path)
            self.face_mesh_embedding = {k: v.to(device) for k, v in self.face_mesh_embedding.items()}
            assert face_mesh_2d.shape[1] == len(self.face_mesh_embedding['mp_indices']), (
                f"face_mesh_2d has {face_mesh_2d.shape[1]} landmarks but the embedding defines "
                f"{len(self.face_mesh_embedding['mp_indices'])}; select the embedded subset first")
            self.face_mesh_chunks = chunkTensor(face_mesh_2d, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            self.face_mesh_weight_chunks = chunkTensor(face_mesh_weights, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            print(f"Dense face landmarks: {face_mesh_2d.shape[1]} points, weight "
                  f"{FACE_MESH_LOSS_WEIGHT}, camera {face_mesh_cam_idx}, "
                  f"{100.0 * (face_mesh_weights > 0).any(-1).float().mean().item():.1f}% of frames supervised")

        if loss_original_contacts > 0.0:
            assert poses_3d_original_contacts is not None, "Original 3D contact points must be provided for original contact loss!"
            original_contacts = self.contacts.get_relative_contacts_joints(poses_3d_original_contacts)
            original_contacts_weights = getContactWeights(original_contacts, max_dist_contact=self.input_kwargs['max_dist_contacts'], decay=self.input_kwargs['CONTACT_WEIGHT_DECAY'])
            self.original_contacts = chunkTensor(original_contacts, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)
            self.original_contacts_weights = chunkTensor(original_contacts_weights, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)

        # ── Active-frame restriction (ACTIVE_FRAMES_ONLY) ─────────────────────────────
        # The contact weights are a binary <max_dist_contacts mask computed ONCE from the source,
        # so a frame with no contact pair under that threshold contributes exactly zero to both
        # the numerator AND the denominator of the contact loss. Skipping such a frame in the
        # SMPL-X forward therefore yields a mathematically IDENTICAL gradient -- it is an exact
        # restriction, not an approximation. Continuity needs no special handling: the B-spline
        # still decodes every frame, and the parameter-space angle regularisers (which need no
        # forward at all) keep the un-forwarded frames tied to the source motion.
        #
        # The mesh-intersection term is the one exception: a penetration can appear on a frame
        # that carries no contact, so penetrating frames are added to the set and the whole
        # sequence is re-checked every ACTIVE_FRAMES_RECHECK_EVERY iterations.
        self.contact_active_frames = None
        self.penetration_frames = None
        # Full-sequence penetration count from the most recent re-check iteration. Recorded into
        # the output h5 so a batch can be triaged for outputs that still self-intersect. It is
        # free: re-check iterations already evaluate the intersection term over every frame.
        # Reading it off the log is NOT equivalent -- a non-re-check iteration only counts
        # penetrations among the ACTIVE frames, so its n_ints is a restricted number.
        self.last_full_penetration_count = None
        if ACTIVE_FRAMES_ONLY:
            assert loss_original_contacts > 0.0, \
                "ACTIVE_FRAMES_ONLY derives the active set from the original-contact weights; " \
                "it is meaningless without loss_original_contacts > 0."
            # Every OTHER term that consumes the model output is non-zero on excluded frames, so
            # restricting the forward would silently drop real supervision.
            unsupported = [name for name, active in (
                ('poses_2d', poses_2d is not None), ('poses_3d', poses_3d is not None),
                ('z_3d', z_3d is not None), ('DEPTH_LOSS_WEIGHT', DEPTH_LOSS_WEIGHT > 0),
                ('Z_3D_LOSS_WEIGHT', Z_3D_LOSS_WEIGHT > 0), ('loss_3d_weight', loss_3d_weight > 0),
                ('REG_NORM_EXPRESSION_W', REG_NORM_EXPRESSION_W > 0),
                ('SMOOTHNESS_TERMS', len(SMOOTHNESS_TERMS) > 0), ('OPTIMIZE_RT', OPTIMIZE_RT),
            ) if active]
            assert not unsupported, (
                f"ACTIVE_FRAMES_ONLY is only exact when the contact loss is the sole term reading "
                f"the model output; these also read it: {unsupported}")
            self.contact_active_frames = [
                torch.where(w.reshape(w.shape[0], -1).sum(-1) > 0)[0].to(device)
                for w in self.original_contacts_weights]
            n_active = sum(len(a) for a in self.contact_active_frames)
            n_total = sum(len(w) for w in self.original_contacts_weights)
            print(f"ACTIVE_FRAMES_ONLY: {n_active}/{n_total} frames carry a contact "
                  f"({100.0*n_active/max(1, n_total):.1f}%); full re-check every "
                  f"{ACTIVE_FRAMES_RECHECK_EVERY} iterations")

        self.is_temporal = False
        if keys is not None:
            self.is_temporal = True
            assert len(keys) <= NUM_POSES
            self.are_keys_consecutive = (np.max(keys[1:] - keys[:-1]) == 1).all()
            if are_control_points:
                assert self.are_keys_consecutive, "For control points based optimization, keys must be consecutive!"
                self.keys_chunked_vel, self.keys_chunked_acc, self.keys_chunked_jerk = [], [], []
                for i in range(self.num_chunks):
                    subkeys = keys[i*self.model.knots_per_chunk*spacing:(i+1)*self.model.knots_per_chunk*spacing]
                    if len(subkeys) > 4:
                        self.keys_chunked_vel.append(getTemporalIndicesBasedKeys(subkeys, 2))
                        self.keys_chunked_acc.append(getTemporalIndicesBasedKeys(subkeys, 3))
                        self.keys_chunked_jerk.append(getTemporalIndicesBasedKeys(subkeys, 4))
                    else:
                        self.keys_chunked_vel.append([])
                        self.keys_chunked_acc.append([])
                        self.keys_chunked_jerk.append([])
            else:
                self.keys_chunked_vel = createChunkedTemporalIndices(keys, NUM_POSES, self.num_chunks, diff=2)
                self.keys_chunked_acc = createChunkedTemporalIndices(keys, NUM_POSES, self.num_chunks, diff=3)
                self.keys_chunked_jerk = createChunkedTemporalIndices(keys, NUM_POSES, self.num_chunks, diff=4)

        if body_angles_reg_weight > 0.0:
            assert body_angles_reg is not None, "Body angles regressor must be provided for body angles regularization!"
            self.body_angles_reg_chunks = chunkTensor(body_angles_reg, are_control_points, self.num_chunks, self.model.knots_per_chunk if are_control_points else None, spacing)

        # ── Per-joint weighting for the zeroth-order body-angle regulariser ───────────
        # The plain term is a MEAN over 21 joints x D components x every frame, so a large
        # rotation on one joint on a handful of frames is diluted to nothing -- raising the
        # scalar weight by 1000x measurably does not change it. A per-joint weight restores the
        # gradient on the joints that matter (wrists carry handshape orientation, which is
        # linguistically meaningful in sign language) without penalising the joints the optimiser
        # legitimately needs to move.
        self.body_angles_reg_joint_weights = None
        if BODY_ANGLES_REG_JOINT_WEIGHTS is not None:
            weights = torch.as_tensor(BODY_ANGLES_REG_JOINT_WEIGHTS, dtype=torch.float32, device=device)
            assert weights.numel() == 21, f"expected 21 per-joint weights, got {weights.numel()}"
            # Normalised to mean 1 so the scalar body_angles_reg_weight keeps its meaning.
            self.body_angles_reg_joint_weights = (weights / weights.mean()).view(1, 21, 1)
            print(f"Body-angle reg per-joint weights: min {weights.min():.2f} max {weights.max():.2f}")

        self.angles_reg_idxs = []
        if ANGLES_REG_IDXS is not None:
            for idx in ANGLES_REG_IDXS:
                self.angles_reg_idxs += [idx*3, idx*3+1, idx*3+2]

    def get_optimizer(self):
        params_list = self.model.getOptimizableParamsList()
        if self.input_kwargs['OPTIMIZE_RT']:
            params_list.append({'params': [self.r_extrinsics, self.t_extrinsics], 'lr': self.input_kwargs['lr'] * 0.1, 'name': 'extrinsics'})
        # 0.7 momentum decreases the weight of "bad" momentum from previous iterations
        return torch.optim.Adam(params_list, betas=(0.7, 0.999))

    def getBestParams(self):
        smplx_params, other_params = self.model.getParams()
        if self.input_kwargs['OPTIMIZE_RT']:
            other_params['RTs'] = torch.cat([euler_angles_to_matrix(self.r_extrinsics, self.conv), self.t_extrinsics.unsqueeze(-1)], dim=-1).detach().clone()
        other_params['input_kwargs'] = self.input_kwargs
        if self.last_full_penetration_count is not None:
            # Tied to the iterate being saved: getBestParams is called on re-check iterations,
            # right after the full-sequence count for that iterate was recorded.
            other_params['final_penetrations'] = self.last_full_penetration_count
        return smplx_params, other_params

    def optimize(self):
        optimizer = self.get_optimizer()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.8, patience=self.input_kwargs['SCHEDULER_PATIENCE'], min_lr=self.input_kwargs['min_lr'])
        best_loss, best_smplx_params, best_other_params = 1e10, None, None
        loss_fn = getLossFnc(self.input_kwargs['loss_fn'], reduction='none')
        trackers = {}
        if self.poses_2d_chunks is not None:
            trackers = {'body2d': 0.0, 'face2d': 0.0, 'hand2d': 0.0}
            if self.input_kwargs['DEPTH_LOSS_WEIGHT'] > 0.0:
                trackers['depth_loss'] = 0.0
        if self.input_kwargs['FACE_MESH_LOSS_WEIGHT'] > 0.0 and self.face_mesh_chunks is not None:
            trackers['face_mesh'] = 0.0
        if self.input_kwargs['Z_3D_LOSS_WEIGHT'] > 0.0:
            trackers['z_3d_loss'] = 0.0
        if self.poses_3d_chunks is not None:
            trackers['body3d'], trackers['face3d'], trackers['hand3d'] = 0.0, 0.0, 0.0
        if self.input_kwargs['REG_NORM_EXPRESSION_W'] > 0.0:
            trackers['exp_loss'] = 0.0
        if self.input_kwargs['MESH_INTERSECTION_LOSS_WEIGHT'] > 0:
            trackers['int_loss'], trackers['n_ints'] = 0.0, 0.0
        for triplet in self.input_kwargs['SMOOTHNESS_TERMS']:
            trackers[f'{triplet[0]}_{triplet[1]}_loss'] = 0.0
        if self.input_kwargs['ANGLES_REG_W'] > 0.0 and len(self.angles_reg_idxs) > 0:
            trackers['angles_reg_loss'] = 0.0
        if self.input_kwargs['loss_original_contacts'] > 0.0:
            trackers['orig_contact'] = 0.0
        if self.input_kwargs['body_angles_reg_weight'] > 0.0:
            trackers['b_angle_reg'] = 0.0
        if self.input_kwargs['body_angles_reg_weight_first_order'] > 0.0:
            trackers['b_angle_reg1'] = 0.0
        if self.input_kwargs['body_angles_reg_weight_second_order'] > 0.0:
            trackers['b_angle_reg2'] = 0.0
        if self.input_kwargs['body_angles_reg_weight_third_order'] > 0.0:
            trackers['b_angle_reg3'] = 0.0
        time_start = time.time()
        saved_iter = 0
        optimizer_init_lrs = {param_group['name']: param_group['lr'] for param_group in optimizer.param_groups}
        for it in range(self.input_kwargs['MAX_ITERS']):
            for key in trackers.keys():
                trackers[key] = 0.0

            # The per-part 2D/3D error trackers are diagnostics: six extra weighted-distance
            # reductions plus a blocking .item() each, per chunk, per iteration -- and they are
            # only ever READ on a print iteration. Computing them only when they will be printed
            # removes both the arithmetic and the CUDA syncs from every other iteration.
            is_print_iter = (it % self.input_kwargs['PRINT_EVERY'] == 0
                             or it == self.input_kwargs['MAX_ITERS'] - 1)

            # ── Mesh-intersection schedule ────────────────────────────────────────────
            # The intersection test costs ~46% of an iteration but does nearly all of its
            # work early: penetrations collapse within the first ~15 iterations and then sit
            # near zero. MESH_INTERSECTION_EVERY_K > 1 evaluates it every K-th iteration once
            # MESH_INTERSECTION_WARMUP_ITERS have passed. The first and last iterations always
            # include it, so the final/best iterate is always fully evaluated.
            # Defaults (K=1) reproduce the original behaviour exactly.
            every_k = max(1, int(self.input_kwargs['MESH_INTERSECTION_EVERY_K']))
            # A "re-check" iteration runs unrestricted, so the penetration set is refreshed from
            # the intersection term this iteration computes anyway -- no extra detection pass.
            # The first and last iterations are always re-checks, so the sequence starts and ends
            # fully evaluated.
            recheck_every = max(1, int(self.input_kwargs['ACTIVE_FRAMES_RECHECK_EVERY']))
            is_recheck_iter = self.contact_active_frames is not None and (
                it % recheck_every == 0 or it == self.input_kwargs['MAX_ITERS'] - 1)
            restrict_frames = self.contact_active_frames is not None and not is_recheck_iter
            run_mesh_intersection = self.input_kwargs['MESH_INTERSECTION_LOSS_WEIGHT'] > 0 and (
                every_k == 1
                or it < self.input_kwargs['MESH_INTERSECTION_WARMUP_ITERS']
                or it % every_k == 0
                or is_recheck_iter
                or it == self.input_kwargs['MAX_ITERS'] - 1)
            # loss_it is only comparable across iterations that evaluated the same terms, so a
            # partial iteration must not feed the LR scheduler or the best-parameter test —
            # dropping a positive term makes the total look spuriously improved.
            loss_is_complete = run_mesh_intersection or self.input_kwargs['MESH_INTERSECTION_LOSS_WEIGHT'] <= 0
            if restrict_frames and self.input_kwargs['MESH_INTERSECTION_LOSS_WEIGHT'] > 0:
                # The contact term is exact under restriction, but the intersection term can only
                # see the active frames, so the total is not comparable with a full iteration.
                # Best-parameter selection and LR scheduling wait for the next re-check.
                loss_is_complete = False

            loss_it = 0.0
            for chunk_idx in range(self.num_chunks):
                optimizer.zero_grad()

                active_frames = None
                if restrict_frames:
                    active_frames = self.contact_active_frames[chunk_idx]
                    if self.penetration_frames is not None and self.penetration_frames[chunk_idx] is not None:
                        active_frames = torch.cat([active_frames, self.penetration_frames[chunk_idx]]).unique()

                # A clip can have NO contacts at all and no penetrations at the last re-check, in
                # which case the active set is empty. Forwarding zero frames through SMPL-X fails
                # (the per-frame tensors become length 0 while the single-frame shape stays 1), and
                # there would be nothing to compute anyway: the contact weights are all zero and
                # the penetration set is empty, so both output-dependent terms are exactly zero.
                # Skip the forward entirely and let the parameter-space regularisers run alone.
                if active_frames is not None and active_frames.numel() == 0:
                    smplx_params_chunk, extra_losses = self.model.getSMPLXParams(chunk_idx, get_loss=True)
                    output = None
                else:
                    output, extra_losses, smplx_params_chunk = self.model(chunk_idx, frame_idxs=active_frames)
                chunk_len = smplx_params_chunk['body_pose'].shape[0]

                joints = None if output is None else output.joints[:, self.mapper.smplx_idxs]
                loss = 0.0
                # plotMesh([output.vertices[50]], self.model.model.faces, title=f'Iteration {it} chunk {chunk_idx} mesh check', show=True, elev=-90, azim=-90)
                if self.poses_2d_chunks is not None:
                    if self.input_kwargs['OPTIMIZE_RT']:
                        proj_2d, depths = projectP(self.K.to(self.input_kwargs['device']) @ torch.cat([euler_angles_to_matrix(self.r_extrinsics, self.conv), self.t_extrinsics.unsqueeze(-1)], dim=-1).to(self.input_kwargs['device']), joints, with_depth=True)
                    else:
                        proj_2d, depths = projectP(self.P.to(self.input_kwargs['device']), joints, with_depth=True)

                    # if it > 100 and it % 100 == 0:
                    if False:
                        from drawer import plotPoses2d, plotPoses
                        dists = torch.linalg.norm(proj_2d - self.poses_2d_chunks[chunk_idx].to(self.input_kwargs['device']), dim=-1)
                        if self.poses_2d_weights_chunks is not None:
                            dists = (dists * self.poses_2d_weights_chunks[chunk_idx].squeeze(-1).to(self.input_kwargs['device'])).sum(-1) / (self.poses_2d_weights_chunks[chunk_idx].squeeze(-1).to(self.input_kwargs['device']).sum(dim=-1) + 1e-9)
                        idxs = torch.argsort(dists, dim=0, descending=True)[:3, 0]
                        # idxs = [0]
                        # idxs = np.random.RandomState(0).choice(len(proj_2d), size=min(5, len(proj_2d)), replace=False)
                        for idx in idxs:
                            for cam_v in range(self.poses_2d_chunks[chunk_idx].shape[1]):
                                plotPoses2d([proj_2d[idx, cam_v], self.poses_2d_chunks[chunk_idx][idx, cam_v]], self.mapper.edges, title=f'Cam {cam_v} Idx {idx}', show=False, legend=['predicted', 'target'], mask=[np.ones(proj_2d.shape[2], dtype=bool), self.poses_2d_weights_chunks[chunk_idx][idx, cam_v].squeeze(-1) > 0.0])
                                plotPoses2d([torch.cat((proj_2d[idx, cam_v].cpu(), self.poses_2d_chunks[chunk_idx][idx, cam_v]))], getEdgesPairs(proj_2d.shape[-2]), title=f'2D projection check for cam {cam_v}', show=False, legend=['predicted', 'target'])
                                plotPoses(output.vertices[idx][None], show=False, s=1)
                                import matplotlib.pyplot as plt
                                plt.show()

                    loss2d = loss_fn(proj_2d, self.poses_2d_chunks[chunk_idx].to(self.input_kwargs['device']))
                    if self.poses_2d_weights_chunks is not None:
                        w = self.poses_2d_weights_chunks[chunk_idx].to(self.input_kwargs['device'])
                        if self.keypoint_weights is not None:
                            combined = w * self.keypoint_weights[None, None, :, None]
                        else:
                            combined = w
                        loss += (loss2d * combined).sum() / (combined.sum() * 2 + 1e-9)
                    else:
                        loss += loss2d.mean()
                    
                    with torch.no_grad():
                        trackers['body2d'] += avgL2distance(proj_2d[:, :, self.mapper.body_subidxs], self.poses_2d_chunks[chunk_idx][:, :, self.mapper.body_subidxs].to(self.input_kwargs['device']), self.poses_2d_weights_chunks[chunk_idx][:, :, self.mapper.body_subidxs].to(self.input_kwargs['device'])).item()
                        trackers['hand2d'] += avgL2distance(proj_2d[:, :, self.mapper.hand_subidxs], self.poses_2d_chunks[chunk_idx][:, :, self.mapper.hand_subidxs].to(self.input_kwargs['device']), self.poses_2d_weights_chunks[chunk_idx][:, :, self.mapper.hand_subidxs].to(self.input_kwargs['device'])).item()
                        trackers['face2d'] += avgL2distance(proj_2d[:, :, self.mapper.face_subidxs], self.poses_2d_chunks[chunk_idx][:, :, self.mapper.face_subidxs].to(self.input_kwargs['device']), self.poses_2d_weights_chunks[chunk_idx][:, :, self.mapper.face_subidxs].to(self.input_kwargs['device'])).item()

                    if (self.input_kwargs['FACE_MESH_LOSS_WEIGHT'] > 0 and
                            self.face_mesh_chunks is not None and output is not None):
                        # Landmarks live on the mesh SURFACE, not on the joint set, so this term
                        # is the reason vertices are needed even with the intersection loss off.
                        lmk3d = evaluateFaceMeshLandmarks(output.vertices, self.face_mesh_embedding)
                        # Camera matrices and targets live on the host (see the 2D block above),
                        # so they are moved per use exactly the way that block does.
                        dev = self.input_kwargs['device']
                        cam = self.input_kwargs['face_mesh_cam_idx']
                        if self.input_kwargs['OPTIMIZE_RT']:
                            P_fm = self.K[cam:cam+1].to(dev) @ torch.cat(
                                [euler_angles_to_matrix(self.r_extrinsics[cam:cam+1], self.conv),
                                 self.t_extrinsics[cam:cam+1].unsqueeze(-1)], dim=-1).to(dev)
                        else:
                            P_fm = self.P[cam:cam+1].to(dev)
                        lmk2d = projectP(P_fm, lmk3d, with_depth=False)[:, 0]   # (B, L, 2)
                        tgt = self.face_mesh_chunks[chunk_idx].to(dev)
                        wt = self.face_mesh_weight_chunks[chunk_idx].to(dev)
                        if active_frames is not None:
                            tgt, wt = tgt[active_frames], wt[active_frames]
                        res = loss_fn(lmk2d, tgt)                              # (B, L, 2)
                        denom = wt.sum() * 2 + 1e-9
                        face_mesh_loss = (res * wt[..., None]).sum() / denom
                        loss += self.input_kwargs['FACE_MESH_LOSS_WEIGHT'] * face_mesh_loss
                        if is_print_iter:
                            with torch.no_grad():
                                trackers['face_mesh'] += avgL2distance(lmk2d, tgt, wt).item()

                    if self.input_kwargs['DEPTH_LOSS_WEIGHT'] > 0:
                        # depth_loss = compute_ordinal_depth_loss(depths, self.depth_chunks[chunk_idx].to(depths.device), self.depth_mask_chunks[chunk_idx].to(depths.device), global_alignment=self.is_temporal)
                        depth_loss = compute_pearson_depth_loss(depths, self.depth_chunks[chunk_idx].to(depths.device), self.depth_mask_chunks[chunk_idx].to(depths.device))

                        loss += self.input_kwargs['DEPTH_LOSS_WEIGHT'] * depth_loss
                        trackers['depth_loss'] += depth_loss.detach().item()

                if self.poses_3d_chunks is not None:
                    loss3d = loss_fn(joints, self.poses_3d_chunks[chunk_idx].to(self.input_kwargs['device']))
                    if False:
                    # if True:
                        from drawer import plotPoses
                        idx = min(100, joints.shape[0]-1)
                        # plotPoses([joints[idx]], self.mapper.edges, title='3D check', show=True)
                        plotPoses([joints[idx], self.poses_3d_chunks[chunk_idx][idx]], self.mapper.edges, title='3D supervision check', show=False, legend=['predicted', 'target'])
                        plotPoses([torch.cat((joints[idx].cpu(), self.poses_3d_chunks[chunk_idx][idx].cpu()))], getEdgesPairs(len(joints[0])), title='3D supervision check', show=True, legend=['predicted', 'target'])

                    if self.poses_3d_weights_chunks is not None:
                        loss3d = (loss3d * self.poses_3d_weights_chunks[chunk_idx].to(self.input_kwargs['device'])).sum() / (self.poses_3d_weights_chunks[chunk_idx].to(self.input_kwargs['device']).sum()*3 + 1e-9)
                    else:
                        loss3d = loss3d.mean()
                    loss += self.input_kwargs['loss_3d_weight'] * loss3d
                    with torch.no_grad():
                        trackers['body3d'] += avgL2distance(joints[:, self.mapper.body_subidxs], self.poses_3d_chunks[chunk_idx][:, self.mapper.body_subidxs].to(self.input_kwargs['device'])).item()
                        trackers['hand3d'] += avgL2distance(joints[:, self.mapper.hand_subidxs], self.poses_3d_chunks[chunk_idx][:, self.mapper.hand_subidxs].to(self.input_kwargs['device'])).item()
                        trackers['face3d'] += avgL2distance(joints[:, self.mapper.face_subidxs], self.poses_3d_chunks[chunk_idx][:, self.mapper.face_subidxs].to(self.input_kwargs['device'])).item()

                if self.input_kwargs['Z_3D_LOSS_WEIGHT'] > 0.0:
                    rel_contacts = self.contacts.get_relative_contacts_joints(output.joints)
                    rel_weights = getContactWeights(rel_contacts, max_dist_contact=self.input_kwargs['max_dist_contacts'], decay=self.input_kwargs['CONTACT_WEIGHT_DECAY']).squeeze(-1)
                    rel_weights_combined = rel_weights + self.z_3d_weights_chunks[chunk_idx].to(rel_weights.device) # OR
                    loss_z_3d = ((rel_contacts[...,2] - self.z_3d_chunks[chunk_idx].to(joints.device)).abs() * rel_weights_combined).sum() / (1e-9 + rel_weights_combined.sum())
                    loss += self.input_kwargs['Z_3D_LOSS_WEIGHT'] * loss_z_3d
                    trackers['z_3d_loss'] += loss_z_3d.detach().item()

                for loss_k, loss_v in extra_losses.items():
                    for loss_k_n, loss_v_n in loss_v.items():
                        loss += loss_v_n
                        trackers[f"{loss_k}_{loss_k_n}"] += loss_v_n.detach().item()

                if run_mesh_intersection and output is not None:
                    if is_recheck_iter:
                        inpenetration_err_, num_total_penetrations, penetrating = self.mesh_intersector(
                            output, vis=False, return_frame_flags=True)
                        if self.penetration_frames is None:
                            self.penetration_frames = [None] * self.num_chunks
                        self.penetration_frames[chunk_idx] = torch.where(penetrating)[0].detach()
                    else:
                        # Normalise by the FULL chunk length so a subset forward does not inflate
                        # this term relative to the others.
                        inpenetration_err_, num_total_penetrations = self.mesh_intersector(
                            output, vis=False, num_frames_norm=chunk_len)
                    loss += self.input_kwargs['MESH_INTERSECTION_LOSS_WEIGHT'] * inpenetration_err_
                    trackers['int_loss'] += (1e3 * inpenetration_err_.detach().item()) # scale 1e3 times
                    trackers['n_ints'] += num_total_penetrations

                if self.input_kwargs['body_angles_reg_weight'] > 0.0:
                    body_angles_diff = torch.abs(smplx_params_chunk['body_pose'] - self.body_angles_reg_chunks[chunk_idx].to(smplx_params_chunk['body_pose'].device))
                    if self.body_angles_reg_joint_weights is None:
                        body_angles_err = body_angles_diff.mean()
                    else:
                        # (T, 21*D) -> (T, 21, D), weight per joint, then mean as before
                        per_joint = body_angles_diff.view(body_angles_diff.shape[0], 21, -1)
                        body_angles_err = (per_joint * self.body_angles_reg_joint_weights.to(per_joint.device)).mean()
                    loss += self.input_kwargs['body_angles_reg_weight'] * body_angles_err
                    trackers['b_angle_reg'] += body_angles_err.detach().item()

                if self.input_kwargs['body_angles_reg_weight_first_order'] > 0.0:
                    diff_first_order = smplx_params_chunk['body_pose'][1:] - smplx_params_chunk['body_pose'][:-1]
                    diff_first_order_reg = self.body_angles_reg_chunks[chunk_idx][1:] - self.body_angles_reg_chunks[chunk_idx][:-1]
                    err_first_order = torch.abs(diff_first_order - diff_first_order_reg.to(diff_first_order.device)).mean()
                    loss += self.input_kwargs['body_angles_reg_weight_first_order'] * err_first_order
                    trackers['b_angle_reg1'] += err_first_order.detach().item()

                if self.input_kwargs['body_angles_reg_weight_second_order'] > 0.0:
                    diff_second_order = smplx_params_chunk['body_pose'][2:] - 2 * smplx_params_chunk['body_pose'][1:-1] + smplx_params_chunk['body_pose'][:-2]
                    diff_second_order_reg = self.body_angles_reg_chunks[chunk_idx][2:] - 2 * self.body_angles_reg_chunks[chunk_idx][1:-1] + self.body_angles_reg_chunks[chunk_idx][:-2]
                    err_second_order = torch.abs(diff_second_order - diff_second_order_reg.to(diff_second_order.device)).mean()
                    loss += self.input_kwargs['body_angles_reg_weight_second_order'] * err_second_order
                    trackers['b_angle_reg2'] += err_second_order.detach().item()

                if self.input_kwargs['body_angles_reg_weight_third_order'] > 0.0:
                    diff_third_order = smplx_params_chunk['body_pose'][3:] - 3 * smplx_params_chunk['body_pose'][2:-1] + 3 * smplx_params_chunk['body_pose'][1:-2] - smplx_params_chunk['body_pose'][:-3]
                    diff_third_order_reg = self.body_angles_reg_chunks[chunk_idx][3:] - 3 * self.body_angles_reg_chunks[chunk_idx][2:-1] + 3 * self.body_angles_reg_chunks[chunk_idx][1:-2] - self.body_angles_reg_chunks[chunk_idx][:-3]
                    err_third_order = torch.abs(diff_third_order - diff_third_order_reg.to(diff_third_order.device)).mean()
                    loss += self.input_kwargs['body_angles_reg_weight_third_order'] * err_third_order
                    trackers['b_angle_reg3'] += err_third_order.detach().item()

                if len(self.input_kwargs['SMOOTHNESS_TERMS']) > 0:
                    for triplet in self.input_kwargs['SMOOTHNESS_TERMS']:
                        if self.are_keys_consecutive:
                            if triplet[0] == 'vertices':
                                smooth_loss = self.smoothness_losses[triplet[1]](output.vertices, with_stats=False)[0]
                            else:
                                if self.input_kwargs['are_control_points'] and self.input_kwargs['APPLY_SMOOTHNESS_ON_CP']:
                                    smooth_loss = self.smoothness_losses[triplet[1]](self.model.optimized_params[triplet[0]].chunks[chunk_idx].squeeze(0).T, with_stats=False)[0]
                                else:
                                    smooth_loss = self.smoothness_losses[triplet[1]](smplx_params_chunk[triplet[0]], with_stats=False)[0]
                            if smooth_loss is None:
                                continue
                            else:
                                smooth_loss = smooth_loss.mean()
                        else:
                            if triplet[0] == 'vertices':
                                if triplet[1] == 'velocity':
                                    if len(self.keys_chunked_vel[chunk_idx]) == 0:
                                        continue
                                    smooth_loss = torch.linalg.norm(output.vertices[self.keys_chunked_vel[chunk_idx][:,1]] - output.vertices[self.keys_chunked_vel[chunk_idx][:,0]], dim=-1).mean()
                                elif triplet[1] == 'acceleration':
                                    if len(self.keys_chunked_acc[chunk_idx]) == 0:
                                        continue
                                    smooth_loss = torch.linalg.norm(output.vertices[self.keys_chunked_acc[chunk_idx][:,2]] - 2 * output.vertices[self.keys_chunked_acc[chunk_idx][:,1]] + output.vertices[self.keys_chunked_acc[chunk_idx][:,0]], dim=-1).mean()
                                elif triplet[1] == 'jerk':
                                    if len(self.keys_chunked_jerk[chunk_idx]) == 0:
                                        continue
                                    smooth_loss = torch.linalg.norm(output.vertices[self.keys_chunked_jerk[chunk_idx][:,3]] - 3 * output.vertices[self.keys_chunked_jerk[chunk_idx][:,2]] + 3 * output.vertices[self.keys_chunked_jerk[chunk_idx][:,1]] - output.vertices[self.keys_chunked_jerk[chunk_idx][:,0]], dim=-1).mean()
                                else:
                                    assert False, "Invalid smoothness type in triplet: " + str(triplet)
                            else:
                                assert False, "THE CODE MUST BE REVISED:"
                                if self.input_kwargs['are_control_points'] and self.input_kwargs['APPLY_SMOOTHNESS_ON_CP']:
                                    smooth_loss = self.smoothness_losses[triplet[1]](self.model.optimized_params[triplet[0]].chunks[chunk_idx].squeeze(0).T, with_stats=False)[0].mean()
                                else:
                                    smooth_loss = self.smoothness_losses[triplet[1]](smplx_params_chunk[triplet[0]][self.keys_chunked[chunk_idx]], with_stats=False)[0].mean()
                        loss += triplet[2] * smooth_loss
                        trackers[f'{triplet[0]}_{triplet[1]}_loss'] += (1e3 * smooth_loss.detach().item()) # scale 1e3 times

                if self.input_kwargs['REG_NORM_EXPRESSION_W'] > 0.0:
                    loss_expression = torch.linalg.norm(smplx_params_chunk['expression'], dim=-1).mean()
                    loss += self.input_kwargs['REG_NORM_EXPRESSION_W'] * loss_expression
                    trackers['exp_loss'] += loss_expression.detach().item()

                if self.input_kwargs['BETA_REG_W'] > 0.0:
                    if self.input_kwargs['optimize_shape']:
                        loss += self.input_kwargs['BETA_REG_W'] * torch.linalg.norm(smplx_params_chunk['betas'], dim=-1).mean()
                    if self.input_kwargs['OPTIMIZE_FLAME_SHAPE'] and self.input_kwargs['is_smplfx']:
                        loss += self.input_kwargs['BETA_REG_W'] * torch.linalg.norm(smplx_params_chunk['shape'], dim=-1).mean()

                if self.input_kwargs['ANGLES_REG_W'] > 0.0 and len(self.angles_reg_idxs) > 0 and self.input_kwargs['OPTIMIZE_BODY_POSE']:
                    if self.model.IS_BODY_POSE_6D:
                        loss_angles_reg = torch.abs(smplx_params_chunk['body_pose'].reshape(smplx_params_chunk['body_pose'].shape[0], 21, -1)[:, self.input_kwargs['ANGLES_REG_IDXS']] - torch.eye(3)[:2].flatten()[None,None].to(output.vertices.device)).mean()
                    else:
                        loss_angles_reg = torch.abs(smplx_params_chunk['body_pose'][:, self.angles_reg_idxs]).mean()
                    loss += self.input_kwargs['ANGLES_REG_W'] * loss_angles_reg
                    trackers['angles_reg_loss'] += loss_angles_reg.detach().item()

                if self.input_kwargs['loss_original_contacts'] > 0.0 and output is not None:
                    contacts_target = self.original_contacts[chunk_idx].to(output.joints.device)
                    contacts_weight = self.original_contacts_weights[chunk_idx].to(output.joints.device)
                    if active_frames is not None:
                        # Excluded frames have weight 0 and so contributed nothing to either the
                        # numerator or the denominator: this indexing leaves the value -- and the
                        # gradient -- unchanged.
                        contacts_target, contacts_weight = contacts_target[active_frames], contacts_weight[active_frames]
                    contacts_residual = (self.contacts.get_relative_contacts_joints(output.joints) - contacts_target).abs()
                    if self.contact_group_masks is None:
                        original_contacts_loss = (contacts_residual * contacts_weight).sum() / (1e-9 + contacts_weight.sum())
                    else:
                        # Weighted mean WITHIN each group, then averaged across groups, so a group
                        # with many pairs cannot crowd the others out of the gradient. Groups whose
                        # weight is entirely zero (e.g. hand-body on a clip with no such contacts)
                        # drop out instead of contributing a zero that would dilute the average.
                        group_losses = []
                        for group_mask in self.contact_group_masks:
                            group_weight = contacts_weight[:, group_mask]
                            weight_sum = group_weight.sum()
                            if weight_sum.item() <= 0.0:
                                continue
                            group_losses.append((contacts_residual[:, group_mask] * group_weight).sum() / weight_sum)
                        original_contacts_loss = (sum(group_losses) / len(group_losses)
                                                  if group_losses else contacts_residual.sum() * 0.0)
                    loss += self.input_kwargs['loss_original_contacts'] * original_contacts_loss
                    trackers['orig_contact'] += original_contacts_loss.detach().item()

                # Checked BEFORE backward: afterwards every gradient is already NaN, and the
                # assertion message is the only thing that distinguishes a poisoned step from a
                # silently diverged one.
                assert not (torch.isnan(loss) or torch.isinf(loss)), f"Loss is {loss.item()}, which is not finite!"
                loss.backward()
                self.model.projectJRegressorGradToImagePlane()
                # stabilizes the training
                torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group['params']], max_norm=1.0)

                if self.input_kwargs['OPTIMIZE_RT'] and self.input_kwargs['OPTIMIZE_RT_FIX_CAM_0']:
                    # Anchors camera 0. Without an anchored view the multi-camera rig has a free
                    # gauge: every extrinsic plus the body can drift by a common transform at zero
                    # loss cost. This used to read a key ('opt_rt_extrinsics_fix_first_view') that
                    # was never set anywhere, so the option silently did nothing.
                    self.r_extrinsics.grad[0].zero_()
                    self.t_extrinsics.grad[0].zero_()

                optimizer.step()
                loss_it += loss.detach().item()

                self.model.apply_constraints(chunk_idx)
    
            if is_recheck_iter and run_mesh_intersection:
                self.last_full_penetration_count = int(trackers['n_ints'])

            if it % self.input_kwargs['PRINT_EVERY'] == 0:
                precision = 5
                log_str = f"Iter {it}, Loss {loss_it:.{precision}f}, time {(time.time() - time_start)/60:.2f}m, lr {optimizer.param_groups[0]['lr']:.2e}"
                for key in trackers.keys():
                    log_str += f", {key} {trackers[key]/(chunk_idx+1):.{precision}f}"
                if self.input_kwargs['optimize_shape']:
                    log_str += f' beta {torch.linalg.norm(self.model.smplx_params["betas"]).item():.{precision}f}'
                if self.input_kwargs['is_smplfx'] and self.input_kwargs['OPTIMIZE_FLAME_SHAPE']:
                    log_str += f' shape {torch.linalg.norm(self.model.smplx_params["shape"]).item():.{precision}f}'
                print(log_str)

            if loss_is_complete:
                scheduler.step(loss_it)
            for optimizer_param_group in optimizer.param_groups:
                optimizer_param_group['lr'] = min(optimizer_param_group['lr'], optimizer_init_lrs[optimizer_param_group['name']])

            if loss_is_complete and best_loss > loss_it and it > 5: # never save on the first few iterations, as the loss can be very unstable at the beginning
                best_loss = loss_it
                saved_iter = it
                # print('SAVE BEST PARAMS at iter', it, 'with loss', best_loss)
                best_smplx_params, best_other_params = self.getBestParams()

            if optimizer.param_groups[0]['lr'] <= self.input_kwargs['min_lr']:
                print(f"Stopping optimization at iteration {it} due to learning rate reaching minimum.")
                break
            
            if self.input_kwargs['MAX_TIME_MINUTES'] > 0 and (time.time() - time_start) / 60 > self.input_kwargs['MAX_TIME_MINUTES']:
                print(f"Stopping optimization at iteration {it} due to reaching maximum time limit of {self.input_kwargs['MAX_TIME_MINUTES']} minutes.")
                break

        if best_smplx_params is None:
            # Nothing was ever recorded as best -- the `it > 5` guard means this always happens
            # for MAX_ITERS <= 6, and can also happen if the loss never improves. Fall back to
            # the current iterate instead of returning None, which used to make the
            # `best_other_params['final_lr']` assignment below raise TypeError.
            print(PrintColors.WARNING + "Optimization did not converge, returning the last parameters!" + PrintColors.ENDC)
            best_smplx_params, best_other_params = self.getBestParams()
        else:
            with torch.no_grad():
                joints = getModelOut(self.model.model, best_smplx_params, with_vertices=False, device=self.input_kwargs['device'])['joints']
                if self.poses_2d_chunks is not None:
                    P = self.K.to(joints.device) @ best_other_params.get('RTs', self.input_kwargs['RT']).to(joints.device)
                    proj_2d = projectP(P, joints[:, self.mapper.smplx_idxs], with_depth=False)
                    dists = torch.linalg.norm(proj_2d - torch.cat(self.poses_2d_chunks).to(proj_2d.device), dim=-1)
                    if self.poses_2d_weights_chunks is not None:
                        poses_2d_weights_all = torch.cat(self.poses_2d_weights_chunks).to(dists.device).squeeze(-1)
                        dists = (dists * poses_2d_weights_all).sum(-1) / (poses_2d_weights_all.sum(-1) + 1e-9)
                    else:
                        dists = dists.mean(-1)
                    best_other_params['per_pose_2d_error'] = dists.detach().cpu().numpy()

                if self.poses_3d_chunks is not None:
                    dists = torch.linalg.norm(joints[:, self.mapper.smplx_idxs] - torch.cat(self.poses_3d_chunks).to(joints.device), dim=-1).mean(-1)
                    best_other_params['per_pose_3d_error'] = dists.detach().cpu().numpy()

        best_other_params['final_lr'] = {param_group['name']: param_group['lr'] for param_group in optimizer.param_groups}
        return best_smplx_params, best_other_params
