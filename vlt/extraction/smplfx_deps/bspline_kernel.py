import torch
import torch.nn as nn
import numpy as np


def _build_calibrated_decoder(dim, stride):
    """
    Builds a B-Spline decoder that is NUMERICALLY CALIBRATED to ensure
    unity gain (Input 1.0 -> Output 1.0).
    Cardinal Cubic B-Spline. - uses 4 control points (degree 3). knots are spaced equally in time.
    The Basis Function B(t) is a bell-shaped curve defined piecewise over the range [−2,2]
    S(t)=∑_i P_i⋅ B(t - i)
    "fixed" basis guarantees that the output is a smooth function of the control points.
    """
    # 1. Use Symmetric Kernel Size (Odd number ensures perfect center)
    kernel_size = stride * 4 + 1
    
    # 2. Generate Theoretical Kernel
    t = torch.linspace(-2.0, 2.0, kernel_size)
    t_abs = torch.abs(t)
    y = torch.zeros_like(t)
    
    mask1 = t_abs <= 1
    y[mask1] = 2/3 - t_abs[mask1]**2 + 0.5 * t_abs[mask1]**3
    mask2 = (t_abs > 1) & (t_abs <= 2)
    y[mask2] = (2 - t_abs[mask2])**3 / 6
    
    # 3. Normalize for Discrete Partition of Unity
    # In a Transpose Conv, we need the sum of overlapping kernels to be 1.0.
    # The easiest way to fix this is to scale the kernel until the output magnitude matches.
    # We assume 'y * stride' is the rough scale, but we correct it below.
    y = y * stride 
    
    # CALIBRATION STEP:
    # Create a dummy layer and run 1.0 through it to measure the gain.
    dummy_layer = nn.ConvTranspose1d(1, 1, kernel_size, stride=stride, padding=2*stride, bias=False)
    dummy_layer.weight.data = y.view(1, 1, -1)
    
    with torch.no_grad():
        test_input = torch.ones(1, 1, 100) # Constant 1.0
        test_output = dummy_layer(test_input)
        # Measure the middle (steady state) value
        measured_gain = test_output[..., 50:80].mean().item()
    
    # Correction Factor
    correction = 1.0 / measured_gain
    y_calibrated = y * correction
    
    # 4. Create Real Layer
    # Padding = 2*stride ensures the output size is roughly Input * Stride
    layer = nn.ConvTranspose1d(dim, dim, kernel_size, stride=stride, 
                                groups=dim, padding=2*stride, bias=False)
    
    layer.weight.data = y_calibrated.view(1, 1, -1).repeat(dim, 1, 1)
    layer.weight.requires_grad = False
    return layer


class NeuralSplineFilterDecoder(nn.Module):
    def __init__(self, input_length, input_dim, chunk_size=10000, spacing=4, constraints=None, 
                 init_cp_params=None, init_params=None, apply_constraints_before_decode=True):
        super().__init__()
        
        self.input_length = input_length
        self.input_dim = input_dim
        self.spacing = spacing
        self.chunk_size = chunk_size
        self.apply_constraints_before_decode = apply_constraints_before_decode
        # if not apply_constraints_before_decode:
        #     print("SplineDecoder: Applying constraints AFTER decoding.")
        
        # 1. Calculation (Trust the Math, not the User arg)
        # We calculate exactly how many chunks cover the input_length
        self.total_knots = int(np.ceil(input_length / spacing)) + 1 
        self.knots_per_chunk = int(np.ceil(chunk_size / spacing))

        frames_per_chunk = self.knots_per_chunk * self.spacing
        self.num_chunks = int(np.ceil(self.input_length / frames_per_chunk))
        
        # print(f"SplineDecoder: Initialized {self.num_chunks} chunks for {self.total_knots} total knots.")

        # --- PREPARE INITIALIZATION DATA ---
        init_tensor = None
        
        if init_cp_params is not None:
            # User gave sparse knots
            init_tensor = init_cp_params
            if init_tensor.dim() == 2: init_tensor = init_tensor.permute(1, 0).unsqueeze(0)

        elif init_params is not None:
            # Ensure shape (1, D, T)
            if init_params.dim() == 2:
                x = init_params.permute(1, 0).unsqueeze(0)
            else:
                x = init_params

            # Sample signal at knot frames: 0, spacing, 2*spacing, ...
            indices = torch.arange(self.total_knots, device=x.device) * self.spacing
            indices = torch.clamp(indices, max=self.input_length - 1)
            init_tensor = x[..., indices.long()]

            # Analytical B-spline inversion: solve the tridiagonal system so the
            # B-spline exactly passes through the sampled values at knot frames.
            # At each interior knot k the calibrated decoder gives:
            #   (1/6)*P[k-1] + (2/3)*P[k] + (1/6)*P[k+1] = S[k]
            # => P[k-1] + 4*P[k] + P[k+1] = 6*S[k]
            # Velocity-extrapolation boundary padding makes the first/last frames
            # exactly interpolating, so boundary rows collapse to P[0]=S[0], P[K-1]=S[K-1].
            K = self.total_knots
            # if K > 2:
            if False:
                A = torch.zeros((K, K), device=x.device, dtype=x.dtype)
                inner = torch.arange(1, K - 1)
                A[inner, inner - 1] = 1.0
                A[inner, inner] = 4.0
                A[inner, inner + 1] = 1.0
                A[0, 0] = 1.0
                A[-1, -1] = 1.0

                F = init_tensor.squeeze(0).T  # (K, D)
                B_rhs = 6.0 * F
                B_rhs[0] = F[0]
                B_rhs[-1] = F[-1]

                P = torch.linalg.solve(A, B_rhs)  # (K, D)
                # alpha=0: control points = sampled values (no inversion).
                # For jittery input (e.g. warmup body_pose with no smoothness terms)
                # the inversion amplifies alternating jitter by up to 3x, causing
                # oscillation in the decoded sequence and large kinematic-chain errors.
                # With alpha=0 the B-spline naturally smooths the jitter at knot frames
                # via (F[k-1]+4F[k]+F[k+1])/6 ≈ F[k] for smooth data, so smooth
                # parameters (hands, face) are unaffected.
                alpha = 0.5
                P = alpha * P + (1.0 - alpha) * F
                init_tensor = P.T.unsqueeze(0)    # (1, D, K)

        # 2. HANDLE CONSTRAINTS (Inverse Sigmoid)
        self.with_constraints = constraints is not None
        if self.with_constraints:
            self.register_buffer('constraints_min', constraints[:,0].view(1, -1, 1))
            self.register_buffer('constraints_diff', (constraints[:,1] - constraints[:,0]).view(1, -1, 1))
            
            if init_tensor is not None:
                # Value -> Logit conversion logic is CORRECT.
                # It prevents the initialization from drifting when sigmoid is applied later.
                min_v = self.constraints_min
                diff_v = self.constraints_diff
                eps = 1e-6
                
                init_normalized = (init_tensor - min_v) / (diff_v + eps)
                init_normalized = torch.clamp(init_normalized, eps, 1.0 - eps)
                init_tensor = torch.log(init_normalized / (1.0 - init_normalized))
                print("SplineDecoder: Converted initialization data to Logit Space.")

        # 3. CREATE CHUNKS
        self.chunks = nn.ParameterList()
        
        for i in range(self.num_chunks):
            start_k = i * self.knots_per_chunk
            
            # --- Last chunk absorbs all remaining knots ---
            # This prevents creating a useless 1-knot chunk at the end of the video
            if i == self.num_chunks - 1:
                end_k = self.total_knots
            else:
                end_k = (i + 1) * self.knots_per_chunk
                
            size = end_k - start_k
            
            if size > 0:
                if init_tensor is not None:
                    # Clone is critical so gradients don't leak back to init_tensor
                    chunk_data = init_tensor[..., start_k:end_k].clone()
                    p = nn.Parameter(chunk_data)
                else:
                    p = nn.Parameter(torch.zeros(1, input_dim, size))
                self.chunks.append(p)

        self.decoder = _build_calibrated_decoder(input_dim, spacing)

    def forward(self, chunk_idx, **kwargs):
        if chunk_idx < 0 or chunk_idx >= len(self.chunks):
            raise ValueError(f"Chunk index {chunk_idx} out of bounds")

        # --- 1. Fetch & Stitch Knots ---
        core_knots = self.chunks[chunk_idx]
        
        # Why pad_k=2? 
        # Kernel size is 4*spacing. Radius is 2*spacing.
        # We need 2 knots of context to cover that radius.
        pad_k = 2 
        
        knots_to_decode = [core_knots]
        
        # Padding Logic (Correct B-Spline Boundary conditions)
        if chunk_idx > 0:
            # Detach: this chunk's backward must not double-update the previous chunk's
            # boundary knots (they were already updated when that chunk was optimized).
            knots_to_decode.insert(0, self.chunks[chunk_idx - 1][..., -pad_k:].detach())
        else:
            # knots_to_decode.insert(0, core_knots[..., :1].repeat(1, 1, pad_k)) # Clamp Start
            if core_knots.shape[-1] >= 2:
                p_0 = core_knots[..., 0:1]      # (1, D, 1)
                p_1 = core_knots[..., 1:2]      # (1, D, 1)
                slope = p_1 - p_0               # Velocity
                
                # Extrapolation Ramp: [1, 2] -> We want P_-1, P_-2
                ramp = torch.arange(1, pad_k + 1, device=core_knots.device).view(1, 1, -1)
                
                # Backwards: P_pad = P_0 - slope * ramp
                # Note: ramp is 1, 2. So we get P0-v, P0-2v. Correct.
                # We need to flip it so it connects: [P_-2, P_-1] -> [P_0...]
                padding = p_0 - (slope * ramp)
                padding = torch.flip(padding, dims=[-1]) 
                
                knots_to_decode.insert(0, padding)
            else:
                knots_to_decode.insert(0, core_knots[..., :1].repeat(1, 1, pad_k))

        if chunk_idx < len(self.chunks) - 1:
            # Detach: this chunk's backward must not update the next chunk's boundary
            # knots — those will receive their own gradient when that chunk is processed.
            knots_to_decode.append(self.chunks[chunk_idx + 1][..., :pad_k].detach())
        else:
            # knots_to_decode.append(core_knots[..., -1:].repeat(1, 1, pad_k)) # Clamp End
            # We must Extrapolate velocity forwards to avoid "Zero Velocity Wall"
            if core_knots.shape[-1] >= 2:
                p_last = core_knots[..., -1:]      # (1, D, 1)
                p_prev = core_knots[..., -2:-1]    # (1, D, 1)
                slope = p_last - p_prev            # Velocity
                
                # Extrapolation Ramp: [1, 2]
                ramp = torch.arange(1, pad_k + 1, device=core_knots.device).view(1, 1, -1)
                
                # Forwards: P_pad = P_last + slope * ramp
                padding = p_last + (slope * ramp)
                
                knots_to_decode.append(padding)
            else:
                knots_to_decode.append(core_knots[..., -1:].repeat(1, 1, pad_k))
            

        knots_window = torch.cat(knots_to_decode, dim=-1)

        # --- 2. Constraints ---
        if self.with_constraints and self.apply_constraints_before_decode:
            knots_window = torch.sigmoid(knots_window) * self.constraints_diff + self.constraints_min

        # --- 3. Decode ---
        # Output shape is approx: (Knots * Spacing)
        decoded_window = self.decoder(knots_window)
        
        # --- 4. Crop (The most important math) ---
        # We added 'pad_k' knots to the left. 
        # Since decoder is centered, we must trim exactly 'pad_k * spacing' frames.
        frames_to_crop_left = pad_k * self.spacing
        valid_length = core_knots.shape[-1] * self.spacing
        
        decoded_frames = decoded_window[..., frames_to_crop_left : frames_to_crop_left + valid_length]
        
        # --- 5. Global Boundary Safety ---
        # If the last chunk overshoots the original input_length, trim it.
        global_start_frame = chunk_idx * self.knots_per_chunk * self.spacing
        
        if global_start_frame + decoded_frames.shape[-1] > self.input_length:
             valid_len = self.input_length - global_start_frame
             decoded_frames = decoded_frames[..., :valid_len]

        assert len(decoded_frames) == 1
        if self.with_constraints and (not self.apply_constraints_before_decode):
            decoded_frames = torch.sigmoid(decoded_frames) * self.constraints_diff + self.constraints_min

        return decoded_frames.permute(0, 2, 1).squeeze(0), {}
