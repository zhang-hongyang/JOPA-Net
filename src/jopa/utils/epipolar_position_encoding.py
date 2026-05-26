"""
Epipolar Position Encoding (EpiPE): Replaces standard spatial RoPE with
epipolar-relative position encoding.

For each point p_i in image 0, its corresponding epipolar line l_i in image 1
defines a natural coordinate system: (d_along, d_perp) — distance along the
epipolar line and perpendicular distance from it.

This unifies "position encoding" and "epipolar masking" into a single mechanism.
"""

import math
import torch
import torch.nn as nn


class EpipolarPositionEncoding(nn.Module):
    """
    Epipolar-aware position encoding using RoPE on epipolar-relative coordinates.
    
    For cross-attention from image 0 → image 1:
        For each query point p_i in image 0, compute its epipolar line l_i in image 1.
        For each key point p_j in image 1, compute:
            d_along = signed distance along l_i
            d_perp  = signed distance perpendicular to l_i
        Then apply RoPE(d_along, d_perp).
    
    Falls back to standard spatial RoPE when no geometric information is available.
    """
    
    def __init__(self, d_model, max_shape=(256, 256), npe=None, ropefp16=True):
        super().__init__()
        self.d_model = d_model
        self.ropefp16 = ropefp16
        self.npe = npe
        
        # Standard spatial RoPE as fallback
        self._build_standard_rope(d_model, max_shape, npe, ropefp16)
        
        # Pre-compute div_term for dynamic epipolar encoding
        div_term = torch.exp(torch.arange(0, d_model // 4, 1).float() * 
                           (-math.log(10000.0) / (d_model // 4)))
        self.register_buffer('div_term', div_term, persistent=False)  # [C//4]
    
    def _build_standard_rope(self, d_model, max_shape, npe, ropefp16):
        """Build standard spatial RoPE buffers (used as fallback)."""
        i_position = torch.ones(max_shape).cumsum(0).float().unsqueeze(-1)
        j_position = torch.ones(max_shape).cumsum(1).float().unsqueeze(-1)
        
        if npe is not None:
            train_res_H, train_res_W, test_res_H, test_res_W = npe[0], npe[1], npe[2], npe[3]
            i_position = i_position * train_res_H / test_res_H
            j_position = j_position * train_res_W / test_res_W
        
        div_term = torch.exp(torch.arange(0, d_model // 4, 1).float() * 
                           (-math.log(10000.0) / (d_model // 4)))
        div_term = div_term[None, None, :]
        
        dtype = torch.float16 if ropefp16 else torch.float32
        sin = torch.zeros(*max_shape, d_model // 2, dtype=dtype)
        cos = torch.zeros(*max_shape, d_model // 2, dtype=dtype)
        
        sin_i = torch.sin(i_position * div_term)
        sin_j = torch.sin(j_position * div_term)
        cos_i = torch.cos(i_position * div_term)
        cos_j = torch.cos(j_position * div_term)
        
        if ropefp16:
            sin_i, sin_j = sin_i.half(), sin_j.half()
            cos_i, cos_j = cos_i.half(), cos_j.half()
        
        sin[:, :, 0::2] = sin_i
        sin[:, :, 1::2] = sin_j
        cos[:, :, 0::2] = cos_i
        cos[:, :, 1::2] = cos_j
        
        sin = sin.repeat_interleave(2, dim=-1)
        cos = cos.repeat_interleave(2, dim=-1)
        
        self.register_buffer('std_sin', sin.unsqueeze(0), persistent=False)
        self.register_buffer('std_cos', cos.unsqueeze(0), persistent=False)
    
    def _compute_epipolar_coords(self, F_mat, h_q, w_q, h_k, w_k, device):
        """
        Compute epipolar-relative coordinates for cross-attention.
        
        For each query point in (h_q, w_q), compute the epipolar line in (h_k, w_k),
        then compute (d_along, d_perp) for each key point.
        
        Args:
            F_mat: [N, 3, 3] fundamental matrix
            h_q, w_q: query spatial dimensions
            h_k, w_k: key spatial dimensions
            device: torch device
            
        Returns:
            d_along: [N, h_q*w_q, h_k*w_k] distance along epipolar line
            d_perp: [N, h_q*w_q, h_k*w_k] perpendicular distance to epipolar line
        """
        N = F_mat.shape[0]
        
        # Generate query grid
        yq = torch.arange(h_q, device=device, dtype=torch.float32)
        xq = torch.arange(w_q, device=device, dtype=torch.float32)
        yyq, xxq = torch.meshgrid(yq, xq, indexing='ij')
        pts_q = torch.stack([xxq, yyq, torch.ones_like(xxq)], dim=-1).reshape(-1, 3)  # [Nq, 3]
        
        # Generate key grid
        yk = torch.arange(h_k, device=device, dtype=torch.float32)
        xk = torch.arange(w_k, device=device, dtype=torch.float32)
        yyk, xxk = torch.meshgrid(yk, xk, indexing='ij')
        pts_k = torch.stack([xxk, yyk, torch.ones_like(xxk)], dim=-1).reshape(-1, 3)  # [Nk, 3]
        
        # Compute epipolar lines: l = F * p_q, shape [N, 3, Nq]
        lines = F_mat @ pts_q.T.unsqueeze(0).expand(N, -1, -1)  # [N, 3, Nq]
        
        # Line direction: perpendicular to (a, b) → direction = (b, -a)
        a = lines[:, 0, :]  # [N, Nq]
        b = lines[:, 1, :]  # [N, Nq]
        c = lines[:, 2, :]  # [N, Nq]
        
        line_norm = torch.sqrt(a**2 + b**2 + 1e-8)  # [N, Nq]
        
        # For each key point, compute signed perpendicular distance
        # d_perp = (a*xk + b*yk + c) / sqrt(a^2 + b^2)
        # shape: [N, Nq, Nk]
        numerator = a.unsqueeze(-1) * pts_k[:, 0].unsqueeze(0).unsqueeze(0) + \
                    b.unsqueeze(-1) * pts_k[:, 1].unsqueeze(0).unsqueeze(0) + \
                    c.unsqueeze(-1)  # [N, Nq, Nk]
        d_perp = numerator / line_norm.unsqueeze(-1)  # [N, Nq, Nk]
        
        # For d_along: project key point onto epipolar line direction
        # Line direction = (b, -a) / norm
        # Reference point on line: closest point to origin = (-ac, -bc, a^2+b^2) / (a^2+b^2)
        # d_along = dot(p_k - ref, line_dir)
        ref_x = -a * c / (line_norm**2 + 1e-8)  # [N, Nq]
        ref_y = -b * c / (line_norm**2 + 1e-8)  # [N, Nq]
        
        dir_x = b / line_norm  # [N, Nq]
        dir_y = -a / line_norm  # [N, Nq]
        
        dx = pts_k[:, 0].unsqueeze(0).unsqueeze(0) - ref_x.unsqueeze(-1)  # [N, Nq, Nk]
        dy = pts_k[:, 1].unsqueeze(0).unsqueeze(0) - ref_y.unsqueeze(-1)  # [N, Nq, Nk]
        
        d_along = dx * dir_x.unsqueeze(-1) + dy * dir_y.unsqueeze(-1)  # [N, Nq, Nk]
        
        return d_along, d_perp
    
    def forward_standard(self, x):
        """Standard spatial RoPE (fallback)."""
        return (x * self.std_cos[:, :x.size(1), :x.size(2), :]) + \
               (self.rotate_half(x) * self.std_sin[:, :x.size(1), :x.size(2), :])
    
    def forward_epipolar(self, q, k, F_mat, h_q, w_q, h_k, w_k):
        """
        Apply epipolar position encoding to query and key tensors.
        
        Instead of absolute (i,j) coordinates, uses (d_along, d_perp) relative 
        to epipolar lines.
        
        Args:
            q: [N, h_q, w_q, C] query tensor
            k: [N, h_k, w_k, C] key tensor
            F_mat: [N, 3, 3] fundamental matrix (from query image to key image)
            h_q, w_q: query spatial dims
            h_k, w_k: key spatial dims
            
        Returns:
            q_enc: [N, h_q, w_q, C] encoded query (uses standard spatial RoPE)
            k_enc: [N, h_k, w_k, C] encoded key (uses epipolar-relative RoPE)
        """
        # Query always uses standard spatial encoding
        q_enc = self.forward_standard(q)
        
        # Key uses epipolar-relative encoding
        device = k.device
        N = k.shape[0]
        C = k.shape[-1]
        
        # Compute epipolar coordinates
        d_along, d_perp = self._compute_epipolar_coords(
            F_mat, h_q, w_q, h_k, w_k, device
        )  # [N, Nq, Nk]
        
        # For simplicity in the current architecture, we compute average epipolar
        # coordinates for each key position (averaged over all query positions).
        # This gives each key a "typical" epipolar coordinate.
        d_along_avg = d_along.mean(dim=1)  # [N, Nk]
        d_perp_avg = d_perp.abs().mean(dim=1)  # [N, Nk] — use abs for perpendicular
        
        # Apply RoPE with (d_along, d_perp) as the two coordinate axes
        div_term = self.div_term.to(device)  # [C//4]
        
        d_along_avg = d_along_avg.unsqueeze(-1)  # [N, Nk, 1]
        d_perp_avg = d_perp_avg.unsqueeze(-1)  # [N, Nk, 1]
        
        dtype = torch.float16 if self.ropefp16 else torch.float32
        sin_enc = torch.zeros(N, h_k * w_k, C // 2, dtype=dtype, device=device)
        cos_enc = torch.zeros(N, h_k * w_k, C // 2, dtype=dtype, device=device)
        
        sin_along = torch.sin(d_along_avg * div_term)  # [N, Nk, C//4]
        sin_perp = torch.sin(d_perp_avg * div_term)  # [N, Nk, C//4]
        cos_along = torch.cos(d_along_avg * div_term)
        cos_perp = torch.cos(d_perp_avg * div_term)
        
        if self.ropefp16:
            sin_along, sin_perp = sin_along.half(), sin_perp.half()
            cos_along, cos_perp = cos_along.half(), cos_perp.half()
        
        sin_enc[:, :, 0::2] = sin_along
        sin_enc[:, :, 1::2] = sin_perp
        cos_enc[:, :, 0::2] = cos_along
        cos_enc[:, :, 1::2] = cos_perp
        
        sin_enc = sin_enc.repeat_interleave(2, dim=-1)  # [N, Nk, C]
        cos_enc = cos_enc.repeat_interleave(2, dim=-1)
        
        # Reshape key: [N, h_k, w_k, C] → [N, Nk, C]
        k_flat = k.reshape(N, -1, C)
        k_enc = k_flat * cos_enc + self.rotate_half(k_flat) * sin_enc
        k_enc = k_enc.reshape(N, h_k, w_k, C)
        
        return q_enc, k_enc
    
    def rotate_half(self, x):
        x = x.unflatten(-1, (-1, 2))
        x1, x2 = x.unbind(dim=-1)
        return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)
