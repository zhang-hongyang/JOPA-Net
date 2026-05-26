"""
GeoHead: Predicts the Essential Matrix E from dual-image global features.
Part of the GeoFormer (Geometry-as-Attention) framework.

The predicted E is differentiable and embedded into the cross-attention kernel,
enabling end-to-end gradient flow from matching loss through geometric constraints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeoHead(nn.Module):
    """
    Predicts Essential Matrix E from global features of two images.
    
    E_hat = GeoHead(GPool(f0), GPool(f1)) ∈ R^{3x3}
    
    The predicted E is enforced to satisfy the rank-2 constraint via SVD projection.
    """
    
    def __init__(self, d_model=256, hidden_dim=512):
        super().__init__()
        self.d_model = d_model
        
        # Global feature pooling is done externally (adaptive avg pool)
        # MLP: maps concatenated global features to 9 elements of E
        self.mlp = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, 9),
        )
        
        # Learnable scale parameter γ for balancing appearance vs geometry
        self.gamma = nn.Parameter(torch.tensor(0.1))
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _project_to_essential(self, E_raw):
        """
        Project raw 3x3 matrix to valid Essential matrix via SVD.
        E must have singular values [σ, σ, 0].
        
        Args:
            E_raw: [N, 3, 3] raw predicted matrix
        Returns:
            E: [N, 3, 3] valid Essential matrix
        """
        # Batched CUDA SVD is not implemented for fp16 in some torch builds.
        # Compute projection in fp32 for numerical stability, then cast back.
        in_dtype = E_raw.dtype
        E_raw_fp32 = E_raw.float()
        U, S, Vh = torch.linalg.svd(E_raw_fp32)
        # Enforce rank-2 constraint: set smallest singular value to 0
        # and make the other two equal (average them)
        s_mean = (S[:, 0] + S[:, 1]) / 2  # [N]
        S_new = torch.stack([s_mean, s_mean, torch.zeros_like(s_mean)], dim=-1)  # [N, 3]
        E = U * S_new.unsqueeze(-2) @ Vh
        return E.to(dtype=in_dtype)
    
    def forward(self, feat0, feat1):
        """
        Args:
            feat0: [N, C, H0, W0] feature map of image 0
            feat1: [N, C, H1, W1] feature map of image 1
        Returns:
            E_hat: [N, 3, 3] predicted Essential matrix (differentiable)
            gamma: scalar, learnable scale parameter
        """
        # Global average pooling
        g0 = feat0.mean(dim=(-2, -1))  # [N, C]
        g1 = feat1.mean(dim=(-2, -1))  # [N, C]
        
        # Concatenate and predict
        g = torch.cat([g0, g1], dim=-1)  # [N, 2C]
        e_vec = self.mlp(g)  # [N, 9]
        E_raw = e_vec.reshape(-1, 3, 3)  # [N, 3, 3]
        
        # Project to valid Essential matrix
        E_hat = self._project_to_essential(E_raw)
        
        return E_hat, self.gamma


def compute_geometric_attention_bias(E_hat, K0, K1, h0, w0, h1, w1, gamma, scale0, scale1, device):
    """
    Compute the geometric attention bias from predicted Essential matrix.
    
    S_geo(i,j) = -|p_hat_i^T * E * p_hat_j| (negative epipolar distance)
    
    This serves as a continuous, differentiable replacement for the hard binary mask.
    
    Args:
        E_hat: [N, 3, 3] predicted Essential matrix
        K0: [N, 3, 3] intrinsics of image 0
        K1: [N, 3, 3] intrinsics of image 1
        h0, w0: height and width of coarse feature map 0
        h1, w1: height and width of coarse feature map 1
        gamma: learnable scale parameter
        scale0: [N, 2] scale factors for image 0
        scale1: [N, 2] scale factors for image 1
        device: torch device
    Returns:
        geo_bias: [N, h0*w0, h1*w1] geometric attention bias (continuous)
    """
    N = E_hat.shape[0]
    
    # Generate pixel grids for both feature maps (in feature-map coordinates)
    y0 = torch.arange(h0, device=device, dtype=torch.float32)
    x0 = torch.arange(w0, device=device, dtype=torch.float32)
    yy0, xx0 = torch.meshgrid(y0, x0, indexing='ij')
    pts0 = torch.stack([xx0, yy0, torch.ones_like(xx0)], dim=-1)  # [h0, w0, 3]
    pts0_flat = pts0.reshape(-1, 3)  # [h0*w0, 3]
    
    y1 = torch.arange(h1, device=device, dtype=torch.float32)
    x1 = torch.arange(w1, device=device, dtype=torch.float32)
    yy1, xx1 = torch.meshgrid(y1, x1, indexing='ij')
    pts1 = torch.stack([xx1, yy1, torch.ones_like(xx1)], dim=-1)  # [h1, w1, 3]
    pts1_flat = pts1.reshape(-1, 3)  # [h1*w1, 3]
    
    geo_biases = []
    for b in range(N):
        # Scale pixel coordinates back to image coordinates, then normalize
        # Feature map coords → image coords → normalized camera coords
        K0_b = K0[b].clone()  # [3, 3]
        K1_b = K1[b].clone()  # [3, 3]
        
        # Adjust K for feature map resolution
        s0 = scale0[b] if scale0 is not None else torch.ones(2, device=device)
        s1 = scale1[b] if scale1 is not None else torch.ones(2, device=device)
        
        K0_adj = K0_b.clone()
        K0_adj[0, 0] /= s0[0]; K0_adj[0, 2] /= s0[0]
        K0_adj[1, 1] /= s0[1]; K0_adj[1, 2] /= s0[1]
        
        K1_adj = K1_b.clone()
        K1_adj[0, 0] /= s1[0]; K1_adj[0, 2] /= s1[0]
        K1_adj[1, 1] /= s1[1]; K1_adj[1, 2] /= s1[1]
        
        # Convert to normalized camera coordinates: p_hat = K^{-1} * p
        K0_inv = torch.linalg.inv(K0_adj)  # [3, 3]
        K1_inv = torch.linalg.inv(K1_adj)  # [3, 3]
        
        p_hat0 = (K0_inv @ pts0_flat.T).T  # [h0*w0, 3]
        p_hat1 = (K1_inv @ pts1_flat.T).T  # [h1*w1, 3]
        
        # Compute epipolar distance: d(i,j) = |p_hat_i^T * E * p_hat_j|
        # E * p_hat_j → epipolar lines in image 0 coords
        E_b = E_hat[b]  # [3, 3]
        Ep1 = (E_b @ p_hat1.T)  # [3, h1*w1]
        
        # p_hat_i^T * (E * p_hat_j) 
        numerator = p_hat0 @ Ep1  # [h0*w0, h1*w1]
        
        # Normalize by line norm for Sampson-like distance
        line_norm = torch.sqrt(Ep1[0]**2 + Ep1[1]**2 + 1e-8)  # [h1*w1]
        epipolar_dist = numerator.abs() / line_norm.unsqueeze(0)  # [h0*w0, h1*w1]
        
        # Geometric bias: negative distance (closer to epipolar line → higher score)
        geo_bias_b = -epipolar_dist  # [h0*w0, h1*w1]
        geo_biases.append(geo_bias_b)
    
    geo_bias = torch.stack(geo_biases, dim=0)  # [N, h0*w0, h1*w1]
    
    # Scale by learnable parameter
    return gamma * geo_bias
