"""
Epipolar Self-Consistency (ESC) Loss: Self-supervised geometric loss that
enforces the predicted matches to be consistent with the Essential matrix
they themselves imply.

This enables training without GT pose annotations.

Loss = weighted_sampson_error + β * pose_supervision_loss (when GT available)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ESCLoss(nn.Module):
    """
    Epipolar Self-Consistency Loss.
    
    Given predicted matches {(p_i, p_j, c_ij)}, estimates F via differentiable
    weighted DLT and penalizes Sampson distance of matches under the estimated F.
    """
    
    def __init__(self, config):
        super().__init__()
        self.esc_weight = config.get('esc_weight', 0.1)
        self.pose_weight = config.get('pose_weight', 0.5)
        self.min_matches = 8  # Minimum matches needed for DLT
    
    def weighted_eight_point(self, pts0, pts1, weights):
        """
        Differentiable weighted 8-point algorithm for Fundamental matrix estimation.
        
        Args:
            pts0: [M, 2] matched points in image 0
            pts1: [M, 2] matched points in image 1  
            weights: [M] confidence weights
        Returns:
            F: [3, 3] estimated Fundamental matrix
        """
        M = pts0.shape[0]
        
        # Normalize points for numerical stability
        mean0 = (pts0 * weights.unsqueeze(-1)).sum(0) / (weights.sum() + 1e-8)
        mean1 = (pts1 * weights.unsqueeze(-1)).sum(0) / (weights.sum() + 1e-8)
        
        pts0_c = pts0 - mean0
        pts1_c = pts1 - mean1
        
        scale0 = torch.sqrt(torch.tensor(2.0, device=pts0.device)) / (torch.sqrt((pts0_c**2).sum(-1) * weights).sum() / (weights.sum() + 1e-8) + 1e-8)
        scale1 = torch.sqrt(torch.tensor(2.0, device=pts1.device)) / (torch.sqrt((pts1_c**2).sum(-1) * weights).sum() / (weights.sum() + 1e-8) + 1e-8)
        
        pts0_n = pts0_c * scale0
        pts1_n = pts1_c * scale1
        
        # Build normalization transforms
        T0 = torch.eye(3, device=pts0.device, dtype=pts0.dtype)
        T0[0, 0], T0[1, 1] = scale0, scale0
        T0[0, 2], T0[1, 2] = -mean0[0] * scale0, -mean0[1] * scale0
        
        T1 = torch.eye(3, device=pts1.device, dtype=pts1.dtype)
        T1[0, 0], T1[1, 1] = scale1, scale1
        T1[0, 2], T1[1, 2] = -mean1[0] * scale1, -mean1[1] * scale1
        
        # Build the A matrix for DLT: each row is [x1*x0, x1*y0, x1, y1*x0, y1*y0, y1, x0, y0, 1]
        x0, y0 = pts0_n[:, 0], pts0_n[:, 1]
        x1, y1 = pts1_n[:, 0], pts1_n[:, 1]
        
        A = torch.stack([
            x1 * x0, x1 * y0, x1,
            y1 * x0, y1 * y0, y1,
            x0, y0, torch.ones_like(x0)
        ], dim=-1)  # [M, 9]
        
        # Apply weights
        W = torch.diag(weights)  # [M, M]
        Aw = W @ A  # [M, 9]
        
        # Solve via SVD of A^T W A (force fp32 for CUDA SVD compatibility)
        in_dtype = A.dtype
        AtWA = (A.T @ Aw).float()  # [9, 9]
        _, _, Vh = torch.linalg.svd(AtWA)
        f_vec = Vh[-1]  # last row of V^H = smallest singular vector
        
        F_est = f_vec.reshape(3, 3)
        
        # Enforce rank-2 constraint
        U, S, Vh2 = torch.linalg.svd(F_est)
        S_new = torch.diag(torch.stack([S[0], S[1], torch.zeros_like(S[2])]))
        F_est = U @ S_new @ Vh2
        
        # Denormalize
        F_est = T1.T @ F_est @ T0
        
        # Normalize F so that ||F||_F = 1
        F_est = F_est / (torch.norm(F_est) + 1e-8)
        F_est = F_est.to(dtype=in_dtype)
        
        return F_est
    
    def sampson_distance(self, pts0, pts1, F):
        """
        Compute Sampson distance (first-order approximation to geometric error).
        
        Args:
            pts0: [M, 2] points in image 0
            pts1: [M, 2] points in image 1
            F: [3, 3] Fundamental matrix
        Returns:
            dist: [M] Sampson distances
        """
        # Homogeneous coordinates
        ones = torch.ones(pts0.shape[0], 1, device=pts0.device, dtype=pts0.dtype)
        p0h = torch.cat([pts0, ones], dim=-1)  # [M, 3]
        p1h = torch.cat([pts1, ones], dim=-1)  # [M, 3]
        
        # Epipolar lines
        Fp0 = (F @ p0h.T).T  # [M, 3] — lines in image 1
        Ftp1 = (F.T @ p1h.T).T  # [M, 3] — lines in image 0
        
        # Algebraic error
        p1Fp0 = (p1h * Fp0).sum(dim=-1)  # [M]
        
        # Sampson denominator
        denom = Fp0[:, 0]**2 + Fp0[:, 1]**2 + Ftp1[:, 0]**2 + Ftp1[:, 1]**2
        
        # Sampson distance
        dist = p1Fp0**2 / (denom + 1e-8)
        
        return dist
    
    def pose_loss(self, E_hat, data):
        """
        Supervised pose loss when GT is available.
        Compares predicted E with GT E derived from T_0to1.
        
        Args:
            E_hat: [N, 3, 3] predicted Essential matrix
            data: dict containing 'T_0to1', 'K0', 'K1'
        Returns:
            loss: scalar pose loss
        """
        if 'T_0to1' not in data:
            return torch.tensor(0.0, device=E_hat.device)
        
        N = E_hat.shape[0]
        losses = []
        
        for b in range(N):
            T = data['T_0to1'][b]  # [4, 4]
            R_gt = T[:3, :3]
            t_gt = T[:3, 3]
            
            # GT Essential matrix: E = [t]_x * R
            tx = torch.zeros(3, 3, device=t_gt.device, dtype=t_gt.dtype)
            tx[0, 1] = -t_gt[2]; tx[0, 2] = t_gt[1]
            tx[1, 0] = t_gt[2]; tx[1, 2] = -t_gt[0]
            tx[2, 0] = -t_gt[1]; tx[2, 1] = t_gt[0]
            E_gt = tx @ R_gt
            
            # Normalize both
            E_gt_n = E_gt / (torch.norm(E_gt) + 1e-8)
            E_hat_n = E_hat[b] / (torch.norm(E_hat[b]) + 1e-8)
            
            # L2 loss (up to sign ambiguity)
            loss_pos = (E_hat_n - E_gt_n).pow(2).sum()
            loss_neg = (E_hat_n + E_gt_n).pow(2).sum()
            losses.append(torch.min(loss_pos, loss_neg))
        
        return torch.stack(losses).mean()
    
    def forward(self, data, E_hat=None):
        """
        Compute ESC loss.
        
        Args:
            data: dict with matching results and camera params
            E_hat: [N, 3, 3] predicted Essential matrix (optional)
        Returns:
            loss_dict: dict with loss components
        """
        device = data['image0'].device
        loss_dict = {}
        
        # 1. ESC self-consistency loss from predicted matches
        if 'mkpts0_f' in data and data['mkpts0_f'].shape[0] >= self.min_matches:
            pts0 = data['mkpts0_f']  # [M, 2]
            pts1 = data['mkpts1_f']  # [M, 2]
            conf = data['mconf']  # [M]
            
            # Normalize confidence to weights
            weights = torch.clamp(conf, min=1e-4)
            weights = weights / (weights.sum() + 1e-8)
            
            # Estimate F from matches
            F_est = self.weighted_eight_point(pts0, pts1, weights)
            
            # Compute Sampson distance
            sampson_d = self.sampson_distance(pts0, pts1, F_est)
            
            # Weighted mean Sampson distance
            loss_esc = (conf * sampson_d).sum() / (conf.sum() + 1e-8)
            loss_dict['loss_esc'] = loss_esc * self.esc_weight
        else:
            loss_dict['loss_esc'] = torch.tensor(0.0, device=device)
        
        # 2. Pose supervision loss (when GT available and E_hat predicted)
        if E_hat is not None and 'T_0to1' in data:
            loss_pose = self.pose_loss(E_hat, data)
            loss_dict['loss_pose'] = loss_pose * self.pose_weight
        else:
            loss_dict['loss_pose'] = torch.tensor(0.0, device=device)
        
        return loss_dict
