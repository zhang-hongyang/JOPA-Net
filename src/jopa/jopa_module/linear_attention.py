"""
Linear Transformer proposed in "Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"
Modified from: https://github.com/idiap/fast-transformers/blob/master/fast_transformers/attention/linear_attention.py
"""

import torch
from torch.nn import Module
import torch.nn.functional as F
from einops.einops import rearrange
from visualizer import get_local
from src.utils.plotting import *

if hasattr(F, 'scaled_dot_product_attention'):
    FLASH_AVAILABLE = False
    from torch.backends.cuda import sdp_kernel
else:
    FLASH_AVAILABLE = False

def crop_feature_epip(query, key, value, x_mask, source_mask, epip_mask, geo_bias=None):
    mask_h0, mask_w0, mask_h1, mask_w1 = x_mask[0].sum(-2)[0], x_mask[0].sum(-1)[0], source_mask[0].sum(-2)[0], source_mask[0].sum(-1)[0]
    query = query[:, :mask_h0, :mask_w0, :]
    key = key[:, :mask_h1, :mask_w1, :]
    value = value[:, :mask_h1, :mask_w1, :]
    h0w0 = query.size(1) * query.size(2)
    h1w1 = key.size(1) * key.size(2)
    epip_mask = epip_mask[:, :h0w0, :h1w1]
    if geo_bias is not None:
        geo_bias = geo_bias[:, :h0w0, :h1w1]
    return query, key, value, epip_mask, mask_h0, mask_w0, geo_bias

def crop_feature(query, key, value, x_mask, source_mask):
    mask_h0, mask_w0, mask_h1, mask_w1 = x_mask[0].sum(-2)[0], x_mask[0].sum(-1)[0], source_mask[0].sum(-2)[0], source_mask[0].sum(-1)[0]
    query = query[:, :mask_h0, :mask_w0, :]
    key = key[:, :mask_h1, :mask_w1, :]
    value = value[:, :mask_h1, :mask_w1, :]
    return query, key, value, mask_h0, mask_w0

def pad_feature(m, mask_h0, mask_w0, x_mask):
    bs, L, H, D = m.size()
    m = m.view(bs, mask_h0, mask_w0, H, D)
    if mask_h0 != x_mask.size(-2):
        m = torch.cat([m, torch.zeros(m.size(0), x_mask.size(-2)-mask_h0, x_mask.size(-1), H, D, device=m.device, dtype=m.dtype)], dim=1)
    elif mask_w0 != x_mask.size(-1):
        m = torch.cat([m, torch.zeros(m.size(0), x_mask.size(-2), x_mask.size(-1)-mask_w0, H, D, device=m.device, dtype=m.dtype)], dim=2)
    return m

class Attention(Module):
    def __init__(self, no_flash=False, nhead=8, dim=256, fp32=False):
        super().__init__()
        self.flash = FLASH_AVAILABLE and not no_flash
        self.nhead = nhead
        self.dim = dim
        self.fp32 = fp32
        
    # def attention(self, query, key, value, q_mask=None, kv_mask=None):
    #     assert q_mask is None and kv_mask is None, "Not support generalized attention mask yet."
    #     if self.flash and not self.fp32:
    #         args = [x.contiguous() for x in [query, key, value]]
    #         with sdp_kernel(enable_math= False, enable_flash= True, enable_mem_efficient= False):
    #             out = F.scaled_dot_product_attention(*args)
    #     elif self.flash:
    #         args = [x.contiguous() for x in [query, key, value]]
    #         out = F.scaled_dot_product_attention(*args)
    #     else:
    #         QK = torch.einsum("nlhd,nshd->nlsh", query, key)
    
    #         # Compute the attention and the weighted average
    #         softmax_temp = 1. / query.size(3)**.5  # sqrt(D)
    #         A = torch.softmax(softmax_temp * QK, dim=2)

    #         out = torch.einsum("nlsh,nshd->nlhd", A, value)
    #     return out

    @get_local('attn_map')
    def attention(self, query, key, value, epip_mask=None, geo_bias=None, q_mask=None, kv_mask=None):
        assert q_mask is None and kv_mask is None, "Not support generalized attention mask yet."
        
        # 计算QK矩阵（统一使用[N, L, H, D]格式）
        QK = torch.einsum("nlhd,nshd->nlsh", query, key)

        # GeoFormer: 应用几何注意力偏置（连续可微，替代硬掩码）
        if geo_bias is not None:
            # geo_bias: [N, L, S] — continuous geometric attention bias
            if geo_bias.dim() == 2:
                geo_bias = geo_bias.unsqueeze(0)
            H = QK.size(-1)
            geo_bias_expanded = geo_bias.unsqueeze(-1).expand(-1, -1, -1, H)  # [N, L, S, H]
            geo_bias_expanded = geo_bias_expanded.to(QK.device).type_as(QK)
            QK = QK + geo_bias_expanded

        if epip_mask is not None and geo_bias is None:
            # 原始硬掩码逻辑（仅在无geo_bias时使用，作为后备方案）
            if epip_mask.dim() == 2:
                epip_mask = epip_mask.unsqueeze(0)
            elif epip_mask.dim() == 3:
                pass
            else:
                raise ValueError("epip_mask 应为 2D 或 3D 张量，形状为 [N, Lq, Sk]")
            
            H = QK.size(-1)
            epip_mask = epip_mask.unsqueeze(-1)
            epip_mask = epip_mask.expand(-1, -1, -1, H)
            epip_mask = epip_mask.to(QK.device).type_as(QK)
            QK = QK.masked_fill(epip_mask == 0, -65504.0)
        
        softmax_temp = 1. / (query.size(-1) ** 0.5)
        A = torch.softmax(softmax_temp * QK, dim=2)
        attn_map = A
        out = torch.einsum("nlsh,nshd->nlhd", A, value)
        
        return out

    def _forward(self, query, key, value, q_mask=None, kv_mask=None, epip_mask=None, geo_bias=None):
        if q_mask is not None and epip_mask is not None:
            query, key, value, epip_mask, mask_h0, mask_w0, geo_bias = crop_feature_epip(query, key, value, q_mask, kv_mask, epip_mask, geo_bias)
        if q_mask is not None and epip_mask is None:
            query, key, value, mask_h0, mask_w0 = crop_feature(query, key, value, q_mask, kv_mask)
            if geo_bias is not None:
                # Keep geo-bias aligned with cropped valid tokens when padded masks are used.
                h0w0 = query.size(1) * query.size(2)
                h1w1 = key.size(1) * key.size(2)
                geo_bias = geo_bias[:, :h0w0, :h1w1]

        if self.flash:
            query, key, value = map(lambda x: rearrange(x, 'n h w (nhead d) -> n nhead (h w) d', nhead=self.nhead, d=self.dim), [query, key, value])
        else:
            query, key, value = map(lambda x: rearrange(x, 'n h w (nhead d) -> n (h w) nhead d', nhead=self.nhead, d=self.dim), [query, key, value])

        m = self.attention(query, key, value, epip_mask=epip_mask, geo_bias=geo_bias, q_mask=None, kv_mask=None)

        if self.flash:
            m = rearrange(m, 'n nhead L d -> n L nhead d', nhead=self.nhead, d=self.dim)

        if q_mask is not None:
            m = pad_feature(m, mask_h0, mask_w0, q_mask)
        
        return m
    
    def forward(self, query, key, value, q_mask=None, kv_mask=None, epip_mask=None, geo_bias=None):
        """ Multi-head scaled dot-product attention, a.k.a full attention.
        Args:
            if FLASH_AVAILABLE: # pytorch scaled_dot_product_attention
                queries: [N, H, L, D]
                keys: [N, H, S, D]
                values: [N, H, S, D]
            else:
                queries: [N, L, H, D]
                keys: [N, S, H, D]
                values: [N, S, H, D]
            q_mask: [N, L]
            kv_mask: [N, S]
            geo_bias: [N, L, S] geometric attention bias (continuous, differentiable)
        Returns:
            queried_values: (N, L, H, D)
        """
        bs = query.size(0)
        m_list = []
        for i in range(bs):
            gb_i = geo_bias[i:i+1] if geo_bias is not None else None
            if epip_mask is None:
                m_list.append(self._forward(query[i:i+1], key[i:i+1], value[i:i+1], q_mask=q_mask[i:i+1], 
                                        kv_mask=kv_mask[i:i+1], geo_bias=gb_i))
            else:
                m_list.append(self._forward(query[i:i+1], key[i:i+1], value[i:i+1], q_mask=q_mask[i:i+1], 
                                            kv_mask=kv_mask[i:i+1], epip_mask=epip_mask[i:i+1], geo_bias=gb_i))
        m = torch.cat(m_list, dim=0)
        return m