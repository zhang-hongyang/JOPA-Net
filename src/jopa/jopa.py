import torch
import torch.nn as nn
from einops.einops import rearrange

from .backbone import build_backbone
from .jopa_module import LocalFeatureTransformer, FinePreprocess, GeoHead, compute_geometric_attention_bias
from .utils.coarse_matching import CoarseMatching
from .utils.fine_matching import FineMatching
from ..utils.misc import detect_NaN
from .utils.geometry import *
from ..utils.plotting import *

from loguru import logger

def reparameter(matcher):
    module = matcher.backbone.layer0
    if hasattr(module, 'switch_to_deploy'):
        module.switch_to_deploy()
    for modules in [matcher.backbone.layer1, matcher.backbone.layer2, matcher.backbone.layer3]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    for modules in [matcher.fine_preprocess.layer2_outconv2, matcher.fine_preprocess.layer1_outconv2]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    return matcher

class JOPA(nn.Module):
    def __init__(self, config, profiler=None):
        super().__init__()
        # Misc
        self.config = config
        self.profiler = profiler

        # Modules
        self.backbone = build_backbone(config)            
        self.jopa_coarse = LocalFeatureTransformer(config)
        self.coarse_matching = CoarseMatching(config['match_coarse'])
        self.fine_preprocess = FinePreprocess(config)
        self.fine_matching = FineMatching(config)
        
        # GeoFormer: GeoHead for predicting Essential matrix
        self.use_geoformer = config.get('use_geoformer', False)
        if self.use_geoformer:
            d_model = config['coarse']['d_model']
            self.geo_head = GeoHead(d_model=d_model, hidden_dim=d_model * 2)

    def forward(self, data):
        """ 
        Update:
            data (dict): {
                'image0': (torch.Tensor): (N, 1, H, W)
                'image1': (torch.Tensor): (N, 1, H, W)
                'mask0' (optional): (torch.Tensor): (N, H, W), '0' indicates a padded position
                'mask1' (optional): (torch.Tensor): (N, H, W)
            }
        """
        # 1. 提取局部特征
        data.update({
            'bs': data['image0'].size(0),
            'hw0_i': data['image0'].shape[2:], 
            'hw1_i': data['image1'].shape[2:]
        })

        if data['hw0_i'] == data['hw1_i']:  # 更快且 BN 收敛更好
            ret_dict = self.backbone(torch.cat([data['image0'], data['image1']], dim=0))
            feats_c = ret_dict['feats_c']
            data.update({
                'feats_x2': ret_dict['feats_x2'],
                'feats_x1': ret_dict['feats_x1'],
            })
            feat_c0, feat_c1 = feats_c.split(data['bs'])
        else:  # 处理不同输入尺寸
            ret_dict0 = self.backbone(data['image0'])
            ret_dict1 = self.backbone(data['image1'])
            feat_c0 = ret_dict0['feats_c']
            feat_c1 = ret_dict1['feats_c']
            data.update({
                'feats_x2_0': ret_dict0['feats_x2'],
                'feats_x1_0': ret_dict0['feats_x1'],
                'feats_x2_1': ret_dict1['feats_x2'],
                'feats_x1_1': ret_dict1['feats_x1'],
            })

        mul = self.config['resolution'][0] // self.config['resolution'][1]
        data.update({
            'hw0_c': feat_c0.shape[2:], 
            'hw1_c': feat_c1.shape[2:],
            'hw0_f': [feat_c0.shape[2] * mul, feat_c0.shape[3] * mul],
            'hw1_f': [feat_c1.shape[2] * mul, feat_c1.shape[3] * mul]
        })

        # 可视化代码块（output_path 由外部通过 data 字典传入，这里不强制设置）
        data.setdefault('output_path', None)
        # if not self.training and 'output_path' in data and data['output_path'] is not None:
        #     # 确定保存图像的路径
        #     image_save_dir = data['output_path'] 
        #     os.makedirs(image_save_dir, exist_ok=True)
        #     # 保存原始图像
        #     save_image(data['image0_color'], os.path.join(image_save_dir, 'image0_r.jpg'))
        #     save_image(data['image1_color'], os.path.join(image_save_dir, 'image1_r.jpg'))
        #     # 保存特征图
        #     save_feature_map(feat_c0, os.path.join(image_save_dir, 'feat_c0.jpg'))
        #     save_feature_map(feat_c1, os.path.join(image_save_dir, 'feat_c1.jpg'))
        #     # save_feature_map_gray(feats_x1_0, os.path.join(image_save_dir, 'feats_x1_0.jpg'))
        #     # save_feature_map_gray(feat_f1, os.path.join(image_save_dir, 'feat_f1.jpg'))

        # 2. 计算粗粒度的对极几何掩膜
        mask_c0 = mask_c1 = None  # mask 在训练中是有用的
        if 'mask0' in data:
            mask_c0, mask_c1 = data['mask0'], data['mask1']
        
        # GeoFormer: 使用可微的几何注意力偏置替代硬掩码
        geo_bias0 = geo_bias1 = None
        epipolar_mask0 = epipolar_mask1 = None
        
        if self.use_geoformer and 'K0' in data and 'K1' in data:
            # 从特征中预测 Essential 矩阵
            E_hat, gamma = self.geo_head(feat_c0, feat_c1)
            data['E_hat'] = E_hat  # 保存用于后续 ESC loss
            data['geo_gamma'] = gamma
            
            h0, w0 = feat_c0.shape[2], feat_c0.shape[3]
            h1, w1 = feat_c1.shape[2], feat_c1.shape[3]
            
            scale = self.config['resolution'][0] * 4  # coarse scale
            N = feat_c0.shape[0]
            device = feat_c0.device
            
            scale0 = data.get('scale0', torch.ones(N, 2, device=device)) * scale
            scale1 = data.get('scale1', torch.ones(N, 2, device=device)) * scale
            
            # 计算连续可微的几何注意力偏置
            geo_bias0 = compute_geometric_attention_bias(
                E_hat, data['K0'], data['K1'], h0, w0, h1, w1, gamma, scale0, scale1, device
            )
            # 反向: E^T 用于 1→0 的方向
            geo_bias1 = compute_geometric_attention_bias(
                E_hat.transpose(-2, -1), data['K1'], data['K0'], h1, w1, h0, w0, gamma, scale1, scale0, device
            )
        elif data.get('use_epipolar_mask', True):
            # 回退到原始硬掩码
            epipolar_mask0, epipolar_mask1 = compute_coarse_epipolar_mask(data, scale=8*4, w=1)

        # if not self.training and 'output_path' in data and data['output_path'] is not None:
        # # if True:
        #     image_save_dir_epip = data['output_path']
        #     image0 = data['image0_color'][0]  # 取第一个样本，形状为 [C, H_img0, W_img0]
        #     image1 = data['image1_color'][0]  # 形状为 [C, H_img1, W_img1]

        #     # 将图像从张量转换为 NumPy 数组，并转为 [H_img, W_img, C] 格式
        #     image0_np = image0.cpu().numpy()
        #     image1_np = image1.cpu().numpy()
            
        #     compute_and_draw_epilines_with_camera_params(data, image_save_dir_epip)
        #     # compute_and_draw_epilines(data, image_save_dir)

        #     mask0_flat = mask_c0.view(1, -1)  # [N, L=H0*W0]
        #     mask1_flat = mask_c1.view(1, -1)  # [N, S=H1*W1]
            
        #     # 计算联合mask矩阵 [N, 1, L, S]
        #     joint_mask = torch.einsum("bl,bs->bls", mask0_flat, mask1_flat)
        #     # epipolar_mask = epipolar_mask & joint_mask

        #     visualize_mask(epipolar_mask0[0], os.path.join(image_save_dir_epip,'epipolar_mask[0].jpg'), 'epipolar_mask')
        #     # visualize_epipolar_mask(epipolar_mask0[0], image0_np, image1_np, os.path.join(image_save_dir_epip, 'epipolar_mask.jpg'))
        #     visualize_patch_correspondence(epipolar_mask0[0], image0_np, image1_np, (250, 150, 32, 32), os.path.join(image_save_dir_epip, 'patch_correspondence.jpg'))        
        
        # 3. 粗粒度 JOPA 模块
        feat_c0, feat_c1 = self.jopa_coarse(feat_c0, feat_c1, mask_c0, mask_c1, epipolar_mask0, epipolar_mask1, geo_bias0, geo_bias1)
        feat_c0 = rearrange(feat_c0, 'n c h w -> n (h w) c')
        feat_c1 = rearrange(feat_c1, 'n c h w -> n (h w) c')
        
        # 混合精度训练期间检测 NaN
        if self.config['replace_nan'] and (torch.any(torch.isnan(feat_c0)) or torch.any(torch.isnan(feat_c1))):
            detect_NaN(feat_c0, feat_c1)
        
        # 4. 进行粗粒度匹配
        self.coarse_matching(
            feat_c0, feat_c1, data,
            mask_c0=mask_c0.view(mask_c0.size(0), -1) if mask_c0 is not None else mask_c0,
            mask_c1=mask_c1.view(mask_c1.size(0), -1) if mask_c1 is not None else mask_c1
        )

        # 防止混合精度训练期间的浮点数溢出
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** 0.5, [feat_c0, feat_c1])

        # 5. 细粒度的精炼
        feat_f0_unfold, feat_f1_unfold = self.fine_preprocess(feat_c0, feat_c1, data)
        
        # 混合精度训练期间检测 NaN
        if self.config['replace_nan'] and (
            torch.any(torch.isnan(feat_f0_unfold)) or torch.any(torch.isnan(feat_f1_unfold))
        ):
            detect_NaN(feat_f0_unfold, feat_f1_unfold)
        
        del feat_c0, feat_c1, mask_c0, mask_c1

        # 6. 进行细粒度匹配
        self.fine_matching(feat_f0_unfold, feat_f1_unfold, data)

        # 给 data
        # if not self.training and 'output_path' in data and data['output_path'] is not None:
        # # if not self.training:
        #     # visualize_matches(data, data['output_path'] , 0.3)
        #     visualize_matches_vertical(data, data['output_path'] , 0.3)
        #     # visualize_matches_vertical_points_paircolor(data, data['output_path'] , 0.8)
        #     # 可视化细粒度匹配结果
        #     # plot_refinement_arrows_on_image1(data, data['output_path'] )
        #     # plot_refinement_points_on_image1(data, data['output_path'] )


    # def forward(self, data):
    #     """ 
    #     Update:
    #         data (dict): {
    #             'image0': (torch.Tensor): (N, 1, H, W)
    #             'image1': (torch.Tensor): (N, 1, H, W)
    #             'mask0'(optional) : (torch.Tensor): (N, H, W) '0' indicates a padded position
    #             'mask1'(optional) : (torch.Tensor): (N, H, W)
    #         }
    #     """
    #     # 引入测量时间的上下文管理器
    #     import time
    #     import torch
    #     from contextlib import contextmanager

    #     @contextmanager
    #     def measure_time(name):
    #         torch.cuda.synchronize()
    #         start = time.perf_counter()
    #         yield
    #         torch.cuda.synchronize()
    #         end = time.perf_counter()
    #         print(f"{name} took {end - start:.6f} seconds")

    #     # 1. Local Feature CNN
    #     data.update({
    #         'bs': data['image0'].size(0),
    #         'hw0_i': data['image0'].shape[2:], 'hw1_i': data['image1'].shape[2:]
    #     })

    #     if data['hw0_i'] == data['hw1_i']:  # faster & better BN convergence
    #         with measure_time('self.backbone (concat)'):
    #             ret_dict = self.backbone(torch.cat([data['image0'], data['image1']], dim=0))
    #             feats_c = ret_dict['feats_c']
    #             data.update({
    #                 'feats_x2': ret_dict['feats_x2'],
    #                 'feats_x1': ret_dict['feats_x1'],
    #             })
    #             (feat_c0, feat_c1) = feats_c.split(data['bs'])
    #     else:  # handle different input shapes
    #         with measure_time('self.backbone (image0)'):
    #             ret_dict0 = self.backbone(data['image0'])
    #         with measure_time('self.backbone (image1)'):
    #             ret_dict1 = self.backbone(data['image1'])
    #         feat_c0 = ret_dict0['feats_c']
    #         feat_c1 = ret_dict1['feats_c']
    #         data.update({
    #             'feats_x2_0': ret_dict0['feats_x2'],
    #             'feats_x1_0': ret_dict0['feats_x1'],
    #             'feats_x2_1': ret_dict1['feats_x2'],
    #             'feats_x1_1': ret_dict1['feats_x1'],
    #         })

    #     mul = self.config['resolution'][0] // self.config['resolution'][1]
    #     data.update({
    #         'hw0_c': feat_c0.shape[2:], 'hw1_c': feat_c1.shape[2:],
    #         'hw0_f': [feat_c0.shape[2] * mul, feat_c0.shape[3] * mul] ,
    #         'hw1_f': [feat_c1.shape[2] * mul, feat_c1.shape[3] * mul]
    #     })

    #     # 可视化代码块
    #     if not self.training and 'output_path' in data and data['output_path'] is not None:
    #         # 确定保存图像的路径
    #         image_save_dir = data['output_path'] 
    #         os.makedirs(image_save_dir, exist_ok=True)
    #         # 保存原始图像
    #         save_image(data['image0'], os.path.join(image_save_dir, 'image0.jpg'), mean, std)
    #         save_image(data['image1'], os.path.join(image_save_dir, 'image1.jpg'), mean, std)
    #         # 保存特征图
    #         save_feature_map(feat_c0, os.path.join(image_save_dir, 'feat_c0.jpg'))
    #         save_feature_map(feat_c1, os.path.join(image_save_dir, 'feat_c1.jpg'))
    #         # save_feature_map_gray(feats_x1_0, os.path.join(image_save_dir, 'feats_x1_0.jpg'))
    #         # save_feature_map_gray(feat_f1, os.path.join(image_save_dir, 'feat_f1.jpg'))

    #     # 2. coarse-level jopa module
    #     mask_c0 = mask_c1 = None  # mask is useful in training
    #     if 'mask0' in data:
    #         # mask_c0, mask_c1 = data['mask0'].flatten(-2), data['mask1'].flatten(-2)
    #         mask_c0, mask_c1 = data['mask0'], data['mask1']
    #         # 如果需要下采样 mask，可以在这里添加代码

    #     with measure_time('compute_coarse_epipolar_mask'):
    #         epipolar_mask = compute_coarse_epipolar_mask(data, scale=8*4)

    #     if not self.training and 'output_path' in data and data['output_path'] is not None:
    #     # if True:
    #         image_save_dir_epip = "epip_test"
    #         image0 = data['image0'][0]  # 取第一个样本，形状为 [C, H_img0, W_img0]
    #         image1 = data['image1'][0]  # 形状为 [C, H_img1, W_img1]

    #         # 将图像从张量转换为 NumPy 数组，并转为 [H_img, W_img, C] 格式
    #         image0_np = image0.permute(1, 2, 0).cpu().numpy()
    #         image1_np = image1.permute(1, 2, 0).cpu().numpy()
            
    #         compute_and_draw_epilines_with_camera_params(data, image_save_dir_epip)
    #         # compute_and_draw_epilines(data, image_save_dir)

    #         mask0_flat = mask_c0.view(1, -1)  # [N, L=H0*W0]
    #         mask1_flat = mask_c1.view(1, -1)  # [N, S=H1*W1]
            
    #         # 计算联合mask矩阵 [N, 1, L, S]
    #         joint_mask = torch.einsum("bl,bs->bls", mask0_flat, mask1_flat)
    #         # epipolar_mask = epipolar_mask & joint_mask

    #         visualize_mask(epipolar_mask[0], os.path.join(image_save_dir_epip,'epipolar_mask[0].jpg'), 'epipolar_mask')
    #         visualize_epipolar_mask(epipolar_mask[0], image0_np, image1_np, os.path.join(image_save_dir_epip, 'epipolar_mask.jpg'))
    #         visualize_patch_correspondence(epipolar_mask[0], image0_np, image1_np, (250, 150, 32, 32), os.path.join(image_save_dir_epip, 'patch_correspondence.jpg'))
        
    #     with measure_time('self.jopa_coarse'):
    #         feat_c0, feat_c1 = self.jopa_coarse(feat_c0, feat_c1, mask_c0, mask_c1, epipolar_mask)

    #     feat_c0 = rearrange(feat_c0, 'n c h w -> n (h w) c')
    #     feat_c1 = rearrange(feat_c1, 'n c h w -> n (h w) c')
        
    #     # detect NaN during mixed precision training
    #     if self.config['replace_nan'] and (torch.any(torch.isnan(feat_c0)) or torch.any(torch.isnan(feat_c1))):
    #         detect_NaN(feat_c0, feat_c1)
        
    #     # 3. match coarse-level
    #     with measure_time('self.coarse_matching'):
    #         self.coarse_matching(feat_c0, feat_c1, data, 
    #                                 mask_c0=mask_c0.view(mask_c0.size(0), -1) if mask_c0 is not None else mask_c0, 
    #                                 mask_c1=mask_c1.view(mask_c1.size(0), -1) if mask_c1 is not None else mask_c1
    #                                 )

    #     # prevent fp16 overflow during mixed precision training
    #     feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1]**.5,
    #                     [feat_c0, feat_c1])

    #     # 4. fine-level refinement
    #     with measure_time('self.fine_preprocess'):
    #         feat_f0_unfold, feat_f1_unfold = self.fine_preprocess(feat_c0, feat_c1, data)
        
    #     # detect NaN during mixed precision training
    #     if self.config['replace_nan'] and (torch.any(torch.isnan(feat_f0_unfold)) or torch.any(torch.isnan(feat_f1_unfold))):
    #         detect_NaN(feat_f0_unfold, feat_f1_unfold)
        
    #     del feat_c0, feat_c1, mask_c0, mask_c1

    #     # 5. match fine-level
    #     with measure_time('self.fine_matching'):
    #         self.fine_matching(feat_f0_unfold, feat_f1_unfold, data)

    #     if not self.training and 'output_path' in data and data['output_path'] is not None:
    #         visualize_matches(data, image_save_dir, 0.8)
    #         # plot_refinement_arrows_on_image1(data, image_save_dir)
    #         plot_refinement_points_on_image1(data, image_save_dir)

    def load_state_dict(self, state_dict, *args, **kwargs):
        for k in list(state_dict.keys()):
            if k.startswith('matcher.'):
                state_dict[k.replace('matcher.', '', 1)] = state_dict.pop(k)
        return super().load_state_dict(state_dict, *args, **kwargs)
