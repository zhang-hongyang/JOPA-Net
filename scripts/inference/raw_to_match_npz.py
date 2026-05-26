from pathlib import Path
import sys

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualizer import get_local
get_local.activate()

from glob import glob
import os
import sys
import cv2
import kornia as K
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from src.jopa import JOPA, opt_default_cfg
from gt_creation.fisheye2pinhole import Camera, FisheyePinholeConverter
from src.utils.plotting import make_matching_figure
from src.utils.dataset import read_megadepth_gray
# import open3d as o3d

import argparse
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

def reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0),
                                      height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def grid_show(to_shows, cols, save_dir):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    rows = (len(to_shows)-1) // cols + 1
    it = iter(to_shows)

    # 增大图像尺寸
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 6, rows * 6))

    # 如果只有一行或一列，需要将 axs 调整为二维数组
    if rows == 1:
        axs = np.expand_dims(axs, axis=0)
    if cols == 1:
        axs = np.expand_dims(axs, axis=1)

    for i in range(rows):
        for j in range(cols):
            try:
                image, title = next(it)
            except StopIteration:
                image = np.zeros_like(to_shows[0][0])
                title = 'pad'
            axs[i, j].imshow(image)
            # 隐藏轴线和刻度
            axs[i, j].axis('off')
            # 可选：调整或移除标题
            axs[i, j].set_title(title, fontsize=10)

    # 调整子图间距
    plt.subplots_adjust(wspace=0.05, hspace=0.05)

    # 不使用 tight_layout
    # plt.tight_layout()

    # 生成文件名并保存图片
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'grid_show.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def visualize_head(att_map, save_dir):
    fig, ax = plt.subplots()
    # Plot the heatmap
    im = ax.imshow(att_map)
    # Create colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    # 生成文件名并保存图片
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'visualize_head.png')
    plt.savefig(save_path)
    plt.close(fig)
    
def visualize_heads(att_map, cols, save_dir):
    to_shows = []
    att_map = att_map.squeeze()
    for i in range(att_map.shape[0]-1):
        to_shows.append((att_map[i], f'Head {i}'))
    average_att_map = att_map.mean(axis=0)
    to_shows.append((average_att_map, 'Head Average'))
    # 生成文件名并保存图片
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'visualize_heads.png')
    grid_show(to_shows, cols=cols, save_dir=save_dir)
    
def gray2rgb(image):
    return np.repeat(image[..., np.newaxis], 3, 2)
    
def cls_padding(image, mask, cls_weight, grid_size):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)
        
    image = np.array(image)

    H, W = image.shape[:2]
    delta_H = int(H / grid_size[0])
    delta_W = int(W / grid_size[1])
    
    padding_w = delta_W
    padding_h = H
    padding = np.ones_like(image) * 255
    padding = padding[:padding_h, :padding_w]
    
    padded_image = np.hstack((padding, image))
    padded_image = Image.fromarray(padded_image.astype('uint8'))
    draw = ImageDraw.Draw(padded_image)
    draw.text((int(delta_W / 4), int(delta_H / 4)), 'CLS', fill=(0, 0, 0))  # PIL.Image.size = (W,H) not (H,W)

    mask = mask / max(np.max(mask), cls_weight)
    cls_weight_normalized = cls_weight / max(np.max(mask), cls_weight)

    if len(padding.shape) == 3:
        padding = padding[:, :, 0]
        padding[:, :] = np.min(mask)
    mask_to_pad = np.ones((1, 1)) * cls_weight_normalized
    mask_to_pad = Image.fromarray(mask_to_pad)
    mask_to_pad = mask_to_pad.resize((delta_W, delta_H))
    mask_to_pad = np.array(mask_to_pad)

    padding[:delta_H, :delta_W] = mask_to_pad
    padded_mask = np.hstack((padding, mask))
    padded_mask = padded_mask
    
    meta_mask = np.zeros((padded_mask.shape[0], padded_mask.shape[1], 4))
    meta_mask[delta_H:, 0: delta_W, :] = 1 
    
    return padded_image, padded_mask, meta_mask
    
def visualize_grid_to_grid_with_cls(att_map, grid_index, image, grid_size=14, alpha=0.6, save_dir=None):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)
    
    attention_map = att_map[grid_index]
    cls_weight = attention_map[0]

    mask = attention_map[1:].reshape(grid_size[0], grid_size[1])
    mask = Image.fromarray(mask).resize(image.size)
    mask = np.array(mask)

    padded_image, padded_mask, meta_mask = cls_padding(image, mask, cls_weight, grid_size)
    
    if grid_index != 0:  # adjust grid_index since we pad our image
        grid_index = grid_index + (grid_index - 1) // grid_size[1]
        
    grid_image = highlight_grid(padded_image, [grid_index], (grid_size[0], grid_size[1] + 1))
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    fig.tight_layout()
    
    ax[0].imshow(grid_image)
    ax[0].axis('off')
    
    ax[1].imshow(grid_image)
    ax[1].imshow(padded_mask, alpha=alpha, cmap='rainbow')
    ax[1].imshow(meta_mask)
    ax[1].axis('off')
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'visualize_grid_to_grid_with_cls.png')
        plt.savefig(save_path)
        plt.close(fig)
    else:
        plt.show()
        
def visualize_grid_to_grid(att_map, grid_index, image, grid_size, alpha=0.6, save_dir=None):
    # 处理 grid_size 参数
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)
    
    # 检查图像格式，如果是 NumPy 数组，则进行转换
    if isinstance(image, np.ndarray):
        # 检查图像是否有 3 个通道
        if len(image.shape) == 3:
            # 将 BGR 转换为 RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # 转换为 PIL Image 对象
            image = Image.fromarray(image)
        else:
            # 灰度图像
            image = Image.fromarray(image)
    elif not isinstance(image, Image.Image):
        raise TypeError("参数 'image' 必须是 PIL Image 对象或 NumPy 数组。")
    
    # att_map_transposed = att_map.T
    H, W = att_map.shape
    
    # 高亮指定的网格单元
    grid_image = highlight_grid(image, [grid_index], grid_size)
    
    # 提取并处理注意力掩码
    mask = att_map[grid_index].reshape(grid_size[0], grid_size[1])
    mask = mask.cpu().numpy()
    mask = Image.fromarray(mask).resize(image.size, resample=Image.BILINEAR)
    mask = np.array(mask)
    
    # 创建可视化图像
    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    fig.tight_layout()
    
    # 绘制左侧子图：高亮网格的原始图像
    ax[0].imshow(grid_image)
    ax[0].axis('off')
    
    # 绘制右侧子图：叠加注意力热力图
    ax[1].imshow(grid_image)
    ax[1].imshow(mask / np.max(mask), alpha=alpha, cmap='rainbow')
    ax[1].axis('off')
    
    # 保存或显示结果
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'visualize_grid_to_grid.png')
        plt.savefig(save_path)
        plt.close(fig)
    else:
        plt.show()

def visualize_grid_to_grid_2(att_map, grid_index, image, image_2, grid_size, grid_size_2, alpha=0.6, save_dir=None):
    # 处理 grid_size 参数
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    # 将 BGR 转换为 RGB 并转为 PIL Image
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)
    image_2 = cv2.cvtColor(image_2, cv2.COLOR_BGR2RGB)
    image_2 = Image.fromarray(image_2)
    
    # 高亮指定的网格单元
    grid_image = highlight_grid(image, [grid_index], grid_size)
    
    # 提取并处理注意力掩码
    mask = att_map[grid_index].reshape(grid_size_2[0], grid_size_2[1])
    if torch.is_tensor(mask):
        mask = mask.cpu().numpy()
    mask = Image.fromarray(mask).resize(image_2.size, resample=Image.BILINEAR)
    mask = np.array(mask)
    
    # 创建可视化图像：用 gridspec_kw 控制子图间距，去掉 tight_layout
    fig, ax = plt.subplots(1, 2, figsize=(10, 7), gridspec_kw={'wspace': 0.02, 'hspace': 0.02})
    
    # 左侧：高亮网格的原始图像
    ax[0].imshow(grid_image)
    ax[0].axis('off')
    
    # 右侧：叠加注意力热力图
    ax[1].imshow(image_2)
    denom = np.max(mask) + 1e-9
    ax[1].imshow(mask / denom, alpha=alpha, cmap='rainbow')
    ax[1].axis('off')
    
    # 保存或显示结果（进一步压缩图像边缘留白）
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'visualize_grid_to_grid.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)
    else:
        plt.show()
        
def highlight_grid(image, grid_indexes, grid_size=14):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)
    
    W, H = image.size
    h = H / grid_size[0]
    w = W / grid_size[1]
    image = image.copy()
    for grid_index in grid_indexes:
        # x, y = np.unravel_index(grid_index, (grid_size[0], grid_size[1]))
        x = int(grid_index / grid_size[1])
        y = grid_index - x * grid_size[1]
        a = ImageDraw.ImageDraw(image)
        a.rectangle([(y * w, x * h), (y * w + w, x * h + h)], fill=None, outline='yellow', width=4)
    return image

def format_num(num):
    if num >= 1e6:
        return f"{num/1e6:.2f} M"
    elif num >= 1e3:
        return f"{num/1e3:.2f} K"
    else:
        return str(num)

def print_model_parameters(ckpt_path):
    """
    打印 PyTorch 检查点文件中所有权重的参数量和相关信息。

    参数：
        ckpt_path (str): 检查点文件的路径。
    """
    # 加载检查点
    checkpoint = torch.load(ckpt_path, map_location='cpu')

    # 提取模型的 state_dict
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        # 如果 checkpoint 本身就是 state_dict
        state_dict = checkpoint

    total_params = 0  # 初始化总参数量

    print("模型的参数信息：")
    print("-------------------------------")

    for param_name in state_dict:
        param = state_dict[param_name]
        param_size = param.size()    # 参数的形状
        param_count = param.numel()  # 参数的元素总数
        total_params += param_count

        # 打印每个参数的信息，使用格式化的参数量
        print(f"名称: {param_name}, 形状: {param_size}, 参数量: {format_num(param_count)}")

    print("-------------------------------")
    print(f"模型的总参数量: {format_num(total_params)}")

    return total_params  # 返回总参数量

def pad_to_multiple_of_32(img):
    """
    将图像的高度和宽度填充到32的倍数。
    支持灰度单通道图像和RGB三通道图像。

    参数：
        img (numpy.ndarray): 输入图像，形状可以是 (H, W) 或 (H, W, C)

    返回：
        img (numpy.ndarray): 填充后的图像
    """
    import numpy as np

    # 获取图像的高度和宽度
    H, W = img.shape[:2]
    multiple = 32
    pad_height = (multiple - H % multiple) % multiple
    pad_width = (multiple - W % multiple) % multiple

    if pad_height != 0 or pad_width != 0:
        # 构建填充参数，对于高度和宽度进行填充，其他维度不变
        padding = ((0, pad_height), (0, pad_width))
        if img.ndim > 2:
            # 对于通道维度，添加 (0, 0) 的填充
            padding += ((0, 0),) * (img.ndim - 2)
        img = np.pad(img, padding, mode='constant', constant_values=0)
    return img

def match_pair(matcher, image_pair, output_path, K0, K1, T0, T1):
    # The default config uses dual-softmax.
    # The outdoor and indoor models share the same config.
    # You can change the default values like thr and coarse_match_type.
    # ROI = [[470, 114], [485, 130]]

    opt_default_cfg['coarse']
    img0_pth, img1_pth = image_pair[0], image_pair[1]
    img0_raw_rgb = cv2.imread(img0_pth)
    img1_raw_rgb = cv2.imread(img1_pth)
    os.makedirs(output_path, exist_ok=True)
    img0_resized_path = os.path.join(output_path, 'image0_r.jpg')
    cv2.imwrite(img0_resized_path, img0_raw_rgb)
    img1_resized_path = os.path.join(output_path, 'image1_r.jpg')
    cv2.imwrite(img1_resized_path, img1_raw_rgb)
    img0, mask0, scale0  = read_megadepth_gray(img0_pth, 640, 8, True, None)
    img1, mask1, scale1  = read_megadepth_gray(img1_pth, 640, 8, True, None)
    img0 = img0.unsqueeze(0)
    img1 = img1.unsqueeze(0)

    device = torch.device('cpu')
    img0 = img0.to(device)
    img1 = img1.to(device)
    if mask0 is not None:
        mask0 = mask0.to(device)
    if mask1 is not None:
        mask1 = mask1.to(device)
    scale0 = scale0.to(device)
    scale1 = scale1.to(device)

    def convert_to_tensor(arr):
        return torch.from_numpy(np.array(arr)).float().to(device)
    K_mono = convert_to_tensor(K0)
    K_feye = convert_to_tensor(K1)
    #焦距及像主点乘以scale0
    K_mono[0, 0] *= scale0[0]
    K_mono[1, 1] *= scale0[1]
    K_mono[0, 2] *= scale0[0]
    K_mono[1, 2] *= scale0[1]
    K_feye[0, 0] *= scale1[0]
    K_feye[1, 1] *= scale1[1]
    K_feye[0, 2] *= scale1[0]
    K_feye[1, 2] *= scale1[1]

    T_mono = convert_to_tensor(T0)
    T_feye = convert_to_tensor(T1)
    # T_0to1 = torch.linalg.inv(T_feye) @ T_mono
    # T_0to1 = T_0to1[:4, :4].float()
    # T_1to0 = torch.linalg.inv(T_0to1)
    K_mono = K_mono.unsqueeze(0)
    K_feye = K_feye.unsqueeze(0)
    T_0to1 = T_mono.unsqueeze(0)
    T_1to0 = T_feye.unsqueeze(0)
    mask0 = mask0.unsqueeze(0)
    mask1 = mask1.unsqueeze(0)
    import torch.nn.functional as F
    mask0_downsampled = F.interpolate(mask0.unsqueeze(1).float(), scale_factor=1/8, mode='nearest').squeeze(1).long()
    mask1_downsampled = F.interpolate(mask1.unsqueeze(1).float(), scale_factor=1/8, mode='nearest').squeeze(1).long()
    scale0 = scale0.unsqueeze(0)
    scale1 = scale1.unsqueeze(0)
    batch = {'image0': img0, 'image1': img1, 'output_path': output_path, 
             'K0':K_mono, 'K1':K_feye, 'T_0to1':T_0to1, 'T_1to0':T_1to0, 
             'mask0':mask0_downsampled, 'mask1':mask1_downsampled, 'scale0':scale0, 'scale1':scale1}
    get_local.clear()
    with torch.no_grad():
        matcher(batch)
        mkpts0 = batch['mkpts0_f'].cpu().numpy()
        mkpts1 = batch['mkpts1_f'].cpu().numpy()
        mconf = batch['mconf'].cpu().numpy()

    #调用grad_cam函数可视化各个头的注意力图
    # grad_cam(batch, 'FullAttention.forward', output_path)

    #调用visualize_heads函数可视化各个头的注意力图
    cache = get_local.cache
    print(list(cache.keys()))
    attention_maps = cache['Attention.attention']
    attention_maps_transformed = [np.transpose(att_map, (0, 3, 2, 1)) for att_map in attention_maps]
    print(attention_maps_transformed[0].shape)
    print(attention_maps_transformed[1].shape)
    print(attention_maps_transformed[2].shape)
    print(attention_maps_transformed[3].shape)
    visualize_head(attention_maps_transformed[14][0,0], output_path)

    grid_col_num0 = int(img0.shape[3] / 8 / 4)
    grid_row_num0 = int(img0.shape[2] / 8 / 4)
    grid_size0 = (grid_row_num0, grid_col_num0)
    grid_index0 = grid_col_num0 * int( 88 / 8 / 4) + int(488 / 8 / 4) #天空
    # grid_index0 = grid_col_num0 * int(388 / 8 / 4) + int(488 / 8 / 4) #地面
    # grid_index0 = grid_col_num0 * int(288 / 8 / 4) + int(296 / 8 / 4) #车身
    grid_index0 = grid_col_num0 * int(310 / 8 / 4) + int(290 / 8 / 4) + 7 #锥桶

    attention_maps_transformed_converted = []
    for idx, tensor in enumerate(attention_maps_transformed):
        if isinstance(tensor, np.ndarray):
            tensor = torch.from_numpy(tensor).float()
        attention_maps_transformed_converted.append(tensor)

    attention_maps_transformed = attention_maps_transformed_converted

    padded_tensors = []
    target_height = 400
    target_width = 400

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for tensor in attention_maps_transformed:
        # 将张量移动到指定设备
        tensor = tensor.to(device)

        # 原始形状
        orig_height = tensor.shape[-2]
        orig_width = tensor.shape[-1]

        # 计算填充量
        pad_height = target_height - orig_height
        pad_top = 0
        pad_bottom = pad_height - pad_top

        pad_width = target_width - orig_width
        pad_left = 0
        pad_right = pad_width - pad_left

        pad = (pad_left, pad_right, pad_top, pad_bottom)

        # 填充
        tensor_padded = F.pad(tensor, pad, mode='constant', value=0)

        # 添加到列表（不要转换为 numpy.ndarray）
        padded_tensors.append(tensor_padded)

    # 将填充后的张量列表转换为一个张量
    attention_maps_transformed = torch.stack(padded_tensors)

    visualize_grid_to_grid(attention_maps_transformed[0][0,0,:,:], grid_index0, img0_raw_rgb, 
                            grid_size=grid_size0, alpha=0.6, save_dir=output_path)

    grid_col_num1 = int(img1.shape[3] / 8 / 4)
    grid_row_num1 = int(img1.shape[2] / 8 / 4)
    grid_size1 = (grid_row_num1, grid_col_num1)
    grid_index1 = grid_col_num1 * int(88 / 8 / 4 * grid_row_num1 / grid_row_num0) + int(488 / 8 / 4) #天空
    grid_index1 = grid_col_num1 * int(388 / 8  / 4* grid_row_num1 / grid_row_num0) + int(488 / 8 / 4) #地面
    # grid_index1 = grid_col_num1 * int(288 / 8  / 4* grid_row_num1 / grid_row_num0) + int(376 / 8 / 4) #车身    
    # grid_index1 = grid_col_num1 * int(288 / 8  / 4* grid_row_num1 / grid_row_num0) + int(512 / 8 / 4) #锥桶

    visualize_grid_to_grid(attention_maps_transformed[4][0,0,:,:], grid_index0, img0_raw_rgb, 
                        grid_size=grid_size0, alpha=0.6, save_dir=output_path)
    
    visualize_grid_to_grid(attention_maps_transformed[8][0,0,:,:], grid_index0, img0_raw_rgb, 
                    grid_size=grid_size0, alpha=0.6, save_dir=output_path)
    
    visualize_grid_to_grid(attention_maps_transformed[12][0,0,:,:], grid_index0, img0_raw_rgb, 
                    grid_size=grid_size0, alpha=0.6, save_dir=output_path)

    visualize_grid_to_grid_2(attention_maps_transformed[3][0,0,:,:], grid_index0, img0_raw_rgb, img1_raw_rgb, 
                        grid_size1, grid_size0, alpha=0.6, save_dir=output_path)

    visualize_grid_to_grid_2(attention_maps_transformed[7][0,0,:,:], grid_index0, img0_raw_rgb, img1_raw_rgb, 
                        grid_size1, grid_size0, alpha=0.6, save_dir=output_path)
    
    visualize_grid_to_grid_2(attention_maps_transformed[11][0,0,:,:], grid_index0, img0_raw_rgb, img1_raw_rgb, 
                        grid_size1, grid_size0, alpha=0.5, save_dir=output_path)

    # visualize_grid_to_grid_2(attention_maps_transformed[15][0,0,:,:], grid_index0, img0_raw_rgb, img1_raw_rgb, 
    #                     grid_size1, grid_size0, alpha=0.3, save_dir=output_path)

    # good_mconf_idx = np.argwhere(mconf > 0.8)
    # good_mkpts0 = mkpts0[good_mconf_idx, :][:, 0, :]
    # good_mkpts1 = mkpts1[good_mconf_idx, :][:, 0, :]
    # good_mconf = mconf[good_mconf_idx][:, 0]
    # # if len(good_mkpts0) <= sample_num:
    # #     sample_mkpts0 = good_mkpts0
    # #     sample_mkpts1 = good_mkpts1
    # #     sample_mconf = good_mconf

    # # else:
    # #     # sample_idx = farthest_point_sampling(np.expand_dims(mkpts0, axis=0), k=sample_num).squeeze(0)
    # #     sample_idx = farthest_point_sampling(np.expand_dims(good_mkpts0, axis=0), k=sample_num).squeeze(0)
    # #     sample_mkpts0 = good_mkpts0[sample_idx, :]
    # #     sample_mkpts1 = good_mkpts1[sample_idx, :]
    # #     sample_mconf = good_mconf[sample_idx]
    # sample_mkpts0 = good_mkpts0
    # sample_mkpts1 = good_mkpts1
    # sample_mconf = good_mconf
    # print(mkpts0.shape, mkpts1.shape, mconf.shape)

    # # Draw Sample from Good
    # sample_color = cm.jet(sample_mconf)
    # good_color = cm.jet(good_mconf)
    # # thr = 5e-4
    # # sample_color = error_colormap(sample_mconf, thr, alpha=0.3)

    # text = [
    #     'JOPA',
    #     'Matches: {}'.format(len(mkpts0)),
    #     'Good Matches: {}'.format(len(good_mkpts0)),
    # ]
    # fig = make_matching_figure(img0_raw_rgb, img1_raw_rgb, sample_mkpts0, sample_mkpts1, sample_color, text=text)
    # # fig = make_matching_figure(img0_raw, img1_raw, good_mkpts0, good_mkpts1, good_color, text=text, ROI=ROI)

    # img_name = os.path.basename(img0_pth)[:-4] + '-' + os.path.basename(img1_pth)[:-4] + '.jpg'
    # img_path = os.path.join(output_path, img_name)
    # plt.savefig(img_path)

    # pair_name = os.path.basename(img0_pth)[:-4] + '-' + os.path.basename(img1_pth)[:-4] + '.npz'
    # pair_path = os.path.join(output_path, pair_name)
    # np.savez(pair_path, pts0=mkpts0, pts1=mkpts1, confs=mconf)

    return mkpts0, mkpts1,  mconf

def resize_points(pts, img_shape, resized_shape):
    resized_pts = np.zeros_like(pts)
    resized_pts[:, 0] = pts[:, 0] * (resized_shape[0] / img_shape[0])
    resized_pts[:, 1] = pts[:, 1] * (resized_shape[1] / img_shape[1])
    return resized_pts


def draw_match(mono_img, feye_img, mono_pts, feye_pts, points3d, output_path, confs):
    # draw uv pts
    print(mono_pts.shape, feye_pts.shape)
    x1, x2 = 1787, 2077
    y1, y2 = 886, 1213
    # valid_idx = np.where((mono_pts[:, 0] > x1) & (mono_pts[:, 0] < x2) & (
    #         mono_pts[:, 1] > y1) & (mono_pts[:, 1] < y2))[0]
    # mono_pts = mono_pts[valid_idx]
    # feye_pts = feye_pts[valid_idx]
    # points3d = points3d[valid_idx]
    # roi_matches_num = len(mono_pts)
    # k1=1
    for i in range(len(mono_pts)):
        cv2.circle(mono_img, (int(mono_pts[i, 0]), int(mono_pts[i, 1])), 5, (0, 0, 255), -1)
        cv2.circle(feye_img, (int(feye_pts[i, 0]), int(feye_pts[i, 1])), 5, (0, 0, 255), -1)


    max_height = max(mono_img.shape[0], feye_img.shape[0])
    mono_width = mono_img.shape[1]
    feye_width = feye_img.shape[1]

    combined_img = np.zeros((max_height, mono_width + feye_width + 5, 3), dtype=np.uint8)

    feye_img_offset_x = int((max_height - feye_img.shape[0]) / 2)

    # copy mono_img
    combined_img[:mono_img.shape[0], :mono_img.shape[1]] = mono_img

    # copy feye_img
    combined_img[feye_img_offset_x:feye_img_offset_x + feye_img.shape[0], mono_img.shape[1] + 5:] = feye_img

    # draw line between two images
    line_color = (255, 0, 0)
    thickness = 5
    for i in range(len(mono_pts)):
        cv2.line(combined_img, (int(mono_pts[i, 0]), int(mono_pts[i, 1])), (int(feye_pts[i, 0] + mono_img.shape[1] + 5), int(feye_pts[i, 1] + feye_img_offset_x)), line_color, thickness)

    # show distance on line
    # distance = np.linalg.norm(points3d, axis=1)
    for i in range(len(points3d)):
        text_position = (int(mono_pts[i, 0]), int(mono_pts[i, 1]))
        # cv2.putText(combined_img, '{:.3f}'.format(distance[i]), text_position, cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
        cv2.putText(combined_img, '({:.1f}, {:.1f}, {:.1f}, conf: {:.1f})'.format(points3d[i, 0], points3d[i, 1], points3d[i, 2], confs[i]), text_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
    cv2.imwrite(output_path, combined_img)


def triangle_pair(mono_json, feye_json, data_dir, mono_path, feye_path, mono_pts, feye_pts, confs):
    sample_num = 30
    mono_cam = Camera(mono_json)
    feye_cam = Camera(feye_json, camera_model='fisheye')
    
    mono_P = np.matmul(mono_cam.K, mono_cam.vcs2ocam_rt)[:3, :]
    feye_P = np.matmul(feye_cam.K, feye_cam.vcs2ocam_rt)[:3, :]

    mono_img = cv2.imread(mono_path)
    feye_img = cv2.imread(feye_path)

    mono_img = cv2.resize(mono_img, (3840, 2160))
    feye_img = cv2.resize(feye_img, (1920, 1536))


    good_conf_idx = np.argwhere(confs > 0.8).reshape(-1)
    mono_pts = mono_pts[good_conf_idx, :]
    feye_pts = feye_pts[good_conf_idx, :]
    confs = confs[good_conf_idx]

    # if len(mono_pts) <= sample_num:
    #     mono_pts = mono_pts
    #     feye_pts = feye_pts
    #     confs = confs

    # else:
    #     sample_idx = farthest_point_sampling(np.expand_dims(mono_pts, axis=0), k=sample_num).squeeze(0)
    #     mono_pts = mono_pts[sample_idx, :]
    #     feye_pts = feye_pts[sample_idx, :]
    #     confs = confs[sample_idx]

    mono_pts = resize_points(mono_pts, (640, 480), (3840, 2160))
    feye_pts = resize_points(feye_pts, (640, 480), (1920, 1536))

    points4d = cv2.triangulatePoints(mono_P, feye_P, mono_pts.T, feye_pts.T)
    points3d = points4d[:3] / points4d[3]
    points3d = points3d.T

    match_filename = os.path.basename(mono_path)[:-4] + '-' + os.path.basename(feye_path)[:-4] + '.jpg'
    output_path = os.path.join(data_dir, 'triangle', match_filename.replace('.npz', '.jpg'))
    draw_match(mono_img, feye_img, mono_pts, feye_pts, points3d, output_path, confs)


def main_mega(root_dir):
    npz_dir = os.path.join(root_dir, 'megadepth_indices/scene_info_val_1500_no_sfm')
    root_dir = os.path.join(root_dir, 'megadepth_train')
    npz_files = sorted(glob(os.path.join(npz_dir, '*.npz')))
    match_output_path = os.environ.get("JOPA_MEGA_MATCH_OUTPUT", "dump/test_mega_jopa")
    if not os.path.exists(match_output_path):
        os.makedirs(match_output_path)
    print(f"NPZ目录: {npz_dir}")
    print(f"输出目录: {match_output_path}")

    matcher = JOPA(config=opt_default_cfg)
    ckpt_path = os.environ.get("JOPA_CKPT", str(PROJECT_ROOT / "weights/jopa_outdoor.ckpt"))
    print_model_parameters(ckpt_path)
    matcher.load_state_dict(torch.load(ckpt_path)['state_dict'])
    matcher = matcher.eval()

    for i, npz_path in enumerate(npz_files):
        data = np.load(npz_path, allow_pickle=True)
        scene_info = dict(data)
        pair_infos = scene_info['pair_infos']
        for pair_info in pair_infos:
            (idx0, idx1), overlap_score, _ = pair_info
            if scene_info['poses'][idx0] is not None and scene_info['poses'][idx1] is not None:
                img0_path = os.path.join(root_dir, scene_info['image_paths'][idx0])
                img1_path = os.path.join(root_dir, scene_info['image_paths'][idx1])
                K0 = scene_info['intrinsics'][idx0]
                K1 = scene_info['intrinsics'][idx1]
                T0 = scene_info['poses'][idx0]
                T1 = scene_info['poses'][idx1]
                T_0to1 = np.matmul(T1, np.linalg.inv(T0))[:4, :4]  # (4, 4)
                T_1to0 = np.linalg.inv(T_0to1)
                image_pair = [img0_path, img1_path]
                # 以图像名命名子文件夹
                subfolder_name = os.path.basename(img0_path).split('.')[0] + '_' + os.path.basename(img1_path).split('.')[0]
                subfolder_path = os.path.join(match_output_path, subfolder_name)
                os.makedirs(subfolder_path, exist_ok=True)
                print(f"处理: {img0_path}, {img1_path}，结果保存到: {subfolder_path}")
                mkpts0, mkpts1, mconf = match_pair(matcher, image_pair, subfolder_path, K0, K1, T_0to1, T_1to0)

def main_scan(root_dir):

    npz_dir = os.path.join(root_dir, 'scannet_indices/scene_data')
    intrinsic_path = os.path.join(root_dir, 'scannet_indices/intrinsics.npz')
    img_root = os.path.join(root_dir, 'scannet_test_1500')
    npz_files = sorted(glob(os.path.join(npz_dir, '*.npz')))
    match_output_path = os.environ.get("JOPA_SCANNET_MATCH_OUTPUT", "dump/test_scan_jopa")
    if not os.path.exists(match_output_path):
        os.makedirs(match_output_path)
    print(f"NPZ目录: {npz_dir}")
    print(f"输出目录: {match_output_path}")

    matcher = JOPA(config=opt_default_cfg)
    ckpt_path = os.environ.get("JOPA_CKPT", str(PROJECT_ROOT / "weights/jopa_outdoor.ckpt"))
    print_model_parameters(ckpt_path)
    matcher.load_state_dict(torch.load(ckpt_path)['state_dict'])
    matcher = matcher.eval()

    # 加载所有内参
    intrinsics = dict(np.load(intrinsic_path))

    def read_abs_pose(scene_name, name):
        pth = os.path.join(img_root, scene_name, 'pose', f'{name}.txt')
        # 这里假定 read_scannet_pose 返回 4x4 numpy 数组
        from src.utils.dataset import read_scannet_pose
        return read_scannet_pose(pth)

    def compute_rel_pose(scene_name, name0, name1):
        pose0 = read_abs_pose(scene_name, name0)
        pose1 = read_abs_pose(scene_name, name1)
        return np.matmul(pose1, np.linalg.inv(pose0))

    for npz_path in npz_files:
        data = np.load(npz_path, allow_pickle=True)
        scene_info = dict(data)
        names = scene_info['name']
        for idx in range(len(names)):
            scene_name, scene_sub_name, stem_name_0, stem_name_1 = names[idx]
            scene_name_str = f'scene{scene_name:04d}_{scene_sub_name:02d}'
            img0_path = os.path.join(img_root, scene_name_str, 'color', f'{stem_name_0}.jpg')
            img1_path = os.path.join(img_root, scene_name_str, 'color', f'{stem_name_1}.jpg')
            # 读取内参
            K0 = K1 = torch.tensor(intrinsics[scene_name_str].copy(), dtype=torch.float).reshape(3, 3)
            # 读取并计算相对位姿
            T_0to1 = torch.tensor(compute_rel_pose(scene_name_str, stem_name_0, stem_name_1), dtype=torch.float32)
            T_1to0 = T_0to1.inverse()
            # 以图像名命名子文件夹
            subfolder_name = f'{scene_name_str}_{stem_name_0}_{stem_name_1}'
            subfolder_path = os.path.join(match_output_path, subfolder_name)
            os.makedirs(subfolder_path, exist_ok=True)
            print(f"处理: {img0_path}, {img1_path}，结果保存到: {subfolder_path}")
            image_pair = [img0_path, img1_path]
            match_pair(matcher, image_pair, subfolder_path, K0, K1, T_0to1, T_1to0)

if __name__ == "__main__":
    import os
    root_dir = os.environ.get("JOPA_NPZ_ROOT", str(PROJECT_ROOT / "data/scannet"))
    last_dir = os.path.basename(os.path.normpath(root_dir)).lower()
    if last_dir == 'megadepth':
        print("检测到 megadepth 格式，执行 main_mega")
        main_mega(root_dir)
    elif last_dir == 'scannet':
        print("检测到 scannet 格式，执行 main_scan")
        main_scan(root_dir)
    else:
        raise ValueError(f"未知数据集类型: {last_dir}")
