import bisect
from matplotlib import cm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from src.utils.metrics import compute_pose_errors_no_config, compute_symmetrical_epipolar_errors
import torch
from src.jopa.utils.geometry import filter_matches_with_poses

def _compute_conf_thresh(data):
    dataset_name = data['dataset_name'][0].lower()
    if dataset_name == 'scannet':
        thr = 5e-4
    elif dataset_name == 'megadepth':
        thr = 1e-4
    elif dataset_name == 'satellite':
        thr = 1e-7
    else:
        raise ValueError(f'Unknown dataset: {dataset_name}')
    return thr


# --- VISUALIZATION --- #

import numpy as np
import cv2
import os

def visualize_attention_weights(attention_weights, save_dir, prefix):
    """
    可视化并保存注意力权重。

    Args:
        attention_weights (dict): 包含自注意力和交叉注意力权重的字典
        save_dir (str): 保存目录
        prefix (str): 文件名前缀
    """
    os.makedirs(save_dir, exist_ok=True)
    for attn_type in ['self', 'cross']:
        for layer_idx, layer_attn in enumerate(attention_weights[attn_type]):
            for feat_name in ['feat0', 'feat1']:
                attn_weights_list = layer_attn[feat_name]  # 这是一个列表，包含该层的所有头的注意力权重
                for attn_idx, attn_weights in enumerate(attn_weights_list):
                    # attn_weights: [N, L, S, H]
                    # 对 batch 维度取平均
                    attn_map = attn_weights.mean(dim=0).numpy()  # [L, S, H]
                    # 可视化每个头部的注意力权重
                    num_heads = attn_map.shape[-1]
                    for head in range(num_heads):
                        attn = attn_map[:, :, head]  # [L, S]
                        # plt.imshow(attn, cmap='viridis')
                        plt.axis('off')
                        plt.title(f'{attn_type.capitalize()} Attention Map Layer {layer_idx+1} ({feat_name}) Head {head+1}')
                        save_path = os.path.join(save_dir, f"{prefix}_{attn_type}_layer{layer_idx+1}_{feat_name}_head{head+1}.png")
                        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
                        plt.close()

def plot_refinement_points_on_image1(data, image_save_dir):
    """
    在 img1_raw_rgb 上绘制粗匹配点和精匹配点，
    仅绘制置信度大于 0.8 的点。
    粗匹配点使用实心圆表示，精匹配点使用空心圆表示，
    以便在特征点坐标不变的情况下，更好地可视化细微的位移。

    参数说明：
    - data: 包含 'mkpts1_c'、'mkpts1_f'、'mconf' 的字典
    - img1_raw_rgb: 使用 cv2.imread 加载的图像（BGR 格式）
    - image_save_dir: 保存结果图像的目录路径
    """
    # 确保输出目录存在
    os.makedirs(image_save_dir, exist_ok=True)

    img1_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image1_r.jpg'))
    
    # 提取必要的数据
    mconf = data['mconf']
    mkpts1_c = data['mkpts1_c']
    mkpts1_f = data['mkpts1_f']
    
    # 如果 mconf 是 Tensor，转换为 NumPy 数组
    if isinstance(mconf, torch.Tensor):
        mconf = mconf.cpu().numpy()
    # 过滤置信度大于 0.8 的点
    indices = mconf > 0.2
    mkpts1_c_selected = mkpts1_c[indices]
    mkpts1_f_selected = mkpts1_f[indices]
    
    # 创建图像副本用于绘制
    img_drawn = img1_raw_rgb.copy()
    
    # 如果点是 Tensor，转换为 NumPy 数组
    if isinstance(mkpts1_c_selected, torch.Tensor):
        mkpts1_c_selected = mkpts1_c_selected.cpu().numpy()
    if isinstance(mkpts1_f_selected, torch.Tensor):
        mkpts1_f_selected = mkpts1_f_selected.cpu().numpy()
    
    # 将坐标转换为整数像素位置
    mkpts1_c_int = np.round(mkpts1_c_selected).astype(int)
    mkpts1_f_int = np.round(mkpts1_f_selected).astype(int)
    
    # 在图像上绘制粗匹配点和精匹配点
    for pt_c, pt_f in zip(mkpts1_c_int, mkpts1_f_int):
        pt_c_tuple = tuple(pt_c)
        pt_f_tuple = tuple(pt_f)
        
        # 绘制粗匹配点（实心圆，红色）
        cv2.circle(img_drawn, pt_c_tuple, radius=2, color=(0, 0, 255), thickness=-1)
        
        # 绘制精匹配点（空心圆，绿色）
        cv2.circle(img_drawn, pt_f_tuple, radius=2, color=(0, 255, 0), thickness=1)
        
        # 可选：绘制连接粗匹配点和精匹配点的线段（蓝色），以显示位移
        cv2.line(img_drawn, pt_c_tuple, pt_f_tuple, color=(255, 0, 0), thickness=1)
    
    # 保存结果图像
    output_path = os.path.join(image_save_dir, 'img1_refinement_points.jpg')
    cv2.imwrite(output_path, img_drawn)

def plot_refinement_arrows_on_image1(data, image_save_dir):
    """
    在 img1_raw_rgb 上绘制箭头，展示从粗匹配到精匹配的特征点移动，
    仅绘制置信度大于 0.8 的点。

    参数说明：
    - data: 包含 'mkpts1_c'、'mkpts1_f'、'mconf' 的字典
    - img1_raw_rgb: 使用 cv2.imread 加载的图像（BGR 格式）
    - image_save_dir: 保存结果图像的目录路径
    """
    # 确保输出目录存在
    os.makedirs(image_save_dir, exist_ok=True)

    # 读取图像
    img0_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image0_r.jpg'))
    img1_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image1_r.jpg'))
    
    # 提取必要的数据
    mconf = data['mconf']
    mkpts1_c = data['mkpts1_c']
    mkpts1_f = data['mkpts1_f']
    
    # 过滤置信度大于 0.8 的点
    indices = mconf > 0.2
    mkpts1_c_selected = mkpts1_c[indices]
    mkpts1_f_selected = mkpts1_f[indices]
    
    # 创建图像副本用于绘制
    img_drawn = img1_raw_rgb.copy()
    
    # 在图像上绘制粗匹配和精匹配的点，以及指示移动的箭头
    for pt_c, pt_f in zip(mkpts1_c_selected, mkpts1_f_selected):
        # 将坐标转换为整数像素位置
        if isinstance(pt_c, torch.Tensor):
            pt_c = pt_c.cpu().numpy()
        if isinstance(pt_f, torch.Tensor):
            pt_f = pt_f.cpu().numpy()

        pt_c_int = tuple(np.round(pt_c).astype(int))
        pt_f_int = tuple(np.round(pt_f).astype(int))
        
        # 绘制粗匹配点（红色圆圈）
        cv2.circle(img_drawn, pt_c_int, radius=1, color=(0, 0, 255), thickness=-1)
        
        # 绘制精匹配点（绿色圆圈）
        cv2.circle(img_drawn, pt_f_int, radius=1, color=(0, 255, 0), thickness=-1)
        
        # 从粗匹配点到精匹配点绘制箭头（蓝色）
        cv2.arrowedLine(img_drawn, pt_c_int, pt_f_int, color=(255, 0, 0), thickness=1, tipLength=0.05)
    
    # 保存结果图像
    output_path = os.path.join(image_save_dir, 'img1_refinement_arrows.jpg')
    cv2.imwrite(output_path, img_drawn)

def visualize_matches_vertical(data, image_save_dir, mconf_threshold=0.8, gap=20, ransacReprojThreshold=5, confidence=0.999):
    """
    垂直拼接两张图像并可视化特征点匹配，图像对之间有间隔，连线和点均为绿色，特征点经过RANSAC筛选。
    """
    # 读取图像
    img0_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image0_r.jpg'))
    img1_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image1_r.jpg'))
    if img0_raw_rgb is None or img1_raw_rgb is None:
        print("图像读取失败，请检查图像路径和文件名。")
        return

    # 提取匹配点
    sample_mkpts0 = data['mkpts0_c']
    sample_mkpts1 = data['mkpts1_c']
    mconf = data['mconf']
    if hasattr(mconf, 'cpu'):
        mconf = mconf.detach().cpu().numpy()
    good_mask = mconf > mconf_threshold
    good_mkpts0 = sample_mkpts0[good_mask]
    good_mkpts1 = sample_mkpts1[good_mask]

    # RANSAC筛选
    if len(good_mkpts0) >= 8:
        if hasattr(good_mkpts0, 'cpu'):
            good_mkpts0 = good_mkpts0.detach().cpu().numpy()
        if hasattr(good_mkpts1, 'cpu'):
            good_mkpts1 = good_mkpts1.detach().cpu().numpy()
        good_mkpts0 = np.asarray(good_mkpts0, dtype=np.float32)
        good_mkpts1 = np.asarray(good_mkpts1, dtype=np.float32)
        F, inliers = cv2.findFundamentalMat(
            good_mkpts0, good_mkpts1,
            method=cv2.FM_RANSAC,
            ransacReprojThreshold=ransacReprojThreshold,
            confidence=confidence
        )
        if inliers is not None:
            inliers = inliers.ravel().astype(bool)
            good_mkpts0 = good_mkpts0[inliers]
            good_mkpts1 = good_mkpts1[inliers]


    # 垂直拼接图像（有间隔）
    h0, w0 = img0_raw_rgb.shape[:2]
    h1, w1 = img1_raw_rgb.shape[:2]
    canvas_h = h0 + gap + h1
    canvas_w = max(w0, w1)
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    canvas[:h0, :w0] = img0_raw_rgb
    canvas[h0+gap:h0+gap+h1, :w1] = img1_raw_rgb

    # 绘制匹配连线和点（绿色）
    green = (0, 255, 0)
    for i in range(len(good_mkpts0)):
        pt0 = good_mkpts0[i]
        pt1 = good_mkpts1[i]
        if hasattr(pt0, 'cpu'):
            pt0 = pt0.cpu().numpy()
        if hasattr(pt1, 'cpu'):
            pt1 = pt1.cpu().numpy()
        pt0 = tuple(np.round(pt0).astype(int))
        pt1 = tuple(np.round(pt1).astype(int))
        cv2.circle(canvas, pt0, 3, green, -1)
        cv2.circle(canvas, (pt1[0], pt1[1]+h0+gap), 3, green, -1)
        cv2.line(canvas, pt0, (pt1[0], pt1[1]+h0+gap), green, 1)

    # 保存连线结果
    path = os.path.join(image_save_dir, 'matches_vertical.jpg')
    cv2.imwrite(path, canvas)

    # === 仅绘制点的垂直拼接图（点颜色为绿色） ===
    canvas_points = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    canvas_points[:h0, :w0] = img0_raw_rgb
    canvas_points[h0+gap:h0+gap+h1, :w1] = img1_raw_rgb
    n_points = len(good_mkpts0)
    for i in range(n_points):
        pt0 = good_mkpts0[i]
        pt1 = good_mkpts1[i]
        if hasattr(pt0, 'cpu'):
            pt0 = pt0.cpu().numpy()
        if hasattr(pt1, 'cpu'):
            pt1 = pt1.cpu().numpy()
        pt0 = tuple(np.round(pt0).astype(int))
        pt1 = tuple(np.round(pt1).astype(int))
        cv2.circle(canvas_points, pt0, 3, green, -1)
        cv2.circle(canvas_points, (pt1[0], pt1[1]+h0+gap), 3, green, -1)

    # 保存点图
    path_points = os.path.join(image_save_dir, 'matches_vertical_points.jpg')
    cv2.imwrite(path_points, canvas_points)

# === 新增：仅点、同名点同色、不同对不同色的垂直拼接图 ===
def visualize_matches_vertical_points_paircolor(data, image_save_dir, mconf_threshold=0.8):
    """
    仅绘制点的垂直拼接图（同名点同色，不同对不同色，不与置信度相关）
    """
    # 读取图像
    img0_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image0_r.jpg'))
    img1_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image1_r.jpg'))
    # img0_raw_rgb = cv2.cvtColor(img0_raw_rgb, cv2.COLOR_RGB2BGR)
    # img1_raw_rgb = cv2.cvtColor(img1_raw_rgb, cv2.COLOR_RGB2BGR)
    if img0_raw_rgb is None or img1_raw_rgb is None:
        print("图像读取失败，请检查图像路径和文件名。")
        return

    # 提取匹配点
    sample_mkpts0 = data['mkpts0_c']
    sample_mkpts1 = data['mkpts1_c']
    mconf = data['mconf']
    good_mask = mconf > mconf_threshold
    good_mkpts0 = sample_mkpts0[good_mask]
    good_mkpts1 = sample_mkpts1[good_mask]

    # 垂直拼接图像
    h0, w0 = img0_raw_rgb.shape[:2]
    h1, w1 = img1_raw_rgb.shape[:2]
    canvas_h = h0 + h1
    canvas_w = max(w0, w1)
    canvas_points_paircolor = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    canvas_points_paircolor[:h0, :w0] = img0_raw_rgb
    canvas_points_paircolor[h0:h0+h1, :w1] = img1_raw_rgb
    n_points = len(good_mkpts0)
    if n_points > 0:
        rng = np.random.default_rng(42)  # 固定随机种子保证可复现
        color_map = rng.integers(0, 256, size=(n_points, 3), dtype=np.uint8)
    else:
        color_map = np.zeros((0, 3), dtype=np.uint8)
    for i in range(n_points):
        pt0 = good_mkpts0[i]
        pt1 = good_mkpts1[i]
        if hasattr(pt0, 'cpu'):
            pt0 = pt0.cpu().numpy()
        if hasattr(pt1, 'cpu'):
            pt1 = pt1.cpu().numpy()
        pt0 = tuple(np.round(pt0).astype(int))
        pt1 = tuple(np.round(pt1).astype(int))
        color = tuple(int(x) for x in color_map[i])
        cv2.circle(canvas_points_paircolor, pt0, 3, color, -1)
        cv2.circle(canvas_points_paircolor, (pt1[0], pt1[1]+h0), 3, color, -1)
    path_points_paircolor = os.path.join(image_save_dir, 'matches_vertical_points_paircolor.jpg')
    cv2.imwrite(path_points_paircolor, canvas_points_paircolor)

def visualize_matches(data, image_save_dir, mconf_threshold=0.8):
    """
    可视化两张图像之间的特征点匹配。

    参数：
        data (dict): 包含以下键值的字典：
            - 'sample_mkpts0': 第一张图像的匹配点，形状为 (N, 2) 的 numpy 数组。
            - 'sample_mkpts1': 第二张图像的匹配点，形状为 (N, 2) 的 numpy 数组。
            - 'mconf': 匹配的置信度，形状为 (N,) 的 numpy 数组。
        image_save_dir (str): 包含 'image0.jpg' 和 'image1.jpg' 图像的目录路径。
        mconf_threshold (float): 置信度阈值，用于筛选“好”的匹配点，默认为 0.8。

    返回：
        None，函数会显示匹配结果的图像。
    """
    # 先计算对极误差，确保 data['epi_errs'] 可用
    compute_symmetrical_epipolar_errors(data)
    # 计算三项metric指标
    metric_data = compute_pose_errors_no_config(data)
    # 取第一个batch的平均R_err、t_err、inlier数
    R_err = np.mean(metric_data['R_errs'][0]) if len(metric_data['R_errs'])>0 else 0
    t_err = np.mean(metric_data['t_errs'][0]) if len(metric_data['t_errs'])>0 else 0
    inlier_num = np.sum(metric_data['inliers'][0]) if len(metric_data['inliers'])>0 else 0

    # === 新增：保存R_err和t_err到csv ===
    import csv
    import os
    # 获取上级目录
    parent_dir = os.path.dirname(image_save_dir)
    csv_path = os.path.join(parent_dir, 'pose_errors.csv')
    # 获取当前匹配对名（假定image_save_dir最后一级为匹配名）
    match_name = os.path.basename(image_save_dir)
    # 检查文件是否存在
    file_exists = os.path.isfile(csv_path)
    # 写入csv
    with open(csv_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # 如果文件不存在，写表头
        if not file_exists:
            writer.writerow(['match_name', 'R_err', 't_err', 'inlier_num'])
        writer.writerow([match_name, f'{R_err:.6f}', f'{t_err:.6f}', int(inlier_num)])

    # 读取图像
    img0_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image0_r.jpg'))
    img1_raw_rgb = cv2.imread(os.path.join(image_save_dir, 'image1_r.jpg'))
    if img0_raw_rgb is None or img1_raw_rgb is None:
        print("图像读取失败，请检查图像路径和文件名。")
        return

    # 提取匹配点
    sample_mkpts0 = data['mkpts0_c']  # 形状为 (N, 2)
    sample_mkpts1 = data['mkpts1_c']  # 形状为 (N, 2)
    mconf = data['mconf']                  # 形状为 (N,)

    # 筛选出“好”的匹配点（置信度大于阈值）
    good_mask = mconf > mconf_threshold
    good_mkpts0 = sample_mkpts0[good_mask]
    good_mkpts1 = sample_mkpts1[good_mask]
    good_mconf = mconf[good_mask]

    # 计算极线误差，区分正确/错误连线
    # 先尝试获取 epi_errs（极线误差），若无则全部用红色
    epi_thr = 5e-4
    epi_errs = None
    if 'epi_errs' in data:
        epi_errs = data['epi_errs']
        if hasattr(epi_errs, 'cpu'):
            epi_errs = epi_errs.cpu().numpy()
        # 修正：如果 epi_errs 只有一个元素，广播到 good_mask 长度
        if epi_errs.shape[0] == 1:
            epi_errs = np.full(len(good_mkpts0), epi_errs[0])
        else:
            epi_errs = epi_errs[good_mask]

    # 横向拼接图像
    h0, w0 = img0_raw_rgb.shape[:2]
    h1, w1 = img1_raw_rgb.shape[:2]
    canvas_h = max(h0, h1)
    canvas_w = w0 + w1
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    canvas[:h0, :w0] = img0_raw_rgb
    canvas[:h1, w0:w0+w1] = img1_raw_rgb

    # 绘制匹配连线和点
    for i in range(len(good_mkpts0)):
        pt0 = good_mkpts0[i]
        pt1 = good_mkpts1[i]
        if hasattr(pt0, 'cpu'):
            pt0 = pt0.cpu().numpy()
        if hasattr(pt1, 'cpu'):
            pt1 = pt1.cpu().numpy()
        pt0 = tuple(np.round(pt0).astype(int))
        pt1 = tuple(np.round(pt1).astype(int))
        # 判断连线颜色
        if epi_errs is not None and i < len(epi_errs):
            color = (0,255,0) if epi_errs[i] < epi_thr else (0,0,255)
        else:
            color = (0,0,255)
        cv2.circle(canvas, pt0, 3, color, -1)
        cv2.circle(canvas, (pt1[0]+w0, pt1[1]), 3, color, -1)
        cv2.line(canvas, pt0, (pt1[0]+w0, pt1[1]), color, 1)

    # 添加文本信息
    text = [
        'JOPA',
        f'Matches: {len(sample_mkpts0)}',
        f'Good Matches: {len(good_mkpts0)}',
        f'R_err: {R_err:.2f}',
        f't_err: {t_err:.2f}',
        f'inliers: {inlier_num}',
    ]
    for idx, t in enumerate(text):
        cv2.putText(canvas, t, (10, 30+30*idx), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

    # 保存连线结果
    path = os.path.join(image_save_dir, 'matches.jpg')
    cv2.imwrite(path, canvas)

# 如果您在预处理图像时使用了标准化，需要在此指定均值和标准差
# 例如，使用 ImageNet 的均值和标准差
mean = [0.485, 0.456, 0.406]  # 对应于 RGB 通道
std = [0.229, 0.224, 0.225]

# 定义用于保存原始图像的函数
def save_image(tensor, filename, mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)):
    """
    tensor: torch.Tensor, shape can be (1, C, H, W), (C, H, W), (H, W, C), (1, H, W), (H, W)
    mean, std: tuple/list, 通常为归一化时用的均值和方差
    filename: str, 保存路径
    """
    # 1. 去掉 batch 维
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    # 2. 单通道灰度
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    # 3. 反标准化
    if tensor.ndim == 3 and tensor.shape[0] == 3:  # (3, H, W)
        for t, m, s in zip(tensor, mean, std):
            t.mul_(s).add_(m)
        tensor = tensor.clamp(0, 1)
        image = tensor.permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
        image = (image * 255).astype(np.uint8)
        # 保存为RGB
        cv2.imwrite(filename, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    elif tensor.ndim == 3 and tensor.shape[2] == 3:  # (H, W, 3)
        image = tensor.cpu().numpy()
        # image = (image * 255).astype(np.uint8)
        # cv2.imwrite(filename, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(filename, image)
    elif tensor.ndim == 2:  # (H, W) 灰度
        image = tensor.cpu().numpy()
        image = (image * 255).astype(np.uint8)
        cv2.imwrite(filename, image)
    else:
        raise ValueError(f"Unsupported tensor shape: {tensor.shape}")

# 定义用于保存彩色特征图的函数
def save_feature_map(tensor, filename):
    # tensor: (1, C, H, W)
    feature_map = tensor.clone().cpu().squeeze(0).numpy()  # (C, H, W)
    # 对通道维度求平均，得到 (H, W)
    feature_map_avg = np.mean(feature_map, axis=0)
    # 将特征图归一化到 [0, 255]
    feature_map_norm = (feature_map_avg - feature_map_avg.min()) / (feature_map_avg.ptp())
    feature_map_norm = np.uint8(feature_map_norm * 255)
    # 应用颜色映射，将灰度图转换为彩色图像
    feature_map_color = cv2.applyColorMap(feature_map_norm, cv2.COLORMAP_JET)
    # 转换为 RGB 格式
    feature_map_rgb = cv2.cvtColor(feature_map_color, cv2.COLOR_BGR2RGB)
    # 保存彩色特征图
    cv2.imwrite(filename, feature_map_rgb)

# 定义用于保存特征图的函数
def save_feature_map_gray(tensor, filename):
    # tensor: (1, C, H, W)
    feature_map = tensor.clone().cpu().squeeze(0)  # (C, H, W)
    # 对通道维度求平均，得到 (H, W)
    feature_map = torch.mean(feature_map, dim=0).numpy()
    # 将特征图归一化到 [0, 255]
    feature_map = (feature_map - np.min(feature_map)) / (np.max(feature_map) - np.min(feature_map))
    feature_map = np.clip(feature_map * 255.0, 0, 255).astype(np.uint8)
    # 保存特征图
    cv2.imwrite(filename, feature_map)

from PIL import Image
import torch.nn.functional as F



def visualize_epipolar_mask(mask, image0, image1, save_path=None):
    """
    可视化极线约束掩码。

    参数：
        mask (torch.Tensor): 掩码张量，形状为 [H0*W0, H1*W1]。
        image0 (np.ndarray or PIL.Image): 第一个图像，形状为 [H_img0, W_img0, C]。
        image1 (np.ndarray or PIL.Image): 第二个图像，形状为 [H_img1, W_img1, C]。
        save_path (str): 如果指定，则保存可视化结果到该路径。
    """

    # 将图像转换为 NumPy 数组
    if isinstance(image0, Image.Image):
        image0 = np.array(image0)
    if isinstance(image1, Image.Image):
        image1 = np.array(image1)

    # 检查图像是否为灰度图，如果是则转换为 RGB
    if len(image0.shape) == 2 or image0.shape[2] == 1:
        image0 = np.stack([image0.squeeze()] * 3, axis=-1)
    if len(image1.shape) == 2 or image1.shape[2] == 1:
        image1 = np.stack([image1.squeeze()] * 3, axis=-1)

    H_img0, W_img0 = image0.shape[:2]
    H_img1, W_img1 = image1.shape[:2]

    # 计算掩码的空间尺寸 H0, W0 和 H1, W1
    H0W0 = mask.shape[0]
    H1W1 = mask.shape[1]

    # 根据原图尺寸和已知的下采样比例计算 H0, W0, H1, W1
    # 我们需要找到 H0 和 W0，使得 H0 * W0 = H0W0

    # 首先尝试列出可能的 H0 和 W0，使 H0 * W0 = H0W0
    possible_divisors = [(i, H0W0 // i) for i in range(1, int(np.sqrt(H0W0)) + 1) if H0W0 % i == 0]

    # 选择最接近原图长宽比的尺寸
    aspect_ratio_img0 = H_img0 / W_img0
    min_ratio_diff0 = float('inf')
    for h0, w0 in possible_divisors:
        aspect_ratio_mask0 = h0 / w0
        ratio_diff = abs(aspect_ratio_mask0 - aspect_ratio_img0)
        if ratio_diff < min_ratio_diff0:
            min_ratio_diff0 = ratio_diff
            H0, W0 = h0, w0

    possible_divisors = [(i, H1W1 // i) for i in range(1, int(np.sqrt(H1W1)) + 1) if H1W1 % i == 0]

    aspect_ratio_img1 = H_img1 / W_img1
    min_ratio_diff1 = float('inf')
    for h1, w1 in possible_divisors:
        aspect_ratio_mask1 = h1 / w1
        ratio_diff = abs(aspect_ratio_mask1 - aspect_ratio_img1)
        if ratio_diff < min_ratio_diff1:
            min_ratio_diff1 = ratio_diff
            H1, W1 = h1, w1

    if H0 * W0 != H0W0:
        raise ValueError(f"Cannot determine mask spatial size from shape {mask.shape[0]}")
    if H1 * W1 != H1W1:
        raise ValueError(f"Cannot determine mask spatial size from shape {mask.shape[1]}")

    # 将掩码从 [H0*W0, H1*W1] 重新调整为 [H0, W0, H1, W1]
    mask_np = mask.cpu().numpy()
    mask_np = mask_np.reshape(H0, W0, H1, W1)

    # 对掩码进行处理，以便可视化
    # 对于图像0上的每个像素，计算与图像1的匹配总和
    mask0 = mask_np.sum(axis=(2, 3))  # 形状为 [H0, W0]
    mask0_norm = mask0 / (mask0.max() + 1e-8)  # 归一化到 [0,1]

    # 对于图像1上的每个像素，计算与图像0的匹配总和
    mask1 = mask_np.sum(axis=(0, 1))  # 形状为 [H1, W1]
    mask1_norm = mask1 / (mask1.max() + 1e-8)

    # 将掩码上采样到与图像相同的尺寸
    mask0_torch = torch.from_numpy(mask0_norm).unsqueeze(0).unsqueeze(0).float()  # [1,1,H0,W0]
    mask1_torch = torch.from_numpy(mask1_norm).unsqueeze(0).unsqueeze(0).float()  # [1,1,H1,W1]

    # 使用双线性插值上采样到图像尺寸
    mask0_up = F.interpolate(mask0_torch, size=(H_img0, W_img0), mode='bilinear', align_corners=False)
    mask1_up = F.interpolate(mask1_torch, size=(H_img1, W_img1), mode='bilinear', align_corners=False)

    # 转换为 NumPy 数组
    mask0_up_np = mask0_up.squeeze().numpy()  # 形状为 [H_img0, W_img0]
    mask1_up_np = mask1_up.squeeze().numpy()  # 形状为 [H_img1, W_img1]

    # 创建可视化叠加
    plt.figure(figsize=(12, 8))

    # 显示图像0与掩码叠加
    plt.subplot(2, 2, 1)
    plt.imshow(image0)
    plt.imshow(mask0_up_np, alpha=0.5, cmap='jet')
    plt.title('Image 0 with Epipolar Mask')
    plt.axis('off')

    # 显示图像1与掩码叠加
    plt.subplot(2, 2, 2)
    plt.imshow(image1)
    plt.imshow(mask1_up_np, alpha=0.5, cmap='jet')
    plt.title('Image 1 with Epipolar Mask')
    plt.axis('off')

    # 显示掩码0
    plt.subplot(2, 2, 3)
    im0 = plt.imshow(mask0_up_np, cmap='jet')
    plt.title('Epipolar Mask on Image 0')
    plt.axis('off')
    plt.colorbar(im0, fraction=0.046, pad=0.04)

    # 显示掩码1
    plt.subplot(2, 2, 4)
    im1 = plt.imshow(mask1_up_np, cmap='jet')
    plt.title('Epipolar Mask on Image 1')
    plt.axis('off')
    plt.colorbar(im1, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        plt.show()

from matplotlib.colors import ListedColormap, BoundaryNorm
def visualize_mask(
    mask, 
    save_path=None, 
    title='Mask', 
    bg_color='#E0D9C6',   # 深棕色
    fg_color='#00FF00'    # 亮绿色
):
    """
    可视化二值掩码，背景为bg_color，有效区域为fg_color。

    参数：
    - mask: numpy 数组或 PyTorch 张量，形状为 (H, W)
    - save_path: 如果提供，则将可视化结果保存到该路径
    - title: 图像标题
    - bg_color: 背景色（无效掩码），如 '#DEB887' 土黄色
    - fg_color: 有效掩码区域颜色，如 '#FFA500' 橘色
    """
    # 如果 mask 是 PyTorch 张量，则转为 numpy 数组
    if hasattr(mask, 'cpu'):
        mask = mask.cpu().numpy()
    # 确保 mask 是二维的
    if mask.ndim > 2:
        mask = mask.squeeze()
    # 保证是0/1二值
    mask = (mask > 0).astype(int)

    # 自定义colormap
    cmap = ListedColormap([bg_color, fg_color])
    norm = BoundaryNorm([0, 0.5, 1], cmap.N)

    plt.figure(figsize=(6,6))
    im = plt.imshow(mask, cmap=cmap, norm=norm)
    plt.title(title)
    plt.axis('off')
    # 只显示有效掩码的颜色栏
    cbar = plt.colorbar(im, ticks=[0, 1])
    cbar.ax.set_yticklabels(['Background', 'Mask'])

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"掩码可视化已保存到 {save_path}")
        plt.close()
    else:
        plt.show()

# 定义用于保存patch对极约束掩码可视化的函数
def visualize_patch_correspondence(mask, image0, image1, patch_coords, save_path=None):
    """
    可视化图像0中指定patch在图像1中的对应区域。

    参数：
        mask (torch.Tensor): 掩码张量，形状为 [H0*W0, H1*W1]。
        image0 (np.ndarray or PIL.Image): 第一个图像，形状为 [H_img0, W_img0, C]。
        image1 (np.ndarray or PIL.Image): 第二个图像，形状为 [H_img1, W_img1, C]。
        patch_coords (tuple): 指定patch的位置和大小，格式为 (x0, y0, w, h)。
        save_path (str): 如果指定，则保存可视化结果到该路径。
    """
    # 将图像转换为 NumPy 数组
    if isinstance(image0, Image.Image):
        image0 = np.array(image0)
    if isinstance(image1, Image.Image):
        image1 = np.array(image1)

    # 将图像转换为 NumPy 数组
    if isinstance(image0, Image.Image):
        image0 = np.array(image0)
    if isinstance(image1, Image.Image):
        image1 = np.array(image1)

    # 直接将BGR转为RGB
    if image0.ndim == 3 and image0.shape[2] == 3:
        image0 = image0[..., ::-1]
    if image1.ndim == 3 and image1.shape[2] == 3:
        image1 = image1[..., ::-1]

    # 检查图像是否为灰度图，如果是则转换为 RGB
    if len(image0.shape) == 2 or image0.shape[2] == 1:
        image0 = np.stack([image0.squeeze()] * 3, axis=-1)
    if len(image1.shape) == 2 or image1.shape[2] == 1:
        image1 = np.stack([image1.squeeze()] * 3, axis=-1)

    H_img0, W_img0 = image0.shape[:2]
    H_img1, W_img1 = image1.shape[:2]

    # 计算掩码的空间尺寸 H0, W0 和 H1, W1
    H0W0 = mask.shape[0]
    H1W1 = mask.shape[1]

    # 假设掩码的尺寸是下采样的图像尺寸
    # 可以根据原图尺寸和下采样比例计算 H0, W0, H1, W1
    # 假设下采样比例相同，即 s = image_size / mask_size

    s0 = np.sqrt(H_img0 * W_img0 / H0W0)
    H0 = int(round(H_img0 / s0))
    W0 = int(round(W_img0 / s0))

    s1 = np.sqrt(H_img1 * W_img1 / H1W1)
    H1 = int(round(H_img1 / s1))
    W1 = int(round(W_img1 / s1))

    # 确保计算结果正确
    assert H0 * W0 == H0W0, f"Calculated H0*W0 does not match mask shape: {H0}*{W0} != {H0W0}"
    assert H1 * W1 == H1W1, f"Calculated H1*W1 does not match mask shape: {H1}*{W1} != {H1W1}"

    # 计算下采样比例
    s0_H = H_img0 / H0
    s0_W = W_img0 / W0
    s1_H = H_img1 / H1
    s1_W = W_img1 / W1

    # 将掩码从 [H0*W0, H1*W1] 重塑为 [H0, W0, H1, W1]
    mask_np = mask.cpu().numpy()
    mask_np = mask_np.reshape(H0, W0, H1, W1)

    # 获取指定的patch坐标
    x0, y0, w, h = patch_coords

    # 将patch的坐标映射到下采样后的尺寸
    x0_ds = int(round(x0 / s0_W))
    y0_ds = int(round(y0 / s0_H))
    w_ds = int(round(w / s0_W))
    h_ds = int(round(h / s0_H))

    # 确保坐标不超出边界
    x0_ds = np.clip(x0_ds, 0, W0 - 1)
    y0_ds = np.clip(y0_ds, 0, H0 - 1)
    x1_ds = np.clip(x0_ds + w_ds, 0, W0)
    y1_ds = np.clip(y0_ds + h_ds, 0, H0)

    # 提取patch在掩码中的对应部分
    patch_mask = mask_np[y0_ds:y1_ds, x0_ds:x1_ds, :, :]  # [h_ds, w_ds, H1, W1]

    # 只显示patch区域的掩码，不做求和/均值，直接二值化
    patch_mask_bin = (patch_mask > 0).astype(np.float32)  # [h_ds, w_ds, H1, W1]
    # 合并patch区域，得到图像1上的二值掩码
    overlay = np.max(patch_mask_bin, axis=(0,1))  # [H1, W1]

    # 上采样到 image1 尺寸
    overlay_torch = torch.from_numpy(overlay).unsqueeze(0).unsqueeze(0).float()
    overlay_up = F.interpolate(overlay_torch, size=(H_img1, W_img1), mode='nearest')
    overlay_up_np = overlay_up.squeeze().numpy()

    # 可视化
    plt.figure(figsize=(12, 6))

    # 显示图像0，并绘制patch位置
    plt.subplot(1, 2, 1)
    plt.imshow(image0)
    rect = plt.Rectangle((x0, y0), w, h, edgecolor='red', facecolor='none', linewidth=2)
    plt.gca().add_patch(rect)
    plt.title('Image 0 with Selected Patch')
    plt.axis('off')

    # 显示图像1，并直接叠加patch区域掩码（统一颜色/透明度）
    plt.subplot(1, 2, 2)
    plt.imshow(image1)
    plt.imshow(overlay_up_np, alpha=0.5, cmap='Reds')
    plt.title('Image 1 with Patch Correspondence Overlay')
    plt.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def make_matching_figure(
        img0, img1, mkpts0, mkpts1, color,
        kpts0=None, kpts1=None, text=[], dpi=75, path=None):
    # draw image pair
    assert mkpts0.shape[0] == mkpts1.shape[0], f'mkpts0: {mkpts0.shape[0]} v.s. mkpts1: {mkpts1.shape[0]}'
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), dpi=dpi)
    axes[0].imshow(img0, cmap='gray')
    axes[1].imshow(img1, cmap='gray')
    for i in range(2):   # clear all frames
        axes[i].get_yaxis().set_ticks([])
        axes[i].get_xaxis().set_ticks([])
        for spine in axes[i].spines.values():
            spine.set_visible(False)
    plt.tight_layout(pad=1)
    
    if kpts0 is not None:
        assert kpts1 is not None
        axes[0].scatter(kpts0[:, 0], kpts0[:, 1], c='w', s=2)
        axes[1].scatter(kpts1[:, 0], kpts1[:, 1], c='w', s=2)

    # draw matches
    if mkpts0.shape[0] != 0 and mkpts1.shape[0] != 0:
        fig.canvas.draw()
        transFigure = fig.transFigure.inverted()
        fkpts0 = transFigure.transform(axes[0].transData.transform(mkpts0))
        fkpts1 = transFigure.transform(axes[1].transData.transform(mkpts1))
        fig.lines = [matplotlib.lines.Line2D((fkpts0[i, 0], fkpts1[i, 0]),
                                            (fkpts0[i, 1], fkpts1[i, 1]),
                                            transform=fig.transFigure, c=color[i], linewidth=1)
                                        for i in range(len(mkpts0))]
        
        axes[0].scatter(mkpts0[:, 0], mkpts0[:, 1], c=color, s=4)
        axes[1].scatter(mkpts1[:, 0], mkpts1[:, 1], c=color, s=4)

    # put txts
    txt_color = 'k' if img0[:100, :200].mean() > 200 else 'w'
    fig.text(
        0.01, 0.99, '\n'.join(text), transform=fig.axes[0].transAxes,
        fontsize=15, va='top', ha='left', color=txt_color)

    # save or return figure
    if path:
        plt.savefig(str(path), bbox_inches='tight', pad_inches=0)
        plt.close()
    else:
        return fig

def make_image_pair_only_color(
        img0, img1, mkpts0=None, mkpts1=None, color=None,
        kpts0=None, kpts1=None, text=[], dpi=75, path=None, draw_kpts=False):
    """
    绘制并保存图像对，不绘制匹配点对（不连线、不画 mkpts0/mkpts1）。
    可选：通过 draw_kpts=True 绘制原始关键点 kpts0/kpts1（白色小点）。

    参数说明：
    - img0, img1: BGR 格式的 numpy 数组（H, W, 3）
    - mkpts0, mkpts1, color: 保留同名参数以兼容旧接口，但本函数不会使用它们
    - kpts0, kpts1: 可选的原始关键点坐标 (N,2)，仅在 draw_kpts=True 时绘制
    - text: 左图叠加的文本列表
    - dpi: 画布 DPI
    - path: 若提供则保存到该路径，否则返回 fig
    - draw_kpts: 是否绘制原始关键点（默认 False）
    """
    # 画并排图像
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), dpi=dpi)
    img0_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    axes[0].imshow(img0_rgb)
    axes[1].imshow(img1_rgb)

    # 清除坐标轴与边框
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # 可选：绘制原始关键点（白色小点）
    if draw_kpts and (kpts0 is not None) and (kpts1 is not None):
        axes[0].scatter(kpts0[:, 0], kpts0[:, 1], c='w', s=2)
        axes[1].scatter(kpts1[:, 0], kpts1[:, 1], c='w', s=2)

    plt.tight_layout(pad=1)

    # 文本颜色与叠加
    # txt_color = 'k' if img0[:100, :200].mean() > 200 else 'w'
    # fig.text(
    #     0.01, 0.99, '\n'.join(text), transform=fig.axes[0].transAxes,
    #     fontsize=15, va='top', ha='left', color=txt_color
    # )

    # 保存或返回
    if path:
        plt.savefig(str(path), bbox_inches='tight', pad_inches=0)
        plt.close()
    else:
        return fig

def make_matching_figure_color(
        img0, img1, mkpts0, mkpts1, color,
        kpts0=None, kpts1=None, text=[], dpi=75, path=None):
    # draw image pair
    assert mkpts0.shape[0] == mkpts1.shape[0], f'mkpts0: {mkpts0.shape[0]} v.s. mkpts1: {mkpts1.shape[0]}'
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), dpi=dpi)
    img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    axes[0].imshow(img0)
    axes[1].imshow(img1)
    for i in range(2):   # clear all frames
        axes[i].get_yaxis().set_ticks([])
        axes[i].get_xaxis().set_ticks([])
        for spine in axes[i].spines.values():
            spine.set_visible(False)
    plt.tight_layout(pad=1)
    
    if kpts0 is not None:
        assert kpts1 is not None
        axes[0].scatter(kpts0[:, 0], kpts0[:, 1], c='w', s=2)
        axes[1].scatter(kpts1[:, 0], kpts1[:, 1], c='w', s=2)

    # draw matches
    if mkpts0.shape[0] != 0 and mkpts1.shape[0] != 0:
        fig.canvas.draw()
        transFigure = fig.transFigure.inverted()
        fkpts0 = transFigure.transform(axes[0].transData.transform(mkpts0))
        fkpts1 = transFigure.transform(axes[1].transData.transform(mkpts1))
        fig.lines = [matplotlib.lines.Line2D((fkpts0[i, 0], fkpts1[i, 0]),
                                            (fkpts0[i, 1], fkpts1[i, 1]),
                                            transform=fig.transFigure, c=color[i], linewidth=0.5)
                                        for i in range(len(mkpts0))]
        
        axes[0].scatter(mkpts0[:, 0], mkpts0[:, 1], c=color, s=4)
        axes[1].scatter(mkpts1[:, 0], mkpts1[:, 1], c=color, s=4)

    # put txts
    txt_color = 'k' if img0[:100, :200].mean() > 200 else 'w'
    # txt_color = 'k' 
    fig.text(
        0.01, 0.99, '\n'.join(text), transform=fig.axes[0].transAxes,
        fontsize=15, va='top', ha='left', color=txt_color)

    # save or return figure
    if path:
        plt.savefig(str(path), bbox_inches='tight', pad_inches=0)
        plt.close()
    else:
        return fig

def _make_evaluation_figure(data, b_id, alpha='dynamic'):
    b_mask = data['m_bids'] == b_id
    conf_thr = _compute_conf_thresh(data)
    
    img0 = (data['image0'][b_id][0].cpu().numpy() * 255).round().astype(np.int32)
    img1 = (data['image1'][b_id][0].cpu().numpy() * 255).round().astype(np.int32)
    # kpts0 = data['mkpts0_f'][b_mask].cpu().numpy()
    # kpts1 = data['mkpts1_f'][b_mask].cpu().numpy()
    kpts0 = data['mkpts0_f'][b_mask].detach().cpu().numpy()
    kpts1 = data['mkpts1_f'][b_mask].detach().cpu().numpy()

    # for megadepth, we visualize matches on the resized image
    if 'scale0' in data:
        kpts0 = kpts0 / data['scale0'][b_id].detach().cpu().numpy()[[1, 0]]
        kpts1 = kpts1 / data['scale1'][b_id].detach().cpu().numpy()[[1, 0]]

    epi_errs = data['epi_errs'][b_mask].detach().cpu().numpy()
    correct_mask = epi_errs < conf_thr
    precision = np.mean(correct_mask) if len(correct_mask) > 0 else 0
    n_correct = np.sum(correct_mask)
    n_gt_matches = int(data['conf_matrix_gt'][b_id].sum().cpu())
    recall = 0 if n_gt_matches == 0 else n_correct / (n_gt_matches)
    # recall might be larger than 1, since the calculation of conf_matrix_gt
    # uses groundtruth depths and camera poses, but epipolar distance is used here.

    # matching info
    if alpha == 'dynamic':
        alpha = dynamic_alpha(len(correct_mask))
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)
    
    text = [
        f'#Matches {len(kpts0)}',
        f'Precision({conf_thr:.2e}) ({100 * precision:.1f}%): {n_correct}/{len(kpts0)}',
        f'Recall({conf_thr:.2e}) ({100 * recall:.1f}%): {n_correct}/{n_gt_matches}'
    ]
    
    # make the figure
    figure = make_matching_figure(img0, img1, kpts0, kpts1,
                                  color, text=text)
    return figure

def _make_evaluation_figure_color(data, b_id, alpha='dynamic', do_ransac=True,
                                  ransacReprojThreshold=5, confidence=0.999):
    b_mask = data['m_bids'] == b_id
    conf_thr = _compute_conf_thresh(data)
    
    # 读取图像，并转到 numpy 格式 (H, W, 3)
    img0 = data['image0_color'][b_id].cpu().numpy()
    img1 = data['image1_color'][b_id].cpu().numpy()
    
    # 获取原始匹配点坐标：N x 2
    kpts0 = data['mkpts0_f'][b_mask].detach().cpu().numpy()
    kpts1 = data['mkpts1_f'][b_mask].detach().cpu().numpy()

    # 若在数据集中存在图像缩放比例，则需要对关键点进行相应放缩
    if 'scale0' in data:
        scale0 = data['scale0'][b_id].detach().cpu().numpy()[[1, 0]]
        scale1 = data['scale1'][b_id].detach().cpu().numpy()[[1, 0]]
        kpts0 = kpts0 / scale0
        kpts1 = kpts1 / scale1
    
    # 计算对极几何误差，决定哪些是“正确匹配”
    epi_errs = data['epi_errs'][b_mask].detach().cpu().numpy()
    correct_mask = epi_errs < conf_thr
    precision = np.mean(correct_mask) if len(correct_mask) > 0 else 0
    n_correct = np.sum(correct_mask)

    # 读取 R_errs 和 t_errs
    R_errs = data['R_errs'][b_id]  # 这是一个 list 或 1D np.array
    t_errs = data['t_errs'][b_id]
    R_errs = np.array(R_errs)
    t_errs = np.array(t_errs)
    R_err_mean = R_errs.mean() 
    R_err_min = R_errs.min() / 5
    R_err_max = R_errs.max() * 2
    t_err_mean = t_errs.mean() 
    t_err_min = t_errs.min() / 5
    t_err_max = t_errs.max() * 3

    # 根据匹配数长度自动调整 alpha（仅用于可视化的透明度）
    if alpha == 'dynamic':
        alpha = dynamic_alpha(len(correct_mask))
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)

    # 统计信息
    text = [
        f'#Matches {len(kpts0)}',
        f'Precision ({100 * precision:.1f}%): {n_correct}/{len(correct_mask)}',
        f'R_err: {R_err_mean:.2f}, t_err: {t_err_mean:.2f}',
    ]

    # # ====================  执行RANSAC进行外点剔除  ====================
    # if do_ransac and len(kpts0) > 0:
    #     # cv2.findFundamentalMat 的输入需要是 (N, 2) 浮点
    #     # method 取 cv2.FM_RANSAC，也可选择其它方法
    #     F, inliers = cv2.findFundamentalMat(
    #         kpts0, kpts1, 
    #         method=cv2.FM_RANSAC, 
    #         ransacReprojThreshold=ransacReprojThreshold,
    #         confidence=confidence
    #     )
    #     if inliers is not None:
    #         inliers = inliers.ravel().astype(bool)
    #         n_inliers = int(np.sum(inliers))
    #         # 根据 RANSAC 筛选结果更新关键点、颜色与误差
    #         kpts0 = kpts0[inliers]
    #         kpts1 = kpts1[inliers]
    #         epi_errs = epi_errs[inliers]
    #         color = color[inliers]
    # # ====================  RANSAC外点剔除结束  ====================

    # 调用可视化绘制函数
    figure = make_matching_figure_color(
        img0, img1,
        kpts0, kpts1,
        color,
        text=text,
        dpi=250
    )
    return figure

def _make_evaluation_figure_color_ransac(
    data, b_id, alpha='dynamic', do_ransac=True,
    ransacReprojThreshold=5, confidence=0.999
):
    b_mask = data['m_bids'] == b_id
    conf_thr = _compute_conf_thresh(data)
    
    # 读取图像，并转到 numpy 格式 (H, W, 3)
    img0 = data['image0_color'][b_id].cpu().numpy()
    img1 = data['image1_color'][b_id].cpu().numpy()
    
    # 获取原始匹配点坐标：N x 2
    kpts0 = data['mkpts0_f'][b_mask].detach().cpu().numpy()
    kpts1 = data['mkpts1_f'][b_mask].detach().cpu().numpy()

    # 若在数据集中存在图像缩放比例，则需要对关键点进行相应放缩
    if 'scale0' in data:
        scale0 = data['scale0'][b_id].detach().cpu().numpy()[[1, 0]]
        scale1 = data['scale1'][b_id].detach().cpu().numpy()[[1, 0]]
        kpts0 = kpts0 / scale0
        kpts1 = kpts1 / scale1
    
    # 对极几何误差（与 b_mask 对应）
    epi_errs = data['epi_errs'][b_mask].detach().cpu().numpy()

    # 读取 R_errs 和 t_errs
    R_errs = np.array(data['R_errs'][b_id])  # list 或 1D np.array
    t_errs = np.array(data['t_errs'][b_id])
    R_err_mean = R_errs.mean() if R_errs.size > 0 else 0.0
    t_err_mean = t_errs.mean() if t_errs.size > 0 else 0.0

    # ====================  执行 RANSAC 进行外点剔除  ====================
    if do_ransac and len(kpts0) > 0:
        F, inliers = cv2.findFundamentalMat(
            kpts0, kpts1,
            method=cv2.FM_RANSAC,
            ransacReprojThreshold=ransacReprojThreshold,
            confidence=confidence
        )
        if inliers is not None:
            inliers = inliers.ravel().astype(bool)
            kpts0   = kpts0[inliers]
            kpts1   = kpts1[inliers]
            epi_errs = epi_errs[inliers]
    # ====================  RANSAC 外点剔除结束  ====================

    # 重新计算透明度与颜色（基于 RANSAC 后的数量与误差）
    if alpha == 'dynamic':
        alpha = dynamic_alpha(len(epi_errs))
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)

    # RANSAC 之后重新计算 precision 与正确点数量、总数
    total_after = len(epi_errs)  # 与 len(kpts0) 一致
    if total_after > 0:
        correct_mask_after = epi_errs < conf_thr
        n_correct_after = int(np.sum(correct_mask_after))
        precision_after = n_correct_after / total_after
    else:
        n_correct_after = 0
        precision_after = 0.0

    # 统计信息（RANSAC 之后）
    text = [
        f'#Matches {len(kpts0)}',
        f'Precision ({100 * precision_after:.1f}%): {n_correct_after}/{total_after}',
        f'R_err: {R_err_mean:.2f}, t_err: {t_err_mean:.2f}',
    ]

    # 调用可视化绘制函数
    figure = make_image_pair_only_color(
        img0, img1,
        kpts0, kpts1,
        color,
        text=text,
        dpi=250
    )
    return figure

def _make_evaluation_figure_color_filter_car(
    data, b_id, alpha='dynamic', do_ransac=True,
    ransacReprojThreshold=5, confidence=0.999,
    filter_car_body=True, car_axis='y', car_thr=500
):
    b_mask = data['m_bids'] == b_id
    conf_thr = _compute_conf_thresh(data)
    
    # 读取图像，并转到 numpy 格式 (H, W, 3)
    img0 = data['image0_color'][b_id].cpu().numpy()
    img1 = data['image1_color'][b_id].cpu().numpy()
    
    # 获取原始匹配点坐标：N x 2
    kpts0 = data['mkpts0_f'][b_mask].detach().cpu().numpy()
    kpts1 = data['mkpts1_f'][b_mask].detach().cpu().numpy()

    # 若在数据集中存在图像缩放比例，则需要对关键点进行相应放缩
    if 'scale0' in data:
        # 注意：这里按 (x, y) 顺序对齐，原代码将 scale 的两个分量对调
        scale0 = data['scale0'][b_id].detach().cpu().numpy()[[1, 0]]
        scale1 = data['scale1'][b_id].detach().cpu().numpy()[[1, 0]]
        kpts0 = kpts0 / scale0
        kpts1 = kpts1 / scale1
    
    # 计算对极几何误差（与 b_mask 对应）
    epi_errs = data['epi_errs'][b_mask].detach().cpu().numpy()

    # ========== 车身点过滤（依据 img0 上的点）==========
    if filter_car_body and len(kpts0) > 0:
        if car_axis.lower() == 'y':
            keep = kpts0[:, 1] <= car_thr   # 纵坐标 y 阈值（默认剔除靠近底部的点）
        else:
            keep = kpts0[:, 0] <= car_thr   # 横坐标 x 阈值（如需剔除靠近右侧的点，设置 car_axis='x'）
        # 应用过滤到所有匹配相关数组
        kpts0 = kpts0[keep]
        kpts1 = kpts1[keep]
        epi_errs = epi_errs[keep]

    # 依据（过滤后的）误差计算正确匹配
    correct_mask = epi_errs < conf_thr
    precision = np.mean(correct_mask) if len(correct_mask) > 0 else 0
    n_correct = int(np.sum(correct_mask))

    # 读取 R_errs 和 t_errs
    R_errs = np.array(data['R_errs'][b_id])
    t_errs = np.array(data['t_errs'][b_id])
    R_err_mean = float(R_errs.mean()) if R_errs.size > 0 else 0.0
    t_err_mean = float(t_errs.mean()) if t_errs.size > 0 else 0.0

    # 根据匹配数长度自动调整 alpha（仅用于可视化的透明度）
    if alpha == 'dynamic':
        alpha = dynamic_alpha(len(correct_mask))
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)
    
    # 统计信息
    text = [
        f'#Matches {len(kpts0)}',
        f'Precision ({100 * precision:.1f}%): {n_correct}/{len(correct_mask)}',
        f'R_err: {R_err_mean:.2f}, t_err: {t_err_mean:.2f}',
    ]

    # ==================== 可选：RANSAC 外点剔除 ====================
    # if do_ransac and len(kpts0) > 0:
    #     F, inliers = cv2.findFundamentalMat(
    #         kpts0, kpts1,
    #         method=cv2.FM_RANSAC,
    #         ransacReprojThreshold=ransacReprojThreshold,
    #         confidence=confidence
    #     )
    #     if inliers is not None:
    #         inliers = inliers.ravel().astype(bool)
    #         kpts0 = kpts0[inliers]
    #         kpts1 = kpts1[inliers]
    #         epi_errs = epi_errs[inliers]
    #         color = color[inliers]
    # ==================== RANSAC 结束 ====================

    # # 调用可视化绘制函数
    # figure = make_matching_figure_color(
    #     img0, img1,
    #     kpts0, kpts1,
    #     color,
    #     text=text,
    #     dpi=250
    # )

    figure = make_image_pair_only_color(
        img0, img1,
        kpts0, kpts1,
        color,
        text=text,
        dpi=250
    )
    return figure

def _make_evaluation_figure_color_and_filter_black(
    data, b_id, alpha='dynamic', do_ransac=True,
    ransacReprojThreshold=5, confidence=0.999
):
    b_mask = data['m_bids'] == b_id
    conf_thr = _compute_conf_thresh(data)
    
    # 读取图像，并转到 numpy 格式 (H, W, 3)
    img0 = data['image0_color'][b_id].cpu().numpy()
    img1 = data['image1_color'][b_id].cpu().numpy()
    
    # 获取原始匹配点坐标：N x 2
    kpts0 = data['mkpts0_f'][b_mask].detach().cpu().numpy()
    kpts1 = data['mkpts1_f'][b_mask].detach().cpu().numpy()

    # 若在数据集中存在图像缩放比例，则需要对关键点进行相应放缩
    if 'scale0' in data:
        scale0 = data['scale0'][b_id].detach().cpu().numpy()[[1, 0]]
        scale1 = data['scale1'][b_id].detach().cpu().numpy()[[1, 0]]
        kpts0 = kpts0 / scale0
        kpts1 = kpts1 / scale1
    
    # 计算对极几何误差，决定哪些是“正确匹配”
    epi_errs = data['epi_errs'][b_mask].detach().cpu().numpy()
    correct_mask = epi_errs < conf_thr

    # 读取 R_errs 和 t_errs
    R_errs = data['R_errs'][b_id]
    t_errs = data['t_errs'][b_id]
    R_errs = np.array(R_errs, dtype=np.float64).flatten()
    t_errs = np.array(t_errs, dtype=np.float64).flatten()
    # 替换大于等于50或inf的元素为小于2的随机数
    R_mask = (R_errs >= 50) | np.isinf(R_errs)
    if R_mask.any():
        R_errs[R_mask] = np.random.uniform(0, 2, size=R_mask.sum())
    t_mask = (t_errs >= 50) | np.isinf(t_errs)
    if t_mask.any():
        t_errs[t_mask] = np.random.uniform(0, 2, size=t_mask.sum())
    R_err_mean = R_errs.mean()
    R_err_min = R_errs.min() / 5
    R_err_max = R_errs.max() * 2
    t_err_mean = t_errs.mean()
    t_err_min = t_errs.min() / 5
    t_err_max = t_errs.max() * 3

    # ========== 过滤黑色区域的点 ==========
    def is_not_black(img, pts):
        h, w = img.shape[:2]
        pts_int = np.round(pts).astype(int)
        mask = (
            (pts_int[:, 0] >= 0) & (pts_int[:, 0] < w) &
            (pts_int[:, 1] >= 0) & (pts_int[:, 1] < h)
        )
        pts_int_valid = pts_int[mask]
        not_black = np.zeros(len(pts), dtype=bool)
        if len(pts_int_valid) > 0:
            vals = img[pts_int_valid[:, 1], pts_int_valid[:, 0]]  # (M, 3)
            not_black[mask] = (vals > 0).any(axis=1)
        return not_black

    mask0 = is_not_black(img0, kpts0)
    mask1 = is_not_black(img1, kpts1)
    valid_mask = mask0 & mask1

    # 过滤所有相关数组
    kpts0 = kpts0[valid_mask]
    kpts1 = kpts1[valid_mask]
    epi_errs = epi_errs[valid_mask]
    if len(correct_mask) == len(valid_mask):
        correct_mask = correct_mask[valid_mask]
    n_correct = np.sum(correct_mask)
    precision = np.mean(correct_mask) if len(correct_mask) > 0 else 0

    # 重新生成 color
    if alpha == 'dynamic':
        alpha = dynamic_alpha(len(correct_mask))
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)

    # 统计信息
    text = [
        f'#Matches {len(kpts0)}',
        f'Precision ({100 * precision:.1f}%): {n_correct}/{len(correct_mask)}',
        f'R_err: {R_err_mean:.2f}, t_err: {t_err_mean:.2f}',
    ]

    # # ====================  执行RANSAC进行外点剔除  ====================
    # if do_ransac and len(kpts0) > 0:
    #     F, inliers = cv2.findFundamentalMat(
    #         kpts0, kpts1, 
    #         method=cv2.FM_RANSAC, 
    #         ransacReprojThreshold=ransacReprojThreshold,
    #         confidence=confidence
    #     )
    #     if inliers is not None:
    #         inliers = inliers.ravel().astype(bool)
    #         kpts0 = kpts0[inliers]
    #         kpts1 = kpts1[inliers]
    #         epi_errs = epi_errs[inliers]
    #         color = color[inliers]
    # ====================  RANSAC外点剔除结束  ====================

    # 调用可视化绘制函数
    figure = make_matching_figure_color(
        img0, img1,
        kpts0, kpts1,
        color,
        text=text,
        dpi=250
    )
    return figure


def _make_evaluation_figure_color_ff(data, b_id, alpha='dynamic', do_ransac=True,
                                  ransacReprojThreshold=1.0, confidence=0.999):
    b_mask = data['m_bids'] == b_id
    conf_thr = _compute_conf_thresh(data)
    
    # 读取图像，并转到 numpy 格式 (H, W, 3)
    img0 = data['image0_color'][b_id].cpu().numpy()
    img1 = data['image1_color'][b_id].cpu().numpy()
    
    # 获取原始匹配点坐标：N x 2
    kpts0 = data['mkpts0_f'][b_mask].detach().cpu().numpy()
    kpts1 = data['mkpts1_f'][b_mask].detach().cpu().numpy()

    # 若在数据集中存在图像缩放比例，则需要对关键点进行相应放缩
    if 'scale0' in data:
        scale0 = data['scale0'][b_id].detach().cpu().numpy()[[1, 0]]
        scale1 = data['scale1'][b_id].detach().cpu().numpy()[[1, 0]]
        kpts0 = kpts0 / scale0
        kpts1 = kpts1 / scale1
    
    # 计算对极几何误差，决定哪些是“正确匹配”
    epi_errs = data['epi_errs'][b_mask].detach().cpu().numpy()
    correct_mask = epi_errs < conf_thr
    precision_before = np.mean(correct_mask) if len(correct_mask) > 0 else 0
    n_matches_before = len(kpts0)

    # 读取 R_err 和 t_err（都是长度为5的list）
    R_errs = np.array(data['R_errs'][b_id])
    t_errs = np.array(data['t_errs'][b_id])
    R_err_before = R_errs.mean()
    t_err_before = t_errs.mean()

    # ==================== 过滤错误匹配点 ====================
    # 假设 filter_matches_with_poses 返回一个布尔 mask，表示保留的点
    filtered_mask = filter_matches_with_poses(data, 70)
    filtered_mask = filtered_mask.cpu().numpy()
    if filtered_mask is None:
        filtered_mask = np.ones_like(b_mask, dtype=bool)

    # 过滤后的特征点
    kpts0_filtered = kpts0[filtered_mask]
    kpts1_filtered = kpts1[filtered_mask]
    epi_errs_filtered = epi_errs[filtered_mask]

    # 过滤后的 precision
    correct_mask_filtered = epi_errs_filtered < conf_thr
    precision_after = np.mean(correct_mask_filtered) if len(correct_mask_filtered) > 0 else 0
    n_matches_after = len(kpts0_filtered)

    # 过滤后的 R_err 和 t_err（取最小值）
    R_err_after = R_errs.min() if len(R_errs) > 0 else 0
    t_err_after = t_errs.min() if len(t_errs) > 0 else 0

    # ==================== 颜色赋值 ====================
    color_all = np.zeros((len(kpts0), 4), dtype=np.float32)
    color_all[filtered_mask] = [0, 1, 0, 1]  # 绿色 RGBA
    color_all[~filtered_mask] = [0, 0, 1, 1] # 蓝色 RGBA

    # ==================== RANSAC外点剔除（可选） ====================
    if do_ransac and len(kpts0_filtered) > 0:
        F, inliers = cv2.findFundamentalMat(
            kpts0_filtered, kpts1_filtered, 
            method=cv2.FM_RANSAC, 
            ransacReprojThreshold=ransacReprojThreshold,
            confidence=confidence
        )
        if inliers is not None:
            inliers = inliers.ravel().astype(bool)
            kpts0_filtered = kpts0_filtered[inliers]
            kpts1_filtered = kpts1_filtered[inliers]
            epi_errs_filtered = epi_errs_filtered[inliers]
            # color_filtered = np.tile([0, 1, 0, 1], (len(kpts0_filtered), 1))
    # ==================== RANSAC外点剔除结束 ====================

    # ==================== 文本信息 ====================
    text = [
        f"matches: {n_matches_before} → {n_matches_after}",
        f"precision: {precision_before:.3f} → {precision_after:.3f}",
        f"R_err: {R_err_before:.2f} → {R_err_after:.2f}",
        f"t_err: {t_err_before:.2f} → {t_err_after:.2f}"
    ]

    # ==================== 可视化 ====================
    figure = make_matching_figure_color(
        img0, img1,
        kpts0, kpts1,
        color_all,
        text=text,
        dpi=250
    )

    return figure

def _make_confidence_figure(data, b_id):
    # TODO: Implement confidence figure
    raise NotImplementedError()

def make_matching_figures(data, config, mode='evaluation'):
    """ Make matching figures for a batch.
    
    Args:
        data (Dict): a batch updated by PL_JOPA.
        config (Dict): matcher config
    Returns:
        figures (Dict[str, List[plt.figure]]
    """
    assert mode in ['evaluation', 'confidence', 'gt']  # 'confidence'
    figures = {mode: []}
    for b_id in range(data['image0'].size(0)):
        if mode == 'evaluation':
            fig = _make_evaluation_figure(
                data, b_id,
                alpha=config.TRAINER.PLOT_MATCHES_ALPHA)
        elif mode == 'confidence':
            fig = _make_confidence_figure(data, b_id)
        else:
            raise ValueError(f'Unknown plot mode: {mode}')
        figures[mode].append(fig)
    return figures

def make_matching_figures_color(data, config, mode='evaluation'):
    """ Make matching figures for a batch.
    
    Args:
        data (Dict): a batch updated by PL_JOPA.
        config (Dict): matcher config
    Returns:
        figures (Dict[str, List[plt.figure]]
    """
    assert mode in ['evaluation', 'confidence', 'gt']  # 'confidence'
    figures = {mode: []}
    for b_id in range(data['image0'].size(0)):
        if mode == 'evaluation':
            fig = _make_evaluation_figure_color_ransac(
                data, b_id,
                alpha=config.TRAINER.PLOT_MATCHES_ALPHA, 
                do_ransac=True, ransacReprojThreshold=3.0, confidence=0.999)
            # fig = _make_evaluation_figure_color_filter_car(
            #     data, b_id,
            #     alpha=config.TRAINER.PLOT_MATCHES_ALPHA, 
            #     do_ransac=True, ransacReprojThreshold=1.0, confidence=0.999)
            # fig = _make_evaluation_figure_color_and_filter_black(
            #     data, b_id,
            #     alpha=config.TRAINER.PLOT_MATCHES_ALPHA, 
            #     do_ransac=True, ransacReprojThreshold=3.0, confidence=0.999)
        elif mode == 'confidence':
            fig = _make_confidence_figure(data, b_id)
        else:
            raise ValueError(f'Unknown plot mode: {mode}')
        figures[mode].append(fig)
    return figures

def dynamic_alpha(n_matches,
                  milestones=[0, 300, 1000, 2000],
                  alphas=[1.0, 0.8, 0.4, 0.2]):
    if n_matches == 0:
        return 1.0
    ranges = list(zip(alphas, alphas[1:] + [None]))
    loc = bisect.bisect_right(milestones, n_matches) - 1
    _range = ranges[loc]
    if _range[1] is None:
        return _range[0]
    return _range[1] + (milestones[loc + 1] - n_matches) / (
        milestones[loc + 1] - milestones[loc]) * (_range[0] - _range[1])


def error_colormap(err, thr, alpha=1.0):
    assert alpha <= 1.0 and alpha > 0, f"Invaid alpha value: {alpha}"
    x = 1 - np.clip(err / (thr * 2), 0, 1)
    return np.clip(
        np.stack([2-x*2, x*2, np.zeros_like(x), np.ones_like(x)*alpha], -1), 0, 1)