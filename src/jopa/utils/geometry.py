import torch
from kornia.utils import create_meshgrid
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.colors import ListedColormap
import torch.nn.functional as F

def compute_and_draw_epilines_with_camera_params(data, image_save_dir=None):
    import torch
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import cv2

    # 1. 从 data 中获取图像，并移除批次维度
    image0 = data['image0']
    image1 = data['image1']
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape

    # 检查并移除批次维度
    if image0.dim() == 4 and image0.shape[0] == 1:
        image0 = image0.squeeze(0)
    if image1.dim() == 4 and image1.shape[0] == 1:
        image1 = image1.squeeze(0)

    # 2. 将图像转换为 OpenCV 格式（uint8 类型的 ndarray）
    image0_cv = (image0.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    image1_cv = (image1.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    scale = 1
    # 获取或计算缩放因子
    if 'scale0' in data: 
        # data['scale0'] 形状为 (N, 2)，分别是 x 和 y 方向的缩放因子
        scale0_factors = data['scale0']  # [N, 2]
    else:
        scale0_factors = torch.ones((N, 2), device=device)  # 默认为1

    if 'scale1' in data:
        scale1_factors = data['scale1']  # [N, 2]
    else:
        scale1_factors = torch.ones((N, 2), device=device)  # 默认为1

    # 将整体的下采样缩放因子乘以局部的缩放因子
    scale0_factors *= scale  # [N, 2]
    scale1_factors *= scale  # [N, 2]

    # 相机内参矩阵的拷贝
    K0_c = data['K0'].clone()  # [N, 3, 3]
    K1_c = data['K1'].clone()  # [N, 3, 3]

    # 对于 batch_size = 1 的情况，去除 batch 维度
    K0_c = K0_c.squeeze(0)
    K1_c = K1_c.squeeze(0)

    # 将缩放因子转换为 numpy
    scale0_factors_np = scale0_factors.squeeze(0).cpu().numpy()  # [2]
    scale1_factors_np = scale1_factors.squeeze(0).cpu().numpy()  # [2]

    # 4. 调整相机内参矩阵
    # 对于 K0_c
    K0_c_np = K0_c.cpu().numpy()
    K0_c_np[0, 0] /= scale0_factors_np[0]  # fx / scale_x
    K0_c_np[0, 2] /= scale0_factors_np[0]  # cx / scale_x
    K0_c_np[1, 1] /= scale0_factors_np[1]  # fy / scale_y
    K0_c_np[1, 2] /= scale0_factors_np[1]  # cy / scale_y

    # 对于 K1_c
    K1_c_np = K1_c.cpu().numpy()
    K1_c_np[0, 0] /= scale1_factors_np[0]  # fx / scale_x
    K1_c_np[0, 2] /= scale1_factors_np[0]  # cx / scale_x
    K1_c_np[1, 1] /= scale1_factors_np[1]  # fy / scale_y
    K1_c_np[1, 2] /= scale1_factors_np[1]  # cy / scale_y

    # 5. 处理灰度图像和彩色图像
    if len(image0_cv.shape) == 2 or (len(image0_cv.shape) == 3 and image0_cv.shape[2] == 1):
        gray0 = image0_cv
        image0_color = cv2.cvtColor(image0_cv, cv2.COLOR_GRAY2BGR)
    else:
        gray0 = cv2.cvtColor(image0_cv, cv2.COLOR_BGR2GRAY)
        image0_color = image0_cv

    if len(image1_cv.shape) == 2 or (len(image1_cv.shape) == 3 and image1_cv.shape[2] == 1):
        gray1 = image1_cv
        image1_color = cv2.cvtColor(image1_cv, cv2.COLOR_GRAY2BGR)
    else:
        gray1 = cv2.cvtColor(image1_cv, cv2.COLOR_BGR2GRAY)
        image1_color = image1_cv

    # 6. 使用 SIFT 检测关键点和描述子
    sift = cv2.SIFT_create()
    kpts0_cv, descs0 = sift.detectAndCompute(gray0, None)
    kpts1_cv, descs1 = sift.detectAndCompute(gray1, None)

    # 7. 使用 BFMatcher 进行特征匹配
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descs0, descs1, k=2)

    # 过滤匹配
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    # 检查是否有足够的匹配
    if len(good_matches) < 8:
        print("匹配点数不足，无法绘制极线。")
        return

    # 8. 提取匹配的关键点坐标
    mkpts0 = np.array([kpts0_cv[m.queryIdx].pt for m in good_matches])  # [N, 2]
    mkpts1 = np.array([kpts1_cv[m.trainIdx].pt for m in good_matches])  # [N, 2]

    # 9. 从 data 中提取相机外参
    T_0to1 = data['T_0to1'].squeeze(0).cpu().numpy()  # [4, 4]

    # 10. 计算基础矩阵
    # 10.1 从 T_0to1 提取旋转和平移
    R = T_0to1[:3, :3]  # [3, 3]
    t = T_0to1[:3, 3]   # [3, ]

    # 10.2 计算本质矩阵 E = [t]_x * R
    tx = np.array([
        [0, -t[2], t[1]],
        [t[2], 0, -t[0]],
        [-t[1], t[0], 0]
    ])  # [3, 3]
    E = tx @ R  # [3, 3]

    # 10.3 计算基础矩阵 F = K1_c^{-T} * E * K0_c^{-1}
    F_mat = np.linalg.inv(K1_c_np).T @ E @ np.linalg.inv(K0_c_np)

    # 11. 从匹配中随机采样 20 个点用于绘制极线
    num_samples = min(20, mkpts0.shape[0])
    indices = np.random.choice(mkpts0.shape[0], num_samples, replace=False)
    sample_kpts0 = mkpts0[indices]
    sample_kpts1 = mkpts1[indices]

    # 12. 定义函数绘制极线和对应的匹配点
    def draw_epilines(img1, img2, pts1, pts2, F, which_image):
        """
        img1 – 将在其上绘制极线的图像
        img2 – 包含点的图像
        pts1 – 点的坐标（对应于 img1 的极线）
        pts2 – 对应于 pts1 的匹配点（在 img2 中）
        F – 基础矩阵
        which_image – 指示 computeCorrespondEpilines 中的图像索引
        """
        img1_epilines = img1.copy()

        # 计算极线
        lines = cv2.computeCorrespondEpilines(pts2.reshape(-1,1,2), which_image, F)
        lines = lines.reshape(-1,3)

        # 为每个点和极线生成不同的颜色
        np.random.seed(0)  # 为了可重复性
        colors = [tuple(np.random.randint(0, 255, 3).tolist()) for _ in range(len(lines))]

        for r, pt1, pt2, color in zip(lines, pts1, pts2, colors):
            color = tuple([int(c) for c in color])  # 颜色需要是整数
            x0, y0 = map(int, [0, -r[2]/r[1] ])  # 计算极线的起点
            x1, y1 = map(int, [img1.shape[1], -(r[2]+r[0]*img1.shape[1])/r[1] ])  # 计算极线的终点
            img1_epilines = cv2.line(img1_epilines, (x0,y0), (x1,y1), color,1)
            img1_epilines = cv2.circle(img1_epilines, tuple(pt1.astype(int)),5,color,-1)  # 绘制对应的点
        return img1_epilines

    # 13. 绘制结果
    # 在图像1上绘制图像0的关键点对应的极线，并绘制图像1中的对应点
    img1_with_lines = draw_epilines(image1_color, image0_color, sample_kpts1, sample_kpts0, F_mat.T, which_image=2)

    # 在图像0上绘制图像1的关键点对应的极线，并绘制图像0中的对应点
    img0_with_lines = draw_epilines(image0_color, image1_color, sample_kpts0, sample_kpts1, F_mat.T, which_image=1)

    # 14. 显示或保存结果图像
    if image_save_dir:
        os.makedirs(image_save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(image_save_dir, 'epilines_img1.jpg'), img1_with_lines)
        cv2.imwrite(os.path.join(image_save_dir, 'epilines_img0.jpg'), img0_with_lines)
    else:
        plt.figure(figsize=(15, 5))
        plt.subplot(121)
        plt.imshow(cv2.cvtColor(img0_with_lines, cv2.COLOR_BGR2RGB))
        plt.title('Epilines in Image 0')
        plt.axis('off')

        plt.subplot(122)
        plt.imshow(cv2.cvtColor(img1_with_lines, cv2.COLOR_BGR2RGB))
        plt.title('Epilines in Image 1')
        plt.axis('off')
        plt.show()

    # 15. 验证匹配点是否满足极线约束
    # 计算 x2^T * F * x1，结果应该接近于零
    ones = np.ones((sample_kpts0.shape[0], 1))
    x1_hom = np.hstack([sample_kpts0, ones])  # [N, 3]
    x2_hom = np.hstack([sample_kpts1, ones])  # [N, 3]

    # 计算对称的极线约束误差
    errors = np.abs(np.sum(x2_hom * (F_mat @ x1_hom.T).T, axis=1))
    print("平均极线约束误差：", np.mean(errors))

    # 如果需要，可以设置一个阈值，打印不满足极线约束的点数
    threshold = 1.0  # 可以根据需要调整
    num_outliers = np.sum(errors > threshold)
    print(f"误差大于 {threshold} 的点数：", num_outliers)

def compute_and_draw_epilines(data, image_save_dir=None):
    import torch
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import cv2

    # 1. 从 data 中获取图像，并移除批次维度
    image0 = data['image0']
    image1 = data['image1']

    # 检查并移除批次维度
    if image0.dim() == 4 and image0.shape[0] == 1:
        image0 = image0.squeeze(0)
    if image1.dim() == 4 and image1.shape[0] == 1:
        image1 = image1.squeeze(0)

    # 2. 将图像转换为 OpenCV 格式（uint8 类型的 ndarray）
    image0_cv = (image0.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    image1_cv = (image1.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    # 3. 打印图像形状，调试用
    print("image0_cv shape:", image0_cv.shape)
    print("image1_cv shape:", image1_cv.shape)

    # 4. 处理灰度图像和彩色图像
    if len(image0_cv.shape) == 2 or (len(image0_cv.shape) == 3 and image0_cv.shape[2] == 1):
        gray0 = image0_cv
        image0_color = cv2.cvtColor(image0_cv, cv2.COLOR_GRAY2BGR)  # 将灰度图转换为 BGR 彩色图像
    else:
        gray0 = cv2.cvtColor(image0_cv, cv2.COLOR_BGR2GRAY)
        image0_color = image0_cv  # 已经是彩色图像

    if len(image1_cv.shape) == 2 or (len(image1_cv.shape) == 3 and image1_cv.shape[2] == 1):
        gray1 = image1_cv
        image1_color = cv2.cvtColor(image1_cv, cv2.COLOR_GRAY2BGR)  # 将灰度图转换为 BGR 彩色图像
    else:
        gray1 = cv2.cvtColor(image1_cv, cv2.COLOR_BGR2GRAY)
        image1_color = image1_cv  # 已经是彩色图像

    # 5. 使用 SIFT 检测关键点和描述子
    sift = cv2.SIFT_create()
    kpts0_cv, descs0 = sift.detectAndCompute(gray0, None)
    kpts1_cv, descs1 = sift.detectAndCompute(gray1, None)

    # 6. 使用 BFMatcher 进行特征匹配
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descs0, descs1, k=2)

    # 过滤匹配
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    # 检查是否有足够的匹配
    if len(good_matches) < 8:
        print("匹配点数不足，无法计算基础矩阵。")
        return

    # 7. 提取匹配的关键点坐标
    mkpts0 = np.array([kpts0_cv[m.queryIdx].pt for m in good_matches])  # [N, 2]
    mkpts1 = np.array([kpts1_cv[m.trainIdx].pt for m in good_matches])  # [N, 2]

    # 8. 使用 RANSAC 计算基础矩阵
    F_mat, inlier_mask = cv2.findFundamentalMat(mkpts0, mkpts1, method=cv2.FM_RANSAC,
                                                 ransacReprojThreshold=1.0, confidence=0.99, maxIters=1000)
    if F_mat is None:
        print("无法计算基础矩阵。")
        return
    inlier_mask = inlier_mask.ravel().astype(bool)  # 转换掩码为布尔数组

    # 9. 过滤内点匹配
    inlier_mkpts0 = mkpts0[inlier_mask]
    inlier_mkpts1 = mkpts1[inlier_mask]

    # 10. 从内点匹配中随机采样 20 个点用于绘制极线
    num_samples = min(20, inlier_mkpts0.shape[0])
    indices = np.random.choice(inlier_mkpts0.shape[0], num_samples, replace=False)
    sample_kpts0 = inlier_mkpts0[indices]
    sample_kpts1 = inlier_mkpts1[indices]

    # 11. 定义函数绘制极线和对应的匹配点
    def draw_epilines(img1, img2, pts1, pts2, F, which_image):
        """
        img1 – 将在其上绘制极线的图像
        img2 – 包含点的图像
        pts1 – 点的坐标（对应于 img1 的极线）
        pts2 – 对应于 pts1 的匹配点（在 img2 中）
        F – 基础矩阵
        which_image – 指示 computeCorrespondEpilines 中的图像索引
        """
        img1_epilines = img1.copy()

        # 计算极线
        lines = cv2.computeCorrespondEpilines(pts2.reshape(-1,1,2), which_image, F)
        lines = lines.reshape(-1,3)

        # 为每个点和极线生成不同的颜色
        np.random.seed(0)  # 为了可重复性
        colors = [tuple(np.random.randint(0, 255, 3).tolist()) for _ in range(len(lines))]

        for r, pt1, pt2, color in zip(lines, pts1, pts2, colors):
            color = tuple([int(c) for c in color])  # 颜色需要是整数
            x0, y0 = map(int, [0, -r[2]/r[1] ])  # 计算极线的起点
            x1, y1 = map(int, [img1.shape[1], -(r[2]+r[0]*img1.shape[1])/r[1] ])  # 计算极线的终点
            img1_epilines = cv2.line(img1_epilines, (x0,y0), (x1,y1), color,1)
            img1_epilines = cv2.circle(img1_epilines, tuple(pt1.astype(int)),5,color,-1)  # 绘制对应的点
        return img1_epilines

    # 12. 绘制结果
    # 在图像1上绘制图像0的关键点对应的极线，并绘制图像1中的对应点
    img1_with_lines = draw_epilines(image1_color, image0_color, sample_kpts1, sample_kpts0, F_mat, which_image=2)

    # 在图像0上绘制图像1的关键点对应的极线，并绘制图像0中的对应点
    img0_with_lines = draw_epilines(image0_color, image1_color, sample_kpts0, sample_kpts1, F_mat, which_image=1)

    # 13. 显示或保存结果图像
    if image_save_dir:
        os.makedirs(image_save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(image_save_dir, 'epilines_img1.jpg'), img1_with_lines)
        cv2.imwrite(os.path.join(image_save_dir, 'epilines_img0.jpg'), img0_with_lines)
    else:
        plt.figure(figsize=(15, 5))
        plt.subplot(121)
        plt.imshow(cv2.cvtColor(img0_with_lines, cv2.COLOR_BGR2RGB))
        plt.title('Epilines in Image 0')
        plt.axis('off')

        plt.subplot(122)
        plt.imshow(cv2.cvtColor(img1_with_lines, cv2.COLOR_BGR2RGB))
        plt.title('Epilines in Image 1')
        plt.axis('off')
        plt.show()

def compute_coarse_epipolar_mask_visualization(data, scale=8, w=1):
    """ 根据JOPA粗特征图分辨率生成极线约束mask """
    # 1. 参数解析与尺寸计算 ------------------------------------------------
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape

    scale = scale * 4
    scale0_factors = torch.ones((N, 2), device=device)  # 默认为1
    scale1_factors = torch.ones((N, 2), device=device)  # 默认为1
    # 获取或计算缩放因子
    if 'scale0' in data: 
        # 使用 clone() 方法创建张量的副本
        scale0_factors = data['scale0'].clone()  # [N, 2]
    else:
        scale0_factors = torch.ones((N, 2), device=device)  # 默认为1

    if 'scale1' in data:
        scale1_factors = data['scale1'].clone()  # [N, 2]
    else:
        scale1_factors = torch.ones((N, 2), device=device)  # 默认为1

    # 将整体的下采样缩放因子乘以局部的缩放因子
    scale0_factors *= scale  # [N, 2]
    scale1_factors *= scale  # [N, 2]

    # 下采样后的尺寸
    h0 = H0 // scale
    w0 = W0 // scale
    h1 = H1 // scale
    w1 = W1 // scale

    # 相机内参矩阵的拷贝
    K0_c = data['K0'].clone()  # [N, 3, 3]
    K1_c = data['K1'].clone()  # [N, 3, 3]

    # 调整相机内参矩阵
    # 对于 K0_c
    K0_c[:, 0, 0] /= scale0_factors[:, 0]  # fx / scale_x
    K0_c[:, 0, 2] /= scale0_factors[:, 0]  # cx / scale_x
    K0_c[:, 1, 1] /= scale0_factors[:, 1]  # fy / scale_y
    K0_c[:, 1, 2] /= scale0_factors[:, 1]  # cy / scale_y

    # 对于 K1_c
    K1_c[:, 0, 0] /= scale1_factors[:, 0]  # fx / scale_x
    K1_c[:, 0, 2] /= scale1_factors[:, 0]  # cx / scale_x
    K1_c[:, 1, 1] /= scale1_factors[:, 1]  # fy / scale_y
    K1_c[:, 1, 2] /= scale1_factors[:, 1]  # cy / scale_y

    # 3. 极线约束计算（批量处理）-----------------------------------------
    batch_mask = []
    for b in range(N):
        # 单样本处理
        K0_c_np = K0_c[b].cpu().numpy()  # [3, 3]
        K1_c_np = K1_c[b].cpu().numpy()  # [3, 3]
        T_0to1 = data['T_0to1'][b].cpu().numpy()  # [4, 4]
        R = T_0to1[:3, :3]  # [3, 3]
        t = T_0to1[:3, 3]   # [3, ]

        # 计算本质矩阵 E = [t]_x * R
        tx = np.array([
            [0, -t[2], t[1]],
            [t[2], 0, -t[0]],
            [-t[1], t[0], 0]
        ])  # [3, 3]
        E = tx @ R  # [3, 3]

        # 计算基础矩阵 F = K1_c^{-T} * E * K0_c^{-1}
        F_mat = np.linalg.inv(K1_c_np).T @ E @ np.linalg.inv(K0_c_np)
        F_mat = torch.from_numpy(F_mat).float().to(device)  # [3, 3]

        # 计算掩码，使用降采样后的尺寸
        masks_left_to_right = compute_all_epipolar_masks_left_to_right(
            h0, w0, h1, w1, F_mat, w, device='cpu'
        )  # [h0*w0, h1, w1]
        masks_right_to_left = compute_all_epipolar_masks_right_to_left(
            h0, w0, h1, w1, F_mat.T, w, device='cpu'
        )  # [h1*w1, h0, w0]

        # 提取图像
        left_image = data['image0'][b].permute(1, 2, 0).cpu().numpy()  # [H0, W0, C]
        right_image = data['image1'][b].permute(1, 2, 0).cpu().numpy()  # [H1, W1, C]

        # 选定左图中的像素索引和坐标 (在降采样后的图像上)
        x0_ds = 50  # 降采样后的 x 坐标
        y0_ds = 30  # 降采样后的 y 坐标
        idx_left = y0_ds * w0 + x0_ds  # 降采样后的像素索引

        # 降采样之前的像素坐标
        x0 = x0_ds * scale
        y0 = y0_ds * scale

        # 提取选定像素在右图中的掩码
        mask_lr = masks_left_to_right[idx_left].cpu().numpy()  # [h1, w1]

        # 将掩码上采样回原始尺寸
        mask_lr_upsampled = F.interpolate(
            torch.tensor(mask_lr, dtype=torch.float32).unsqueeze(0).unsqueeze(0),
            size=(H1, W1), mode='nearest'
        ).squeeze().numpy()  # [H1, W1]

        # 创建可视化
        fig, axs = plt.subplots(1, 2, figsize=(15, 10))
        # 左图上标记选定的像素点
        axs[0].imshow(left_image)
        axs[0].plot(x0, y0, 'ro', markersize=10)
        axs[0].set_title('Left Image with Selected Pixel')
        axs[0].axis('off')

        # 在右图上叠加掩码
        cmap = ListedColormap(['none', 'red'])
        axs[1].imshow(right_image)
        axs[1].imshow(mask_lr_upsampled, cmap=cmap, alpha=0.5)
        axs[1].set_title('Right Image with Epipolar Mask Overlay')
        axs[1].axis('off')

        plt.tight_layout()
        plt.savefig('epipolar_mask_left_to_right.png')
        plt.close(fig)

        # 选定右图中的像素索引和坐标 (在降采样后的图像上)
        x1_ds = 50
        y1_ds = 30
        idx_right = y1_ds * w1 + x1_ds

        # 降采样之前的像素坐标
        x1 = x1_ds * scale
        y1 = y1_ds * scale

        # 提取选定像素在左图中的掩码
        mask_rl = masks_right_to_left[idx_right].cpu().numpy()  # [h0, w0]

        # 将掩码上采样回原始尺寸
        mask_rl_upsampled = F.interpolate(
            torch.tensor(mask_rl, dtype=torch.float32).unsqueeze(0).unsqueeze(0),
            size=(H0, W0), mode='nearest'
        ).squeeze().numpy()  # [H0, W0]

        # 创建可视化
        fig, axs = plt.subplots(1, 2, figsize=(15, 10))
        # 右图上标记选定的像素点
        axs[0].imshow(right_image)
        axs[0].plot(x1, y1, 'ro', markersize=10)
        axs[0].set_title('Right Image with Selected Pixel')
        axs[0].axis('off')

        # 在左图上叠加掩码
        axs[1].imshow(left_image)
        axs[1].imshow(mask_rl_upsampled, cmap=cmap, alpha=0.5)
        axs[1].set_title('Left Image with Epipolar Mask Overlay')
        axs[1].axis('off')

        plt.tight_layout()
        plt.savefig('epipolar_mask_right_to_left.png')
        plt.close(fig)

        # 继续您的循环其他部分
        mask = mask.squeeze(dim=-1)
        batch_mask.append(mask)
    
    return torch.stack(batch_mask, dim=0)
    # return torch.stack(batch_mask, dim=0) * (-1e9)

def compute_coarse_epipolar_mask_visualization_vectorized(data, scale=8, w=1):
    """ 根据JOPA粗特征图分辨率生成极线约束mask """
    # 1. 参数解析与尺寸计算 ------------------------------------------------
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape

    scale = scale * 4
    scale0_factors = torch.ones((N, 2), device=device)  # 默认为1
    scale1_factors = torch.ones((N, 2), device=device)  # 默认为1
    # 获取或计算缩放因子
    if 'scale0' in data: 
        # 使用 clone() 方法创建张量的副本
        scale0_factors = data['scale0'].clone()  # [N, 2]
    else:
        scale0_factors = torch.ones((N, 2), device=device)  # 默认为1

    if 'scale1' in data:
        scale1_factors = data['scale1'].clone()  # [N, 2]
    else:
        scale1_factors = torch.ones((N, 2), device=device)  # 默认为1

    # 将整体的下采样缩放因子乘以局部的缩放因子
    scale0_factors *= scale  # [N, 2]
    scale1_factors *= scale  # [N, 2]

    # 下采样后的尺寸
    h0 = H0 // scale
    w0 = W0 // scale
    h1 = H1 // scale
    w1 = W1 // scale

    # 相机内参矩阵的拷贝
    K0_c = data['K0'].clone()  # [N, 3, 3]
    K1_c = data['K1'].clone()  # [N, 3, 3]

    # 调整相机内参矩阵
    # 对于 K0_c
    K0_c[:, 0, 0] /= scale0_factors[:, 0]  # fx / scale_x
    K0_c[:, 0, 2] /= scale0_factors[:, 0]  # cx / scale_x
    K0_c[:, 1, 1] /= scale0_factors[:, 1]  # fy / scale_y
    K0_c[:, 1, 2] /= scale0_factors[:, 1]  # cy / scale_y

    # 对于 K1_c
    K1_c[:, 0, 0] /= scale1_factors[:, 0]  # fx / scale_x
    K1_c[:, 0, 2] /= scale1_factors[:, 0]  # cx / scale_x
    K1_c[:, 1, 1] /= scale1_factors[:, 1]  # fy / scale_y
    K1_c[:, 1, 2] /= scale1_factors[:, 1]  # cy / scale_y
    
    # 批量处理
    batch_mask = []
    for b in range(N):
        # 单样本处理
        K0_c_np = K0_c[b].cpu().numpy()  # [3, 3]
        K1_c_np = K1_c[b].cpu().numpy()  # [3, 3]
        T_0to1 = data['T_0to1'][b].cpu().numpy()  # [4, 4]
        R = T_0to1[:3, :3]  # [3, 3]
        t = T_0to1[:3, 3]   # [3, ]

        # 计算本质矩阵 E = [t]_x * R
        tx = np.array([
            [0, -t[2], t[1]],
            [t[2], 0, -t[0]],
            [-t[1], t[0], 0]
        ])  # [3, 3]
        E = tx @ R  # [3, 3]

        # 计算基础矩阵 F = K1_c^{-T} * E * K0_c^{-1}
        F_mat = np.linalg.inv(K1_c_np).T @ E @ np.linalg.inv(K0_c_np)
        F_mat = torch.from_numpy(F_mat).float().to(device)  # [3, 3]

        # 计算掩码，使用降采样后的尺寸
        masks_left_to_right = compute_all_epipolar_masks_vectorized(
            h0, w0, h1, w1, F_mat, w, device='cpu'
        )  # [h0*w0, h1*w1]
        masks_right_to_left = compute_all_epipolar_masks_vectorized(
            h1, w1, h0, w0, F_mat.T, w, device='cpu'
        )  # [h1*w1, h0*w0]

        # 提取图像
        left_image = data['image0'][b].permute(1, 2, 0).cpu().numpy()  # [H0, W0, C]
        right_image = data['image1'][b].permute(1, 2, 0).cpu().numpy()  # [H1, W1, C]

        # 选定左图中的像素索引和坐标 (在降采样后的图像上)
        x0_ds = 50  # 降采样后的 x 坐标
        y0_ds = 30  # 降采样后的 y 坐标
        idx_left = y0_ds * w0 + x0_ds  # 降采样后的像素索引

        # 降采样之前的像素坐标
        x0 = x0_ds * scale
        y0 = y0_ds * scale

        # 提取选定像素在右图中的掩码
        mask_lr = masks_left_to_right[idx_left]  # [H1*W1]
        # 将掩码重塑为图像大小
        mask_lr = mask_lr.reshape(h1, w1)  # [h1, w1]

        # 将掩码上采样回原始尺寸
        mask_lr_upsampled = F.interpolate(
            mask_lr.float().unsqueeze(0).unsqueeze(0),
            size=(H1, W1), mode='nearest'
        ).squeeze().cpu().numpy()  # [H1, W1]

        # 创建可视化
        fig, axs = plt.subplots(1, 2, figsize=(15, 10))
        # 左图上标记选定的像素点
        axs[0].imshow(left_image)
        axs[0].plot(x0, y0, 'ro', markersize=10)
        axs[0].set_title('Left Image with Selected Pixel')
        axs[0].axis('off')

        # 在右图上叠加掩码
        cmap = ListedColormap(['none', 'red'])
        axs[1].imshow(right_image)
        axs[1].imshow(mask_lr_upsampled, cmap=cmap, alpha=0.5)
        axs[1].set_title('Right Image with Epipolar Mask Overlay')
        axs[1].axis('off')

        plt.tight_layout()
        plt.savefig('epipolar_mask_left_to_right.png')
        plt.close(fig)

        # 选定右图中的像素索引和坐标 (在降采样后的图像上)
        x1_ds = 50
        y1_ds = 30
        idx_right = y1_ds * w1 + x1_ds

        # 降采样之前的像素坐标
        x1 = x1_ds * scale
        y1 = y1_ds * scale

        # 提取选定像素在左图中的掩码
        mask_rl = masks_right_to_left[idx_right]  # [H0*W0]
        # 将掩码重塑为左图大小
        mask_rl = mask_rl.reshape(h0, w0)  # [h0, w0]

        # 将掩码上采样回原始尺寸
        mask_rl_upsampled = F.interpolate(
            mask_rl.float().unsqueeze(0).unsqueeze(0),
            size=(H0, W0), mode='nearest'
        ).squeeze().cpu().numpy()  # [H0, W0]

        # 创建可视化
        fig, axs = plt.subplots(1, 2, figsize=(15, 10))
        # 右图上标记选定的像素点
        axs[0].imshow(right_image)
        axs[0].plot(x1, y1, 'ro', markersize=10)
        axs[0].set_title('Right Image with Selected Pixel')
        axs[0].axis('off')

        # 在左图上叠加掩码
        axs[1].imshow(left_image)
        axs[1].imshow(mask_rl_upsampled, cmap=cmap, alpha=0.5)
        axs[1].set_title('Left Image with Epipolar Mask Overlay')
        axs[1].axis('off')

        plt.tight_layout()
        plt.savefig('epipolar_mask_right_to_left.png')
        plt.close(fig)

        # 求并集
        merged_mask_union = masks_left_to_right | masks_right_to_left.T
        # 求交集
        merged_mask_intersection = masks_left_to_right & masks_right_to_left.T
        batch_mask.append(merged_mask_intersection.to(device))

    # return torch.stack(batch_mask, dim=0) * (-1e9)
    return torch.stack(batch_mask, dim=0)

# 使用相机位姿对特征点进行过滤
def filter_matches_with_poses(data, threshold=1e-4):
    """
    使用相机位姿和基础矩阵对匹配进行过滤
    """
    device = data['image0'].device
    N = data['bs']  # 批次大小

    # 获取相机内参矩阵并调整比例
    K0_c = data['K0'].clone()  # [N, 3, 3]
    K1_c = data['K1'].clone()  # [N, 3, 3]
    scale0_factors = torch.ones((N, 2), device=device)
    scale1_factors = torch.ones((N, 2), device=device)
    if 'scale0' in data:
        scale0_factors = data['scale0'].clone()
    if 'scale1' in data:
        scale1_factors = data['scale1'].clone()

    # # 计算下采样比例
    # scale = data['hw0_i'][0] / data['hw0_c'][0]  # 假设所有图片尺寸相同
    # scale0_factors *= scale
    # scale1_factors *= scale

    # 调整相机内参矩阵 K0_c
    K0_c[:, 0, 0] /= scale0_factors[:, 0]
    K0_c[:, 1, 1] /= scale0_factors[:, 1]
    K0_c[:, 0, 2] /= scale0_factors[:, 0]
    K0_c[:, 1, 2] /= scale0_factors[:, 1]

    # 调整相机内参矩阵 K1_c
    K1_c[:, 0, 0] /= scale1_factors[:, 0]
    K1_c[:, 1, 1] /= scale1_factors[:, 1]
    K1_c[:, 0, 2] /= scale1_factors[:, 0]
    K1_c[:, 1, 2] /= scale1_factors[:, 1]

    # 初始化匹配掩码
    M = data['m_bids'].shape[0]  # 总匹配数量
    match_mask = torch.ones(M, dtype=torch.bool, device=device)

    # 对每个批次进行处理
    for b in range(N):
        idxs = (data['m_bids'] == b).nonzero(as_tuple=True)[0]
        if idxs.numel() == 0:
            continue

        pts0 = data['mkpts0_c'][idxs]  # [Nb, 2]
        pts1 = data['mkpts1_c'][idxs]  # [Nb, 2]

        K0_c_b = K0_c[b]  # [3,3]
        K1_c_b = K1_c[b]  # [3,3]
        T_0to1_b = data['T_0to1'][b].cpu().numpy()  # [4, 4]

        # 计算基础矩阵 F
        R = T_0to1_b[:3, :3]
        t = T_0to1_b[:3, 3]

        t_skew = np.array([
            [0, -t[2], t[1]],
            [t[2], 0, -t[0]],
            [-t[1], t[0], 0]
        ])

        E = t_skew @ R
        K0_c_np = K0_c_b.cpu().numpy()
        K1_c_np = K1_c_b.cpu().numpy()
        F_mat = np.linalg.inv(K1_c_np).T @ E @ np.linalg.inv(K0_c_np)
        F_mat_torch = torch.from_numpy(F_mat).to(device).float()  # [3,3]

        # 计算对极几何误差
        pts0_h = torch.cat([pts0, torch.ones(pts0.shape[0], 1, device=device)], dim=1)  # [Nb, 3]
        pts1_h = torch.cat([pts1, torch.ones(pts1.shape[0], 1, device=device)], dim=1)  # [Nb, 3]

        Fx0 = torch.matmul(F_mat_torch, pts0_h.t())  # [3, Nb]
        x1tF = torch.matmul(pts1_h, F_mat_torch)  # [Nb, 3]

        errors = torch.abs(torch.sum(pts1_h * Fx0.t(), dim=1))  # [Nb]
        denom = Fx0[0, :] ** 2 + Fx0[1, :] ** 2 + x1tF[:, 0] ** 2 + x1tF[:, 1] ** 2  # [Nb]
        distances = errors ** 2 / denom  # [Nb]

        # 根据阈值进行过滤
        inliers = distances < threshold
        match_mask[idxs] = inliers

    # 根据匹配掩码更新匹配结果
    data['m_bids'] = data['m_bids'][match_mask]
    data['mkpts0_c'] = data['mkpts0_c'][match_mask]
    data['mkpts1_c'] = data['mkpts1_c'][match_mask]
    data['mconf'] = data['mconf'][match_mask]

    return match_mask

@torch.no_grad()
def compute_coarse_epipolar_mask(data, scale=8, w=1):
    """ 根据JOPA粗特征图分辨率生成单边的极线约束掩码 """
    # 参数解析与尺寸计算 ------------------------------------------------
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape

    # scale = scale * 4
    scale0_factors = torch.ones((N, 2), device=device)  # 默认为1
    scale1_factors = torch.ones((N, 2), device=device)  # 默认为1

    if 'scale0' in data: 
        scale0_factors = data['scale0'].clone()  # [N, 2]
    if 'scale1' in data:
        scale1_factors = data['scale1'].clone()  # [N, 2]

    # 将整体的下采样缩放因子乘以局部的缩放因子
    scale0_factors *= scale  # [N, 2]
    scale1_factors *= scale  # [N, 2]

    # 下采样后的尺寸
    h0 = H0 // scale
    w0 = W0 // scale
    h1 = H1 // scale
    w1 = W1 // scale

    # 相机内参矩阵的拷贝并调整
    K0_c = data['K0'].clone()  # [N, 3, 3]
    K1_c = data['K1'].clone()  # [N, 3, 3]

    K0_c[:, 0, 0] /= scale0_factors[:, 0]  # fx / scale_x
    K0_c[:, 0, 2] /= scale0_factors[:, 0]  # cx / scale_x
    K0_c[:, 1, 1] /= scale0_factors[:, 1]  # fy / scale_y
    K0_c[:, 1, 2] /= scale0_factors[:, 1]  # cy / scale_y

    K1_c[:, 0, 0] /= scale1_factors[:, 0]  # fx / scale_x
    K1_c[:, 0, 2] /= scale1_factors[:, 0]  # cx / scale_x
    K1_c[:, 1, 1] /= scale1_factors[:, 1]  # fy / scale_y
    K1_c[:, 1, 2] /= scale1_factors[:, 1]  # cy / scale_y

    # 批量处理
    batch_mask0 = []  # 左图到右图
    batch_mask1 = []  # 右图到左图
    for b in range(N):
        # 单样本处理
        K0_c_np = K0_c[b].cpu().numpy()  # [3, 3]
        K1_c_np = K1_c[b].cpu().numpy()  # [3, 3]
        T_0to1 = data['T_0to1'][b].cpu().numpy()  # [4, 4]
        R = T_0to1[:3, :3]  # [3, 3]
        t = T_0to1[:3, 3]   # [3, ]

        # 计算本质矩阵 E = [t]_x * R
        tx = np.array([
            [0, -t[2], t[1]],
            [t[2], 0, -t[0]],
            [-t[1], t[0], 0]
        ])
        E = tx @ R  # [3, 3]

        # 计算基础矩阵 F0 = K1_c^{-T} * E * K0_c^{-1}（左到右）
        F0 = np.linalg.inv(K1_c_np).T @ E @ np.linalg.inv(K0_c_np)
        F0 = torch.from_numpy(F0).float().to(device)  # [3, 3]

        # 计算基础矩阵 F1 = K0_c^{-T} * E.T * K1_c^{-1}（右到左）
        # 也可以直接 F1 = F0.T
        F1 = F0.t()

        # 计算左图到右图的极线约束掩码
        mask0 = compute_all_epipolar_masks_vectorized(
            h0, w0, h1, w1, F0, w, device=device
        )  # [h0*w0, h1*w1]
        batch_mask0.append(mask0.to(device))

        # 计算右图到左图的极线约束掩码
        mask1 = compute_all_epipolar_masks_vectorized(
            h1, w1, h0, w0, F1, w, device=device
        )  # [h1*w1, h0*w0]
        batch_mask1.append(mask1.to(device))

    # 返回两个方向的掩码
    return torch.stack(batch_mask0, dim=0), torch.stack(batch_mask1, dim=0)  # [N, h0*w0, h1*w1], [N, h1*w1, h0*w0]

def compute_all_epipolar_masks_left_to_right(H0, W0, H1, W1, F0, w, device='cpu'):
    """
    计算左图中每个像素点在右图中的极线区域掩码。

    参数：
    - H0, W0: 左图的高度和宽度
    - H1, W1: 右图的高度和宽度
    - F0: [3, 3]，基础矩阵（从左图到右图）
    - w: 标量，距离阈值，表示极线区域的宽度
    - device: 设备，'cpu' 或 'cuda'

    返回：
    - masks: [H0*W0, H1, W1]，每个左图像素在右图中的极线区域掩码
    """
    N0 = H0 * W0  # 左图中的像素总数
    masks = torch.zeros((N0, H1, W1), dtype=torch.uint8, device=device)

    # **确保 F0 在指定设备上**
    F0 = F0.to(device)

    # 生成右图中的所有像素坐标
    y_coords_right = torch.arange(0, H1, device=device)
    x_coords_right = torch.arange(0, W1, device=device)
    yy_right, xx_right = torch.meshgrid(y_coords_right, x_coords_right, indexing='ij')  # [H1, W1]
    ones_right = torch.ones_like(xx_right)
    pts_right = torch.stack([xx_right, yy_right, ones_right], dim=-1).float()  # [H1, W1, 3]

    # 将左图中的像素坐标展开为列表
    y_coords_left = torch.arange(0, H0, device=device)
    x_coords_left = torch.arange(0, W0, device=device)
    yy_left, xx_left = torch.meshgrid(y_coords_left, x_coords_left, indexing='ij')  # [H0, W0]
    xx_left_flat = xx_left.reshape(-1)
    yy_left_flat = yy_left.reshape(-1)

    # 对于左图中的每个像素
    for idx in range(N0):
        x0 = xx_left_flat[idx]
        y0 = yy_left_flat[idx]

        # 确保 x0 和 y0 是标量，并在正确的设备上
        x0 = x0.to(device)
        y0 = y0.to(device)

        # 转换为齐次坐标
        pt_h = torch.stack([x0, y0, torch.tensor(1.0, device=device)])

        # 计算极线参数 l = F0 * pt_h，结果是 [3]
        l = torch.matmul(F0, pt_h)  # l = [a, b, c], 极线方程为 a*x + b*y + c = 0

        # 计算右图中每个像素点到极线的距离：|a*x + b*y + c| / sqrt(a^2 + b^2)
        a, b, c = l
        denom = torch.sqrt(a**2 + b**2 + 1e-8)

        # 计算距离矩阵 dist，形状为 [H1, W1]
        dist = (a * pts_right[..., 0] + b * pts_right[..., 1] + c).abs() / denom  # [H1, W1]

        # 生成掩码，距离小于阈值 w 的位置置为 1
        mask = (dist <= w).to(torch.uint8)  # [H1, W1]

        masks[idx] = mask

    return masks  # [H0*W0, H1, W1]

def compute_all_epipolar_masks_right_to_left(H0, W0, H1, W1, F1, w, device='cpu'):
    """
    计算右图中每个像素点在左图中的极线区域掩码。

    参数：
    - H0, W0: 左图的高度和宽度
    - H1, W1: 右图的高度和宽度
    - F1: [3, 3]，基础矩阵（从右图到左图）
    - w: 标量，距离阈值，表示极线区域的宽度
    - device: 设备，'cpu' 或 'cuda'

    返回：
    - masks: [H1*W1, H0, W0]，每个右图像素在左图中的极线区域掩码
    """
    N1 = H1 * W1  # 右图中的像素总数
    masks = torch.zeros((N1, H0, W0), dtype=torch.uint8, device=device)

    # **确保 F1 在指定设备上**
    F1 = F1.to(device)

    # 生成左图中的所有像素坐标
    y_coords_left = torch.arange(0, H0, device=device)
    x_coords_left = torch.arange(0, W0, device=device)
    yy_left, xx_left = torch.meshgrid(y_coords_left, x_coords_left, indexing='ij')  # [H0, W0]
    ones_left = torch.ones_like(xx_left)
    pts_left = torch.stack([xx_left, yy_left, ones_left], dim=-1).float()  # [H0, W0, 3]

    # 将右图中的像素坐标展开为列表
    y_coords_right = torch.arange(0, H1, device=device)
    x_coords_right = torch.arange(0, W1, device=device)
    yy_right, xx_right = torch.meshgrid(y_coords_right, x_coords_right, indexing='ij')  # [H1, W1]
    xx_right_flat = xx_right.reshape(-1)
    yy_right_flat = yy_right.reshape(-1)

    # 对于右图中的每个像素
    for idx in range(N1):
        x1 = xx_right_flat[idx]
        y1 = yy_right_flat[idx]

        # 确保 x1 和 y1 是标量，并在正确的设备上
        x1 = x1.to(device)
        y1 = y1.to(device)

        # 转换为齐次坐标
        pt_h = torch.stack([x1, y1, torch.tensor(1.0, device=device)])

        # 计算极线参数 l = F1 * pt_h，结果是 [3]
        l = torch.matmul(F1, pt_h)  # l = [a, b, c], 极线方程为 a*x + b*y + c = 0

        # 计算左图中每个像素点到极线的距离：|a*x + b*y + c| / sqrt(a^2 + b^2)
        a, b, c = l
        denom = torch.sqrt(a**2 + b**2 + 1e-8)

        # 计算距离矩阵 dist，形状为 [H0, W0]
        dist = (a * pts_left[..., 0] + b * pts_left[..., 1] + c).abs() / denom  # [H0, W0]

        # 生成掩码，距离小于阈值 w 的位置置为 1
        mask = (dist <= w).to(torch.uint8)  # [H0, W0]

        masks[idx] = mask

    return masks  # [H1*W1, H0, W0]

def compute_all_epipolar_masks_vectorized(H0, W0, H1, W1, F0, w, device='cpu'):
    """
    计算左图中每个像素点在右图中的极线区域掩码。

    参数：
    - H0, W0: 左图的高度和宽度
    - H1, W1: 右图的高度和宽度
    - F0: [3, 3]，基础矩阵（从左图到右图）
    - w: 标量，距离阈值，表示极线区域的宽度
    - device: 设备，'cpu' 或 'cuda'

    返回：
    - masks: [H0*W0, H1*W1]，每个左图像素在右图中的极线区域掩码
    """
    N0 = H0 * W0  # 左图中的像素总数
    N1 = H1 * W1  # 右图中的像素总数

    # **确保 F0 在指定设备上**
    F0 = F0.to(device)

    # 生成左图中的像素坐标 (齐次坐标)
    y_coords_left = torch.arange(0, H0, device=device)
    x_coords_left = torch.arange(0, W0, device=device)
    yy_left, xx_left = torch.meshgrid(y_coords_left, x_coords_left, indexing='ij')  # [H0, W0]
    ones_left = torch.ones_like(xx_left)
    pts_left = torch.stack([xx_left, yy_left, ones_left], dim=-1).float()  # [H0, W0, 3]
    pts_left_flat = pts_left.reshape(-1, 3).T  # [3, N0]

    # 生成右图中的像素坐标 (齐次坐标)
    y_coords_right = torch.arange(0, H1, device=device)
    x_coords_right = torch.arange(0, W1, device=device)
    yy_right, xx_right = torch.meshgrid(y_coords_right, x_coords_right, indexing='ij')  # [H1, W1]
    ones_right = torch.ones_like(xx_right)
    pts_right = torch.stack([xx_right, yy_right, ones_right], dim=-1).float()  # [H1, W1, 3]
    pts_right_flat = pts_right.reshape(-1, 3).T  # [3, N1]

    # 计算左图中所有像素的极线参数 l = F0 * pts_left_flat，结果是 [3, N0]
    l = F0 @ pts_left_flat  # [3, N0]

    # 计算极线参数的范数，用于归一化
    a = l[0, :]  # [N0]
    b = l[1, :]  # [N0]
    c = l[2, :]  # [N0]
    denom = torch.sqrt(a**2 + b**2 + 1e-8)  # [N0]

    # 计算所有右图像素到所有极线的距离，结果是 [N0, N1]
    numerator = l.T @ pts_right_flat  # [N0, N1]
    dist = numerator.abs() / denom.unsqueeze(1)  # [N0, N1]

    # 生成掩码，距离小于阈值 w 的位置置为 1
    masks = (dist <= w).to(torch.uint8)  # [N0, N1]

    return masks  # [H0*W0, H1*W1]

def compute_vectorized_epipolar_constraint(pts0, pts1, F0, F1, w):
    """
    向量化极线约束计算，支持批次维度。

    参数：
    - pts0: [N, N0, 2]
    - pts1: [N, N1, 2]
    - F0: [N, 3, 3]
    - F1: [N, 3, 3]
    - w: 标量或张量
    """
    # 转换为齐次坐标
    pts0_h = torch.cat([pts0, torch.ones_like(pts0[..., :1])], dim=-1)  # [N, N0, 3]
    pts1_h = torch.cat([pts1, torch.ones_like(pts1[..., :1])], dim=-1)  # [N, N1, 3]

    # 正向约束计算
    F0_T = F0.transpose(-2, -1)  # [N, 3, 3]
    l1 = torch.matmul(pts0_h, F0_T)  # [N, N0, 3]

    l1_exp = l1.unsqueeze(2)  # [N, N0, 1, 3]
    pts1_exp = pts1_h.unsqueeze(1)  # [N, 1, N1, 3]
    dist0 = (l1_exp * pts1_exp).sum(dim=-1)  # [N, N0, N1]
    dist0 = dist0.abs() / (l1[..., :2].norm(dim=-1, keepdim=True).unsqueeze(2) + 1e-8)  # [N, N0, 1]

    # 反向约束计算
    F1_T = F1.transpose(-2, -1)  # [N, 3, 3]
    l0 = torch.matmul(pts1_h, F1_T)  # [N, N1, 3]

    l0_exp = l0.unsqueeze(2)  # [N, N1, 1, 3]
    pts0_exp = pts0_h.unsqueeze(1)  # [N, 1, N0, 3]
    dist1 = (l0_exp * pts0_exp).sum(dim=-1)  # [N, N1, N0]
    dist1 = dist1.abs() / (l0[..., :2].norm(dim=-1, keepdim=True).unsqueeze(2) + 1e-8)  # [N, N1, 1]

    # 调整 dist1 的维度
    dist1_T = dist1.transpose(1, 2)  # [N, N0, N1]

    # 联合约束
    mask = (dist0 <= w) | (dist1_T <= w)  # [N, N0, N1]
    return mask.float()

def skew_symmetric(t):
    """ 构建反对称矩阵 """
    assert t.shape[-1] == 3, "Input tensor t must have shape (..., 3)"

    tx, ty, tz = t[..., 0], t[..., 1], t[..., 2]
    O = torch.zeros_like(tx)

    skew = torch.stack([
        torch.stack([ O, -tz,  ty], dim=-1),
        torch.stack([ tz,  O, -tx], dim=-1),
        torch.stack([-ty, tx,   O], dim=-1)
    ], dim=-2)

    return skew

def compute_fundamental_matrix_pair(K0, K1, T_0to1, T_1to0):
    """
    计算基础矩阵 F0 和 F1

    参数：
    - K0, K1: 内参矩阵，形状为 (N, 3, 3)
    - T_0to1, T_1to0: 位姿变换矩阵，形状为 (N, 4, 4)
    """

    # 提取旋转和平移
    R0, t0 = T_0to1[:3, :3], T_0to1[:3, 3]
    R1, t1 = T_1to0[:3, :3], T_1to0[:3, 3]

    # 计算基础矩阵 F
    t_x0 = skew_symmetric(t0)  # t0 的形状为 (N, 3)
    F0 = K1.transpose(-2, -1) @ t_x0 @ R0 @ torch.inverse(K0)

    t_x1 = skew_symmetric(t1)
    F1 = K0.transpose(-2, -1) @ t_x1 @ R1 @ torch.inverse(K1)

    return F0, F1

@torch.no_grad()
def warp_kpts(kpts0, depth0, depth1, T_0to1, K0, K1):
    """ Warp kpts0 from I0 to I1 with depth, K and Rt
    Also check covisibility and depth consistency.
    Depth is consistent if relative error < 0.2 (hard-coded).
    
    Args:
        kpts0 (torch.Tensor): [N, L, 2] - <x, y>,
        depth0 (torch.Tensor): [N, H, W],
        depth1 (torch.Tensor): [N, H, W],
        T_0to1 (torch.Tensor): [N, 3, 4],
        K0 (torch.Tensor): [N, 3, 3],
        K1 (torch.Tensor): [N, 3, 3],
    Returns:
        calculable_mask (torch.Tensor): [N, L]
        warped_keypoints0 (torch.Tensor): [N, L, 2] <x0_hat, y1_hat>
    """
    kpts0_long = kpts0.round().long()

    # Sample depth, get calculable_mask on depth != 0
    kpts0_depth = torch.stack(
        [depth0[i, kpts0_long[i, :, 1], kpts0_long[i, :, 0]] for i in range(kpts0.shape[0])], dim=0
    )  # (N, L)
    nonzero_mask = kpts0_depth != 0

    # Unproject
    kpts0_h = torch.cat([kpts0, torch.ones_like(kpts0[:, :, [0]])], dim=-1) * kpts0_depth[..., None]  # (N, L, 3)
    kpts0_cam = K0.inverse() @ kpts0_h.transpose(2, 1)  # (N, 3, L)

    # Rigid Transform
    w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]    # (N, 3, L)
    w_kpts0_depth_computed = w_kpts0_cam[:, 2, :]

    # Project
    w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1)  # (N, L, 3)
    w_kpts0 = w_kpts0_h[:, :, :2] / (w_kpts0_h[:, :, [2]] + 1e-4)  # (N, L, 2), +1e-4 to avoid zero depth

    # Covisible Check
    h, w = depth1.shape[1:3]
    covisible_mask = (w_kpts0[:, :, 0] > 0) * (w_kpts0[:, :, 0] < w-1) * \
        (w_kpts0[:, :, 1] > 0) * (w_kpts0[:, :, 1] < h-1)
    w_kpts0_long = w_kpts0.long()
    w_kpts0_long[~covisible_mask, :] = 0

    w_kpts0_depth = torch.stack(
        [depth1[i, w_kpts0_long[i, :, 1], w_kpts0_long[i, :, 0]] for i in range(w_kpts0_long.shape[0])], dim=0
    )  # (N, L)
    consistent_mask = ((w_kpts0_depth - w_kpts0_depth_computed) / w_kpts0_depth).abs() < 0.2
    valid_mask = nonzero_mask * covisible_mask * consistent_mask

    return valid_mask, w_kpts0
