import torch
import cv2
import numpy as np
from collections import OrderedDict
from loguru import logger
from kornia.geometry.epipolar import numeric
from kornia.geometry.conversions import convert_points_to_homogeneous
import pprint


# --- METRICS ---

def relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0):
    # angle error between 2 vectors
    t_gt = T_0to1[:3, 3]
    n = np.linalg.norm(t) * np.linalg.norm(t_gt)
    t_err = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / n, -1.0, 1.0)))
    t_err = np.minimum(t_err, 180 - t_err)  # handle E ambiguity
    if np.linalg.norm(t_gt) < ignore_gt_t_thr:  # pure rotation is challenging
        t_err = 0

    # angle error between 2 rotation matrices
    R_gt = T_0to1[:3, :3]
    cos = (np.trace(np.dot(R.T, R_gt)) - 1) / 2
    cos = np.clip(cos, -1., 1.)  # handle numercial errors
    R_err = np.rad2deg(np.abs(np.arccos(cos)))

    return t_err, R_err


def symmetric_epipolar_distance(pts0, pts1, E, K0, K1):
    """Squared symmetric epipolar distance.
    This can be seen as a biased estimation of the reprojection error.
    Args:
        pts0 (torch.Tensor): [N, 2]
        E (torch.Tensor): [3, 3]
    """
    pts0 = (pts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    pts1 = (pts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]
    pts0 = convert_points_to_homogeneous(pts0)
    pts1 = convert_points_to_homogeneous(pts1)

    Ep0 = pts0 @ E.T  # [N, 3]
    p1Ep0 = torch.sum(pts1 * Ep0, -1)  # [N,]
    Etp1 = pts1 @ E  # [N, 3]

    d = p1Ep0**2 * (1.0 / (Ep0[:, 0]**2 + Ep0[:, 1]**2) + 1.0 / (Etp1[:, 0]**2 + Etp1[:, 1]**2))  # N
    return d

def apply_inverse_affine_to_points(points, angle, img_shape):
    """
    points: (N,2) numpy array
    angle: float, 旋转角度
    img_shape: (H, W)
    返回: (N,2) numpy array, 逆旋转后的点
    """
    h, w = img_shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    inv_rot_mat = cv2.invertAffineTransform(rot_mat)
    points_h = np.concatenate([points, np.ones((points.shape[0],1))], axis=1)  # (N,3)
    points_inv = (inv_rot_mat @ points_h.T).T  # (N,2)
    return points_inv

def rotate_image_color_tensor(img, angle):
    # img: torch tensor, shape (H, W, 3) or (3, H, W)
    if isinstance(img, torch.Tensor):
        if img.ndim == 3 and img.shape[0] in [1, 3]:  # [C, H, W]
            img_np = img.permute(1, 2, 0).cpu().numpy()
        else:  # [H, W, 3]
            img_np = img.cpu().numpy()
        device = img.device
        dtype = img.dtype
    else:
        img_np = img
        device = None
        dtype = None
    img_np = img_np.astype(np.uint8)
    h, w = img_np.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)
    # 判断是彩色还是灰度
    if img_np.ndim == 3 and img_np.shape[2] == 3:
        borderValue = (0, 0, 0)  # 黑色
    else:
        borderValue = 0  # 灰度
    img_rot = cv2.warpAffine(img_np, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=borderValue)
    if img_rot.ndim == 2:  # 单通道
        img_rot = img_rot[..., None]
    img_rot = torch.from_numpy(img_rot)
    if isinstance(img, torch.Tensor):
        img_rot = img_rot.type(dtype)
        if img.ndim == 3 and img.shape[0] in [1, 3]:
            img_rot = img_rot.permute(2, 0, 1)
        if device is not None:
            img_rot = img_rot.to(device)
    return img_rot

def rotate_image_tensor(img, angle):
    # img: torch tensor, shape (1, H, W) or (H, W)
    # angle: float, degrees, clockwise
    # output: same shape, rotated
    if isinstance(img, torch.Tensor):
        img_np = img.squeeze().cpu().numpy()
    else:
        img_np = img
    h, w = img_np.shape
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, -angle, 1.0)  # 逆向旋转
    img_rot = cv2.warpAffine(img_np, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    img_rot = img_rot[None] if img_rot.ndim == 2 else img_rot
    return torch.from_numpy(img_rot).to(img.device).type(img.dtype)

def compute_symmetrical_epipolar_errors(data):
    """ 
    Update:
        data (dict):{"epi_errs": [M]}
    """
    Tx = numeric.cross_product_matrix(data['T_0to1'][:, :3, 3])
    E_mat = Tx @ data['T_0to1'][:, :3, :3]

    m_bids = data['m_bids']
    pts0 = data['mkpts0_f']
    pts1 = data['mkpts1_f']

    epi_errs = []
    for bs in range(Tx.size(0)):
        mask = m_bids == bs
        epi_errs.append(
            symmetric_epipolar_distance(pts0[mask], pts1[mask], E_mat[bs], data['K0'][bs], data['K1'][bs]))
    epi_errs = torch.cat(epi_errs, dim=0)

    data.update({'epi_errs': epi_errs})


def estimate_pose(kpts0, kpts1, K0, K1, thresh, conf=0.99999):
    if len(kpts0) < 5:
        return None
    # normalize keypoints
    kpts0 = (kpts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    kpts1 = (kpts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]

    # normalize ransac threshold
    ransac_thr = thresh / np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]])

    # compute pose with cv2
    E, mask = cv2.findEssentialMat(
        kpts0, kpts1, np.eye(3), threshold=ransac_thr, prob=conf, method=cv2.RANSAC)
    if E is None:
        print("\nE is None while trying to recover pose.\n")
        return None

    # recover pose from E
    best_num_inliers = 0
    ret = None
    for _E in np.split(E, len(E) / 3):
        n, R, t, _ = cv2.recoverPose(_E, kpts0, kpts1, np.eye(3), 1e9, mask=mask)
        if n > best_num_inliers:
            ret = (R, t[:, 0], mask.ravel() > 0)
            best_num_inliers = n

    return ret


def estimate_lo_pose(kpts0, kpts1, K0, K1, thresh, conf=0.99999):
    from .warppers import Camera, Pose
    import poselib
    camera0, camera1 = Camera.from_calibration_matrix(K0).float(), Camera.from_calibration_matrix(K1).float()
    pts0, pts1 = kpts0, kpts1

    M, info = poselib.estimate_relative_pose(
        pts0,
        pts1,
        camera0.to_cameradict(),
        camera1.to_cameradict(),
        {
            "max_epipolar_error": thresh,
        },
    )
    success = M is not None and ( ((M.t != [0., 0., 0.]).all()) or ((M.q != [1., 0., 0., 0.]).all()) )
    if success:
        M = Pose.from_Rt(torch.tensor(M.R), torch.tensor(M.t)) # .to(pts0)
        # print(M)
    else:
        M = Pose.from_4x4mat(torch.eye(4).numpy()) # .to(pts0)
        # print(M)

    estimation = {
        "success": success,
        "M_0to1": M,
        "inliers": torch.tensor(info.pop("inliers")), # .to(pts0),
        **info,
    }
    return estimation


def compute_pose_errors(data, config):
    """ 
    Update:
        data (dict):{
            "R_errs" List[float]: [N]
            "t_errs" List[float]: [N]
            "inliers" List[np.ndarray]: [N]
        }
    """
    pixel_thr = config.TRAINER.RANSAC_PIXEL_THR  # 0.5
    conf = config.TRAINER.RANSAC_CONF  # 0.99999
    RANSAC = config.TRAINER.POSE_ESTIMATION_METHOD
    data.update({'R_errs': [], 't_errs': [], 'inliers': []})

    m_bids = data['m_bids'].cpu().numpy()
    pts0 = data['mkpts0_f'].cpu().numpy()
    pts1 = data['mkpts1_f'].cpu().numpy()
    K0 = data['K0'].cpu().numpy()
    K1 = data['K1'].cpu().numpy()
    T_0to1 = data['T_0to1'].cpu().numpy()

    for bs in range(K0.shape[0]):
        mask = m_bids == bs
        if config.JOPA.EVAL_TIMES >= 1:
            bpts0, bpts1 = pts0[mask], pts1[mask]
            R_list, T_list, inliers_list = [], [], []
            # for _ in range(config.JOPA.EVAL_TIMES):
            for _ in range(5):
                shuffling = np.random.permutation(np.arange(len(bpts0)))
                if _ >= config.JOPA.EVAL_TIMES:
                    continue
                bpts0 = bpts0[shuffling]
                bpts1 = bpts1[shuffling]
                
                if RANSAC == 'RANSAC':
                    ret = estimate_pose(bpts0, bpts1, K0[bs], K1[bs], pixel_thr, conf=conf)
                    if ret is None:
                        R_list.append(np.inf)
                        T_list.append(np.inf)
                        inliers_list.append(np.array([]).astype(bool))
                    else:
                        R, t, inliers = ret
                        t_err, R_err = relative_pose_error(T_0to1[bs], R, t, ignore_gt_t_thr=0.0)
                        R_list.append(R_err)
                        T_list.append(t_err)
                        inliers_list.append(inliers)

                elif RANSAC == 'LO-RANSAC':
                    est = estimate_lo_pose(bpts0, bpts1, K0[bs], K1[bs], pixel_thr, conf=conf)
                    if not est["success"]:
                        R_list.append(90)
                        T_list.append(90)
                        inliers_list.append(np.array([]).astype(bool))
                    else:
                        M = est["M_0to1"]
                        inl = est["inliers"].numpy()
                        t_error, r_error = relative_pose_error(T_0to1[bs], M.R, M.t, ignore_gt_t_thr=0.0)
                        R_list.append(r_error)
                        T_list.append(t_error)
                        inliers_list.append(inl)
                else:
                    raise ValueError(f"Unknown RANSAC method: {RANSAC}")

            data['R_errs'].append(R_list)
            data['t_errs'].append(T_list)
            data['inliers'].append(inliers_list[0])

def compute_pose_errors_no_config(data):
    pixel_thr = 0.5
    conf = 0.99999
    RANSAC = 'RANSAC'
    eval_times = 5
    data.update({'R_errs': [], 't_errs': [], 'inliers': []})
    m_bids = data['m_bids'].cpu().numpy() if hasattr(data['m_bids'], 'cpu') else data['m_bids']
    pts0 = data['mkpts0_f'].cpu().numpy() if hasattr(data['mkpts0_f'], 'cpu') else data['mkpts0_f']
    pts1 = data['mkpts1_f'].cpu().numpy() if hasattr(data['mkpts1_f'], 'cpu') else data['mkpts1_f']
    K0 = data['K0'].cpu().numpy() if hasattr(data['K0'], 'cpu') else data['K0']
    K1 = data['K1'].cpu().numpy() if hasattr(data['K1'], 'cpu') else data['K1']
    T_0to1 = data['T_0to1'].cpu().numpy() if hasattr(data['T_0to1'], 'cpu') else data['T_0to1']
    for bs in range(K0.shape[0]):
        mask = m_bids == bs
        bpts0, bpts1 = pts0[mask], pts1[mask]
        R_list, T_list, inliers_list = [], [], []
        for _ in range(eval_times):
            shuffling = np.random.permutation(np.arange(len(bpts0)))
            bpts0 = bpts0[shuffling]
            bpts1 = bpts1[shuffling]
            from src.utils.metrics import estimate_pose, relative_pose_error
            ret = estimate_pose(bpts0, bpts1, K0[bs], K1[bs], pixel_thr, conf=conf)
            if ret is None:
                R_list.append(np.inf)
                T_list.append(np.inf)
                inliers_list.append(np.array([]).astype(bool))
            else:
                R, t, inliers = ret
                t_err, R_err = relative_pose_error(T_0to1[bs], R, t, ignore_gt_t_thr=0.0)
                R_list.append(R_err)
                T_list.append(t_err)
                inliers_list.append(inliers)
        data['R_errs'].append(R_list)
        data['t_errs'].append(T_list)
        data['inliers'].append(inliers_list[0])
    return data

def compute_depth_errors(data, config):
    """ 
    Compute depth errors for each match and update the data dictionary.

    Update:
        data (dict): Adds "depth_errs": [M], where M is the number of matches.
    """
    import torch

    m_bids = data['m_bids']  # [M]
    pts0 = data['mkpts0_f']  # [M, 2]
    pts1 = data['mkpts1_f']  # [M, 2]
    depth0 = data['depth0']  # [B, H, W] or [H, W]
    depth1 = data['depth1']  # [B, H, W] or [H, W]

    if depth0.dim() == 2:
        depth0 = depth0.unsqueeze(0)
        depth1 = depth1.unsqueeze(0)
    batch_size = depth0.size(0)

    M = pts0.shape[0]
    # 初始化为 nan
    depth_errs = torch.full((M,), float('nan'), device=pts0.device)

    for bs in range(batch_size):
        mask = m_bids == bs  # [M]
        if not torch.any(mask):
            continue
        b_pts0 = pts0[mask]
        b_pts1 = pts1[mask]
        b_depth0 = depth0[bs]
        b_depth1 = depth1[bs]
        b_z0 = sample_depths(b_depth0, b_pts0)
        b_z1 = sample_depths(b_depth1, b_pts1)
        valid_mask = (b_z0 > 0) & (b_z1 > 0)
        # 只对有效点赋值
        idx = mask.nonzero().squeeze()
        depth_errs[idx[valid_mask]] = b_z0[valid_mask] - b_z1[valid_mask]

    data.update({'depth_errs': depth_errs})

def sample_depths(depth_map, keypoints):
    """
    Sample depth values from the depth map at the given keypoints using bilinear interpolation.

    Args:
        depth_map (torch.Tensor): [H, W], depth map of a single image.
        keypoints (torch.Tensor): [N, 2], keypoints coordinates in (x, y).

    Returns:
        depths (torch.Tensor): [N], depth values at the keypoints.
    """
    H, W = depth_map.shape
    device = depth_map.device

    # 将像素坐标归一化到 [-1, 1]，适用于 grid_sample
    grid = keypoints.clone()
    grid[:, 0] = (grid[:, 0] / (W - 1)) * 2 - 1  # x 方向
    grid[:, 1] = (grid[:, 1] / (H - 1)) * 2 - 1  # y 方向

    # 调整 grid 的形状以适应 grid_sample，形状为 [1, N, 1, 2]
    grid = grid.unsqueeze(0).unsqueeze(2)  # [1, N, 1, 2]

    # 将 grid 中的坐标调整为 (y, x) 顺序，以匹配 PyTorch 的 grid_sample 格式
    grid = grid[:, :, :, [1, 0]]

    # 对 depth_map 添加 batch 和 channel 维度，形状为 [1, 1, H, W]
    depth_map = depth_map.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

    # 使用 grid_sample 采样深度值
    sampled_depths = torch.nn.functional.grid_sample(
        depth_map, grid, mode='bilinear', align_corners=True
    )  # [1, 1, N, 1]

    # 取出采样结果并调整形状，得到 [N]
    sampled_depths = sampled_depths.squeeze().squeeze()  # [N]

    return sampled_depths

# --- METRIC AGGREGATION ---

def error_auc(errors, thresholds):
    """
    Args:
        errors (list): [N,]
        thresholds (list)
    """
    errors = [0] + sorted(list(errors))
    recall = list(np.linspace(0, 1, len(errors)))

    aucs = []
    thresholds = [5, 10, 20]
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[:last_index] + [recall[last_index-1]]
        x = errors[:last_index] + [thr]
        aucs.append(np.trapz(y, x) / thr)

    return {f'auc@{t}': auc for t, auc in zip(thresholds, aucs)}


def epidist_prec(errors, thresholds, ret_dict=False):
    precs = []
    for thr in thresholds:
        prec_ = []
        for errs in errors:
            correct_mask = errs < thr
            prec_.append(np.mean(correct_mask) if len(correct_mask) > 0 else 0)
        precs.append(np.mean(prec_) if len(prec_) > 0 else 0)
    if ret_dict:
        return {f'prec@{t:.0e}': prec for t, prec in zip(thresholds, precs)}
    else:
        return precs


def aggregate_metrics(metrics, epi_err_thr=5e-4, config=None):
    """ Aggregate metrics for the whole dataset:
    (This method should be called once per dataset)
    1. AUC of the pose error (angular) at the threshold [5, 10, 20]
    2. Mean matching precision at the threshold 5e-4(ScanNet), 1e-4(MegaDepth)
    """
    # filter duplicates
    unq_ids = OrderedDict((iden, id) for id, iden in enumerate(metrics['identifiers']))
    unq_ids = list(unq_ids.values())
    logger.info(f'Aggregating metrics over {len(unq_ids)} unique items...')

    # pose auc
    angular_thresholds = [5, 10, 20]

    if config.JOPA.EVAL_TIMES >= 1:
        pose_errors = np.max(np.stack([metrics['R_errs'], metrics['t_errs']]), axis=0).reshape(-1, config.JOPA.EVAL_TIMES)[unq_ids].reshape(-1)
    else:
        pose_errors = np.max(np.stack([metrics['R_errs'], metrics['t_errs']]), axis=0)[unq_ids]
    aucs = error_auc(pose_errors, angular_thresholds)  # (auc@5, auc@10, auc@20)

    # matching precision
    dist_thresholds = [epi_err_thr]
    precs = epidist_prec(np.array(metrics['epi_errs'], dtype=object)[unq_ids], dist_thresholds, True)  # (prec@err_thr)
    
    u_num_mathces = np.array(metrics['num_matches'], dtype=object)[unq_ids]
    num_matches = {f'num_matches': u_num_mathces.mean() }
    return {**aucs, **precs, **num_matches}

def aggregate_metrics_save(metrics, epi_err_thr=5e-4, config=None, csv_path=None):
    """ Aggregate metrics for the whole dataset:
    1. AUC of the pose error (angular) at the threshold [5, 10, 20]
    2. Mean matching precision at the threshold 5e-4(ScanNet), 1e-4(MegaDepth)
    3. Save per-image-pair pose_error, prec, num_matches to csv if csv_path is provided
    """

    from collections import OrderedDict
    import numpy as np
    import csv

    # filter duplicates
    unq_ids = OrderedDict((iden, id) for id, iden in enumerate(metrics['identifiers']))
    unq_ids = list(unq_ids.values())
    logger.info(f'Aggregating metrics over {len(unq_ids)} unique items...')

    # pose errors
    if config.JOPA.EVAL_TIMES >= 1:
        pose_errors_auc = np.max(np.stack([metrics['R_errs'], metrics['t_errs']]), axis=0).reshape(-1, config.JOPA.EVAL_TIMES)[unq_ids].reshape(-1)
        # shape: (N_pairs * EVAL_TIMES,)
        pose_errors_all = np.max(np.stack([metrics['R_errs'], metrics['t_errs']]), axis=0)
        # reshape to (N_pairs, EVAL_TIMES)
        pose_errors_all = pose_errors_all.reshape(-1, config.JOPA.EVAL_TIMES)
        pose_errors_all = pose_errors_all[unq_ids]  # shape: (N_unique, EVAL_TIMES)
        # 对每对图像的5个pose_error取均值
        pose_errors = pose_errors_all.mean(axis=1)  # shape: (N_unique,)
    else:
        pose_errors = np.max(np.stack([metrics['R_errs'], metrics['t_errs']]), axis=0)[unq_ids]

    # matching precision per pair
    epi_errs_per_pair = np.array(metrics['epi_errs'], dtype=object)[unq_ids]
    dist_threshold = epi_err_thr
    precs_per_pair = []
    for errs in epi_errs_per_pair:
        errs = np.array(errs)
        if errs.size == 0:
            prec = 0.0
        else:
            prec = np.mean(errs < dist_threshold)
        precs_per_pair.append(prec)
    precs_per_pair = np.array(precs_per_pair)

    # num_matches per pair
    num_matches_per_pair = np.array(metrics['num_matches'], dtype=object)[unq_ids]

    # 聚合统计
    angular_thresholds = [5, 10, 20]
    # 这里聚合统计仍然用所有pose_errors（如果需要用均值也可以）
    aucs = error_auc(pose_errors_auc, angular_thresholds)  # (auc@5, auc@10, auc@20)
    precs = {'mean_prec': precs_per_pair.mean()}
    num_matches = {'num_matches': num_matches_per_pair.mean()}

    # 统计每对影像的平均深度误差
    depth_errs_per_pair = np.array(metrics['depth_errs'], dtype=object)[unq_ids]
    mean_depth_errs_per_pair = []
    for errs in depth_errs_per_pair:
        errs = np.array(errs)
        if errs.size == 0:
            mean_depth_err = np.nan  # 或者0.0
        else:
            mean_depth_err = np.nanmean(errs)
        mean_depth_errs_per_pair.append(mean_depth_err)
    mean_depth_errs_per_pair = np.array(mean_depth_errs_per_pair)

    # 保存到 CSV
    if csv_path is not None:
        identifiers = np.array(metrics['identifiers'])[unq_ids]
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['identifier', 'pose_error', 'prec', 'num_matches', 'mean_depth_err'])  # header
            for iden, pose_err, prec, num_match, mean_depth_err in zip(
                identifiers, pose_errors, precs_per_pair, num_matches_per_pair, mean_depth_errs_per_pair):
                writer.writerow([iden, pose_err, prec, num_match, mean_depth_err])

    return {**aucs, **precs, **num_matches}
