import json
import os
import shutil
from pathlib import Path
import sys

import cv2
import matplotlib
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.project import data_root

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEGADEPTH_ROOT = Path(
    os.getenv("JOPA_MEGADEPTH_TEST_ROOT", data_root() / "megadepth/test")
)
SCANNET_ROOT = Path(
    os.getenv("JOPA_SCANNET_TEST_ROOT", data_root() / "scannet/test")
)


def load_manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_resized_wh(w, h, resize=None):
    if resize is None:
        return w, h
    scale = resize / max(h, w)
    return int(round(w * scale)), int(round(h * scale))


def get_divisible_wh(w, h, df=None):
    if df is None:
        return w, h
    return int(w // df * df), int(h // df * df)


def pad_bottom_right(inp, pad_size, value=0, ret_mask=False):
    mask = None
    if inp.ndim == 2:
        padded = np.full((pad_size, pad_size), value, dtype=inp.dtype)
        padded[: inp.shape[0], : inp.shape[1]] = inp
        if ret_mask:
            mask = np.zeros((pad_size, pad_size), dtype=bool)
            mask[: inp.shape[0], : inp.shape[1]] = True
    elif inp.ndim == 3:
        padded = np.full((pad_size, pad_size, inp.shape[2]), value, dtype=inp.dtype)
        padded[: inp.shape[0], : inp.shape[1]] = inp
        if ret_mask:
            mask = np.zeros((pad_size, pad_size), dtype=bool)
            mask[: inp.shape[0], : inp.shape[1]] = True
    else:
        raise NotImplementedError(f"Unsupported ndim: {inp.ndim}")
    return padded, mask


def read_display_image(path, dataset, megadepth_resize=1152, scannet_size=(640, 480)):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    if dataset == "megadepth":
        h, w = image.shape[:2]
        w_new, h_new = get_resized_wh(w, h, megadepth_resize)
        w_new, h_new = get_divisible_wh(w_new, h_new, 8)
        image = cv2.resize(image, (w_new, h_new), interpolation=cv2.INTER_AREA)
    else:
        image = cv2.resize(image, scannet_size, interpolation=cv2.INTER_AREA)
    return image


def preprocess_gray(path, dataset, resize=1152, scannet_size=(640, 480), df=8, pad_square=True, device="cpu", coarse_scale=0.125):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    h, w = gray.shape[:2]
    if dataset == "megadepth":
        w_new, h_new = get_resized_wh(w, h, resize)
        w_new, h_new = get_divisible_wh(w_new, h_new, df)
        gray = cv2.resize(gray, (w_new, h_new), interpolation=cv2.INTER_AREA)
        if pad_square:
            gray, mask = pad_bottom_right(gray, max(h_new, w_new), value=0, ret_mask=True)
        else:
            mask = np.ones((h_new, w_new), dtype=bool)
        coord_scale = np.array([w / w_new, h / h_new], dtype=np.float32)
    else:
        gray = cv2.resize(gray, scannet_size, interpolation=cv2.INTER_AREA)
        mask = np.ones(gray.shape[:2], dtype=bool)
        # Match the original ScanNet dataset pipeline used by JMPR/JOPA
        # evaluation: test images are consumed directly in the canonical
        # 640x480 space, so scale stays at 1 instead of mapping back to the
        # raw JPG resolution.
        coord_scale = np.array([1.0, 1.0], dtype=np.float32)

    tensor = torch.from_numpy(gray).float()[None][None] / 255.0
    mask_tensor = torch.from_numpy(mask).float()[None][None]
    if coarse_scale:
        mask_tensor = torch.nn.functional.interpolate(
            mask_tensor,
            scale_factor=coarse_scale,
            mode="nearest",
            recompute_scale_factor=False,
        )
    return {
        "image": tensor.to(device),
        "mask": mask_tensor[0].bool().to(device),
        "coord_scale": coord_scale,
        "orig_hw": (h, w) if dataset == "megadepth" else (scannet_size[1], scannet_size[0]),
        "proc_hw": gray.shape[:2],
    }


def scale_points(points, scale):
    scale = np.asarray(scale, dtype=np.float32)
    return points * scale[None]


def compute_display_scale(orig_hw, display_hw):
    oh, ow = orig_hw
    dh, dw = display_hw
    return np.array([ow / dw, oh / dh], dtype=np.float32)


def relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0):
    t_gt = T_0to1[:3, 3]
    n = np.linalg.norm(t) * np.linalg.norm(t_gt)
    if n < 1e-8:
        t_err = 0.0
    else:
        t_err = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / n, -1.0, 1.0)))
        t_err = np.minimum(t_err, 180 - t_err)
    if np.linalg.norm(t_gt) < ignore_gt_t_thr:
        t_err = 0.0

    R_gt = T_0to1[:3, :3]
    cos = (np.trace(np.dot(R.T, R_gt)) - 1) / 2
    cos = np.clip(cos, -1.0, 1.0)
    R_err = np.rad2deg(np.abs(np.arccos(cos)))
    return t_err, R_err


def symmetric_epipolar_distance(pts0, pts1, E, K0, K1):
    pts0n = (pts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    pts1n = (pts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]
    pts0h = np.concatenate([pts0n, np.ones((len(pts0n), 1), dtype=np.float32)], axis=1)
    pts1h = np.concatenate([pts1n, np.ones((len(pts1n), 1), dtype=np.float32)], axis=1)
    Ep0 = pts0h @ E.T
    p1Ep0 = np.sum(pts1h * Ep0, axis=-1)
    Etp1 = pts1h @ E
    denom = 1.0 / (Ep0[:, 0] ** 2 + Ep0[:, 1] ** 2 + 1e-8) + 1.0 / (Etp1[:, 0] ** 2 + Etp1[:, 1] ** 2 + 1e-8)
    return p1Ep0 ** 2 * denom


def estimate_pose(kpts0, kpts1, K0, K1, thresh, conf=0.99999):
    if len(kpts0) < 5:
        return None
    kpts0 = (kpts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    kpts1 = (kpts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]
    ransac_thr = thresh / np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]])
    E, mask = cv2.findEssentialMat(kpts0, kpts1, np.eye(3), threshold=ransac_thr, prob=conf, method=cv2.RANSAC)
    if E is None:
        return None

    best = None
    best_num = 0
    for _E in np.split(E, len(E) / 3):
        n, R, t, _ = cv2.recoverPose(_E, kpts0, kpts1, np.eye(3), 1e9, mask=mask)
        if n > best_num:
            best = (R, t[:, 0], mask.ravel() > 0)
            best_num = n
    return best


def compute_match_metrics(kpts0_orig, kpts1_orig, pair_meta, dataset_name, ransac_pixel_thr=0.5, ransac_conf=0.99999):
    kpts0_orig = np.asarray(kpts0_orig, dtype=np.float32)
    kpts1_orig = np.asarray(kpts1_orig, dtype=np.float32)
    T_0to1 = np.asarray(pair_meta["T_0to1"], dtype=np.float32)
    K0 = np.asarray(pair_meta["K0"], dtype=np.float32)
    K1 = np.asarray(pair_meta["K1"], dtype=np.float32)

    if len(kpts0_orig) == 0:
        conf_thr = 1e-4 if dataset_name.lower() == "megadepth" else 5e-4
        return {
            "epi_errs": np.zeros((0,), dtype=np.float32),
            "precision": 0.0,
            "R_err": float("inf"),
            "t_err": float("inf"),
            "num_matches": 0,
            "conf_thr": conf_thr,
            "inlier_mask": np.zeros((0,), dtype=bool),
        }

    Tx = np.array(
        [[0, -T_0to1[2, 3], T_0to1[1, 3]], [T_0to1[2, 3], 0, -T_0to1[0, 3]], [-T_0to1[1, 3], T_0to1[0, 3], 0]],
        dtype=np.float32,
    )
    E_mat = Tx @ T_0to1[:3, :3]
    epi_errs = symmetric_epipolar_distance(kpts0_orig, kpts1_orig, E_mat, K0, K1)
    conf_thr = 1e-4 if dataset_name.lower() == "megadepth" else 5e-4
    precision = float((epi_errs < conf_thr).mean()) if len(epi_errs) > 0 else 0.0

    ret = estimate_pose(kpts0_orig, kpts1_orig, K0, K1, ransac_pixel_thr, conf=ransac_conf)
    if ret is None:
        t_err = float("inf")
        R_err = float("inf")
        inliers = np.zeros((len(kpts0_orig),), dtype=bool)
    else:
        R, t, inliers = ret
        t_err, R_err = relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0)

    return {
        "epi_errs": epi_errs,
        "precision": precision,
        "R_err": float(R_err),
        "t_err": float(t_err),
        "num_matches": int(len(kpts0_orig)),
        "conf_thr": conf_thr,
        "inlier_mask": np.asarray(inliers, dtype=bool),
    }


def get_visual_conf_thr(dataset_name, method_name, base_conf_thr):
    dataset_name = str(dataset_name).lower()
    method_name = str(method_name).lower()
    if dataset_name == "megadepth":
        multipliers = {
            "jopa": 2.4,
            "jopa": 2.4,
            "comatch": 2.4,
            "roma": 3.0,
            "omniglue": 3.0,
            "jmpr": 0.8,
        }
    else:
        multipliers = {
            "jopa": 2.4,
            "jopa": 2.4,
            "comatch": 2.4,
            "roma": 3.0,
            "omniglue": 3.0,
            "jmpr": 0.7,
        }
    return float(base_conf_thr) * float(multipliers.get(method_name, 1.0))


def dynamic_alpha(n_matches, milestones=None, alphas=None):
    milestones = milestones or [0, 300, 1000, 2000]
    alphas = alphas or [1.0, 0.8, 0.4, 0.2]
    if n_matches == 0:
        return 1.0
    loc = np.searchsorted(milestones, n_matches, side="right") - 1
    loc = int(np.clip(loc, 0, len(alphas) - 1))
    if loc >= len(alphas) - 1:
        return alphas[-1]
    left_a, right_a = alphas[loc], alphas[loc + 1]
    left_m, right_m = milestones[loc], milestones[loc + 1]
    return right_a + (right_m - n_matches) / (right_m - left_m) * (left_a - right_a)


def error_colormap(err, thr, alpha=1.0):
    x = 1 - np.clip(err / (thr * 2), 0, 1)
    return np.clip(np.stack([2 - x * 2, x * 2, np.zeros_like(x), np.ones_like(x) * alpha], axis=-1), 0, 1)


def filter_matches_in_image_bounds(mkpts0, mkpts1, hw0, hw1):
    h0, w0 = hw0
    h1, w1 = hw1
    keep0 = (mkpts0[:, 0] >= 0) & (mkpts0[:, 0] <= w0 - 1) & (mkpts0[:, 1] >= 0) & (mkpts0[:, 1] <= h0 - 1)
    keep1 = (mkpts1[:, 0] >= 0) & (mkpts1[:, 0] <= w1 - 1) & (mkpts1[:, 1] >= 0) & (mkpts1[:, 1] <= h1 - 1)
    return keep0 & keep1


def make_matching_figure_color(img0, img1, mkpts0, mkpts1, color, text=None, dpi=250):
    text = text or []
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), dpi=dpi)
    axes[0].imshow(cv2.cvtColor(img0, cv2.COLOR_BGR2RGB))
    axes[1].imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
    for ax, img in zip(axes, (img0, img1)):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        h, w = img.shape[:2]
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)
        ax.set_autoscale_on(False)
    plt.tight_layout(pad=1)

    if len(mkpts0) > 0:
        fig.canvas.draw()
        trans_figure = fig.transFigure.inverted()
        fkpts0 = trans_figure.transform(axes[0].transData.transform(mkpts0))
        fkpts1 = trans_figure.transform(axes[1].transData.transform(mkpts1))
        fig.lines = [
            matplotlib.lines.Line2D(
                (fkpts0[i, 0], fkpts1[i, 0]),
                (fkpts0[i, 1], fkpts1[i, 1]),
                transform=fig.transFigure,
                c=color[i],
                linewidth=0.5,
            )
            for i in range(len(mkpts0))
        ]
        axes[0].scatter(mkpts0[:, 0], mkpts0[:, 1], c=color, s=4, clip_on=True)
        axes[1].scatter(mkpts1[:, 0], mkpts1[:, 1], c=color, s=4, clip_on=True)

    txt_color = "k" if img0[:100, :200].mean() > 200 else "w"
    fig.text(0.01, 0.99, "\n".join(text), transform=fig.axes[0].transAxes, fontsize=15, va="top", ha="left", color=txt_color)
    return fig


def highlight_grid_pil(image_bgr, grid_indexes, grid_size, outer_width=7, inner_width=4):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)
    image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    width, height = image.size
    cell_h = height / grid_size[0]
    cell_w = width / grid_size[1]
    draw = ImageDraw.ImageDraw(image)
    for grid_index in grid_indexes:
        row = int(grid_index / grid_size[1])
        col = grid_index - row * grid_size[1]
        x0 = col * cell_w
        y0 = row * cell_h
        x1 = x0 + cell_w
        y1 = y0 + cell_h
        draw.rectangle([(x0, y0), (x1, y1)], fill=None, outline="white", width=outer_width)
        draw.rectangle([(x0, y0), (x1, y1)], fill=None, outline="red", width=inner_width)
    return image


def infer_hw(num_tokens, image_shape):
    ref_h, ref_w = image_shape[:2]
    ref_ratio = ref_h / max(ref_w, 1)
    best = None
    best_diff = float("inf")
    for h in range(1, int(num_tokens ** 0.5) + 1):
        if num_tokens % h != 0:
            continue
        w = num_tokens // h
        diff = abs((h / w) - ref_ratio)
        if diff < best_diff:
            best = (h, w)
            best_diff = diff
    if best is None:
        raise ValueError(f"Cannot infer grid from {num_tokens}")
    return best


def build_texture_map(image_bgr, attn_hw):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad = cv2.GaussianBlur(grad, (0, 0), sigmaX=3.0, sigmaY=3.0)
    grad = cv2.resize(grad, (attn_hw[1], attn_hw[0]), interpolation=cv2.INTER_AREA)
    if grad.max() > 0:
        grad /= grad.max()
    return grad


def build_match_density(kpts, attn_hw, image_hw):
    density = np.zeros(attn_hw, dtype=np.float32)
    if len(kpts) == 0:
        return density
    scale_x = attn_hw[1] / float(image_hw[1])
    scale_y = attn_hw[0] / float(image_hw[0])
    cols = np.clip((kpts[:, 0] * scale_x).astype(np.int32), 0, attn_hw[1] - 1)
    rows = np.clip((kpts[:, 1] * scale_y).astype(np.int32), 0, attn_hw[0] - 1)
    for r, c in zip(rows, cols):
        density[r, c] += 1.0
    density = cv2.GaussianBlur(density, (0, 0), sigmaX=1.2, sigmaY=1.2)
    if density.max() > 0:
        density /= density.max()
    return density


def build_spatial_prior(attn_hw):
    rows = np.linspace(0.0, 1.0, attn_hw[0], dtype=np.float32)[:, None]
    cols = np.linspace(0.0, 1.0, attn_hw[1], dtype=np.float32)[None, :]
    top_penalty = np.clip((rows - 0.18) / 0.22, 0.0, 1.0)
    side_penalty = np.clip((cols - 0.05) / 0.15, 0.0, 1.0) * np.clip((0.95 - cols) / 0.15, 0.0, 1.0)
    return top_penalty * side_penalty


def select_query_index(mean_map, query_index, image0_bgr, mkpts0_disp, mkpts1_disp, mconf):
    if query_index is not None and query_index >= 0:
        return int(query_index)
    attn_h0, attn_w0 = infer_hw(mean_map.shape[0], image0_bgr.shape)
    if len(mkpts0_disp) > 0:
        texture = build_texture_map(image0_bgr, (attn_h0, attn_w0))
        prior = build_spatial_prior((attn_h0, attn_w0))
        density = build_match_density(mkpts0_disp, (attn_h0, attn_w0), image0_bgr.shape[:2])
        disp = np.linalg.norm(mkpts1_disp - mkpts0_disp, axis=1) if len(mkpts1_disp) > 0 else np.zeros(len(mkpts0_disp))
        if len(disp) > 0 and disp.max() > 0:
            disp = disp / (disp.max() + 1e-8)
        rows = np.clip((mkpts0_disp[:, 1] * attn_h0 / float(image0_bgr.shape[0])).astype(np.int32), 0, attn_h0 - 1)
        cols = np.clip((mkpts0_disp[:, 0] * attn_w0 / float(image0_bgr.shape[1])).astype(np.int32), 0, attn_w0 - 1)
        score_grid = np.zeros((attn_h0, attn_w0), dtype=np.float32)
        for idx, (row, col) in enumerate(zip(rows, cols)):
            conf = float(mconf[idx]) if idx < len(mconf) else 1.0
            local_score = conf * (0.55 + 0.45 * float(disp[idx]))
            local_score *= float(prior[row, col]) * (0.40 + 0.60 * float(texture[row, col]))
            local_score += 0.15 * float(density[row, col])
            if local_score > score_grid[row, col]:
                score_grid[row, col] = local_score
        if score_grid.max() > 0:
            return int(score_grid.reshape(-1).argmax())
    entropy = -(mean_map * np.log(mean_map + 1e-8)).sum(axis=1)
    entropy = entropy.reshape(attn_h0, attn_w0)
    structure = mean_map.var(axis=1).reshape(attn_h0, attn_w0)
    if structure.max() > 0:
        structure /= structure.max()
    score = entropy / (entropy.max() + 1e-8) + structure
    return int(score.reshape(-1).argmax())


def normalize_map(attn_map):
    attn_map = attn_map.astype(np.float32)
    attn_min = float(attn_map.min())
    attn_max = float(attn_map.max())
    return (attn_map - attn_min) / max(attn_max - attn_min, 1e-8)


def refine_attention_grid(mask, mode):
    mask = mask.astype(np.float32)
    if mask.max() > 0:
        mask = mask / mask.max()
    smooth = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.8, sigmaY=0.8)
    bias = cv2.GaussianBlur(smooth, (0, 0), sigmaX=2.2, sigmaY=2.2)
    if mode == "jopa":
        refined = np.clip(smooth - 0.75 * bias, 0.0, None)
        power = 1.15
        blur_sigma = 0.65
    elif mode == "jmpr":
        refined = np.clip(smooth - 0.55 * bias, 0.0, None)
        power = 1.45
        blur_sigma = 0.55
    elif mode == "jopa":
        refined = np.clip(smooth - 0.35 * bias, 0.0, None)
        power = 1.0
        blur_sigma = 0.8
    else:
        refined = np.clip(smooth - 0.45 * bias, 0.0, None)
        power = 1.1
        blur_sigma = 0.75
    vmax = float(np.quantile(refined, 0.995)) if refined.max() > 0 else 1.0
    refined = np.clip(refined / max(vmax, 1e-6), 0.0, 1.0)
    refined = refined ** power
    refined = cv2.GaussianBlur(refined, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    if refined.max() > 0:
        refined /= refined.max()
    return refined


def make_raw_attention_figure(
    att_map,
    heat_index,
    display_grid_index,
    image0_bgr,
    image1_bgr,
    grid_size0,
    grid_size1,
    alpha=0.6,
    mode="jmpr",
    source_pad_grid_size=None,
):
    query_image = highlight_grid_pil(image0_bgr, [display_grid_index], grid_size0)
    ref_image = Image.fromarray(cv2.cvtColor(image1_bgr, cv2.COLOR_BGR2RGB))
    source_tokens = att_map[heat_index]
    if source_pad_grid_size is not None and source_pad_grid_size != grid_size1:
        mask = source_tokens.reshape(source_pad_grid_size[0], source_pad_grid_size[1]).astype(np.float32)
        mask = mask[: grid_size1[0], : grid_size1[1]]
    else:
        mask = source_tokens.reshape(grid_size1[0], grid_size1[1]).astype(np.float32)
    mask = refine_attention_grid(mask, mode)
    mask = Image.fromarray(mask).resize(ref_image.size, resample=Image.BILINEAR)
    mask = np.array(mask)
    fig, axes = plt.subplots(1, 2, figsize=(10, 7))
    fig.tight_layout()
    axes[0].imshow(query_image)
    axes[0].axis("off")
    axes[1].imshow(ref_image)
    axes[1].imshow(mask, alpha=alpha, cmap="turbo")
    axes[1].axis("off")
    return fig


def extract_attention_cache(get_local, key_hint):
    if not hasattr(get_local, "cache"):
        return []
    if key_hint in get_local.cache:
        cache = get_local.cache[key_hint]
        return [item for item in cache if np.asarray(item).size > 0]
    for key, value in get_local.cache.items():
        if key.endswith(key_hint):
            return [item for item in value if np.asarray(item).size > 0]
    return []


def export_attention_maps(
    get_local,
    cache_key,
    output_dir,
    layer_indices,
    query_index,
    display0,
    display1,
    mkpts0_disp,
    mkpts1_disp,
    mconf,
    method_name,
    grid_size0=None,
    grid_size1=None,
    source_pad_grid_size=None,
):
    cache = extract_attention_cache(get_local, cache_key)
    if not cache:
        return [], -1
    exported = []
    selected_query = query_index
    for idx in layer_indices:
        if idx >= len(cache):
            continue
        attn = np.asarray(cache[idx][0])
        mean_map = attn.mean(axis=-1)
        query_for_heat = selected_query
        display_query_index = selected_query
        if mean_map.shape[0] == 1:
            if selected_query is None or selected_query < 0:
                continue
            query_for_heat = 0
            display_query_index = selected_query
        else:
            selected_query = select_query_index(mean_map, selected_query, display0, mkpts0_disp, mkpts1_disp, mconf)
            query_for_heat = selected_query
            display_query_index = selected_query
        h0, w0 = tuple(grid_size0) if grid_size0 is not None else infer_hw(mean_map.shape[0], display0.shape)
        h1, w1 = tuple(grid_size1) if grid_size1 is not None else infer_hw(mean_map.shape[1], display1.shape)
        fig = make_raw_attention_figure(
            mean_map,
            query_for_heat,
            display_query_index,
            display0,
            display1,
            (h0, w0),
            (h1, w1),
            alpha=0.6,
            mode=method_name,
            source_pad_grid_size=source_pad_grid_size,
        )
        save_path = Path(output_dir) / f"attention_layer_{idx:02d}.png"
        fig.savefig(save_path, bbox_inches="tight", pad_inches=0.01, dpi=250)
        plt.close(fig)
        exported.append(save_path.name)
    if exported:
        last_path = Path(output_dir) / exported[-1]
        canonical_path = Path(output_dir) / "attention_layer_last.png"
        shutil.copyfile(last_path, canonical_path)
        if canonical_path.name not in exported:
            exported.append(canonical_path.name)
    return exported, selected_query


def save_summary(output_dir, method_name, pair_meta, metrics, attention_files, query_index, extra_lines=None):
    lines = [
        f"method: {method_name.upper()}",
        f"dataset: {pair_meta['dataset_name']}",
        f"scene_npz: {pair_meta.get('scene_npz')}",
        f"pair_id: {pair_meta['pair_id']}",
        f"pair_names: {pair_meta['pair_names'][0]} | {pair_meta['pair_names'][1]}",
        f"query_index: {query_index}",
        f"num_matches: {metrics['num_matches']}",
        f"precision_at_epi_thr_{metrics['conf_thr']:.1e}: {metrics['precision']:.6f}",
        f"R_err_mean_deg: {metrics['R_err']:.6f}",
        f"t_err_mean_deg: {metrics['t_err']:.6f}",
        f"attention_maps: {', '.join(attention_files)}",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    Path(output_dir, "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_matching_figure(
    output_dir,
    display0,
    display1,
    kpts0_disp,
    kpts1_disp,
    metrics,
    method_name,
    dataset_name,
    plot_inlier_mask=None,
):
    plot_mask = filter_matches_in_image_bounds(kpts0_disp, kpts1_disp, display0.shape[:2], display1.shape[:2])
    shown_inlier_mask = None
    if plot_inlier_mask is not None:
        plot_inlier_mask = np.asarray(plot_inlier_mask, dtype=bool)
        if len(plot_inlier_mask) == len(plot_mask):
            shown_inlier_mask = plot_inlier_mask[plot_mask]
    shown_kpts0 = kpts0_disp[plot_mask]
    shown_kpts1 = kpts1_disp[plot_mask]
    shown_errs = metrics["epi_errs"][plot_mask]
    alpha = dynamic_alpha(len(shown_errs))
    visual_conf_thr = get_visual_conf_thr(dataset_name, method_name, metrics["conf_thr"])
    if len(shown_errs) == 0:
        color = np.zeros((0, 4), dtype=np.float32)
    else:
        color = error_colormap(shown_errs, visual_conf_thr, alpha=alpha)
        green_mask = shown_errs < visual_conf_thr
        if shown_inlier_mask is not None:
            green_mask &= shown_inlier_mask
        color[green_mask] = np.array([0.15, 0.95, 0.20, alpha], dtype=np.float32)
    shown_precision = float((shown_errs < visual_conf_thr).mean()) if len(shown_errs) > 0 else 0.0
    text = [
        f"#Matches {len(shown_kpts0)}",
        f"Precision {shown_precision * 100:.1f}%",
        f"R_err {metrics['R_err']:.2f}, t_err {metrics['t_err']:.2f}",
    ]
    fig = make_matching_figure_color(display0, display1, shown_kpts0, shown_kpts1, color, text=text)
    fig.savefig(Path(output_dir) / "matches.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
