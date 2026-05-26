from visualizer import get_local
get_local.activate()

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
import cv2
from PIL import Image, ImageDraw

from src.config.default import get_cfg_defaults
from src.datasets.megadepth import MegaDepthDataset
from src.datasets.scannet import ScanNetDataset
from src.jopa import JOPA
from src.jopa.utils.full_config import lower_config
from src.utils.metrics import compute_pose_errors, compute_symmetrical_epipolar_errors
from src.utils.plotting import make_matching_figure_color, error_colormap, dynamic_alpha
from src.utils.project import data_root, ensure_runtime_ready


ensure_runtime_ready()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="megadepth", choices=["megadepth", "scannet"], help="Dataset name")
    parser.add_argument("--scene-npz", required=False, help="Scene npz filename for MegaDepth")
    parser.add_argument("--pair-id", type=int, required=True, help="Pair index inside the scene npz")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path")
    parser.add_argument("--method-name", required=True, help="Display/output method name")
    parser.add_argument("--output-dir", required=True, help="Directory for exported figures")
    parser.add_argument("--resize", type=int, default=1152, help="Long side resize for MegaDepth images")
    parser.add_argument("--thr", type=float, default=0.1, help="Matching threshold")
    parser.add_argument("--device", default="cuda:0", help="Inference device")
    parser.add_argument("--attention-layer-indices", default="2,6,10,14", help="Cross-attention cache indices to export")
    parser.add_argument("--query-index", type=int, default=-1, help="Use a fixed query token index. -1 means auto-select.")
    parser.add_argument(
        "--attention-style",
        default="raw",
        choices=["pure", "overlay_pixel", "raw"],
        help="Attention map rendering style",
    )
    parser.add_argument(
        "--attention-alpha",
        type=float,
        default=0.55,
        help="Heatmap alpha used by overlay_pixel style",
    )
    return parser.parse_args()


def build_config(args):
    config = get_cfg_defaults()
    config.merge_from_file("configs/jopa/jopa_full.py")
    if args.dataset == "megadepth":
        config.merge_from_file("configs/data/megadepth_test_1500.py")
        config.DATASET.MGDPT_IMG_RESIZE = args.resize
        config.JOPA.COARSE.NPE = [832, 832, args.resize, args.resize]
    else:
        config.merge_from_file("configs/data/scannet_test_1500.py")
        config.DATASET.SCAN_IMG_RESIZEX = 640
        config.DATASET.SCAN_IMG_RESIZEY = 480
        config.JOPA.COARSE.NPE = [832, 832, 640, 640]
    config.JOPA.MATCH_COARSE.THR = args.thr
    config.JOPA.MP = True
    config.TRAINER.PLOT_MATCHES_ALPHA = "dynamic"
    config.TRAINER.POSE_ESTIMATION_METHOD = "RANSAC"
    config.TRAINER.RANSAC_PIXEL_THR = 0.5
    config.TRAINER.RANSAC_CONF = 0.99999
    config.JOPA.EVAL_TIMES = 5
    return config


def load_matcher(config, ckpt_path, device):
    matcher = JOPA(config=lower_config(config.JOPA))
    state = torch.load(ckpt_path, map_location="cpu")
    state_dict = state["state_dict"] if "state_dict" in state else state
    matcher.load_state_dict(state_dict, strict=False)
    matcher.eval().to(device)
    return matcher


def make_dataset(scene_npz, resize):
    raise NotImplementedError


def make_dataset_from_args(args):
    if args.dataset == "megadepth":
        npz_root = PROJECT_ROOT / "assets/megadepth_test_1500_scene_info"
        dataset_root = data_root() / "megadepth/test"
        return MegaDepthDataset(
            root_dir=str(dataset_root),
            npz_path=str(npz_root / args.scene_npz),
            mode="test",
            min_overlap_score=0.0,
            img_resize=args.resize,
            df=8,
            img_padding=True,
            depth_padding=True,
            fp16=False,
        )
    return ScanNetDataset(
        root_dir=str(data_root() / "scannet/test"),
        npz_path=str(PROJECT_ROOT / "assets/scannet_test_1500/test.npz"),
        intrinsic_path=str(PROJECT_ROOT / "assets/scannet_test_1500/intrinsics.npz"),
        mode="test",
        img_resize=(640, 480),
        min_overlap_score=0.0,
        fp16=False,
    )


def to_batch(sample, device):
    batch = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0).to(device)
        elif isinstance(value, np.ndarray):
            batch[key] = torch.from_numpy(value).unsqueeze(0).to(device)
        elif isinstance(value, str):
            batch[key] = [value]
        elif isinstance(value, tuple):
            batch[key] = [value]
        else:
            batch[key] = value
    return batch


def export_matching_figure(batch, config, output_dir):
    compute_symmetrical_epipolar_errors(batch)
    compute_pose_errors(batch, config)

    b_mask = batch["m_bids"] == 0
    img0 = batch["image0_color"][0].detach().cpu().numpy()
    img1 = batch["image1_color"][0].detach().cpu().numpy()
    kpts0 = batch["mkpts0_f"][b_mask].detach().cpu().numpy()
    kpts1 = batch["mkpts1_f"][b_mask].detach().cpu().numpy()
    epi_errs = batch["epi_errs"][b_mask].detach().cpu().numpy()

    scale0 = batch["scale0"][0].detach().cpu().numpy()[[1, 0]]
    scale1 = batch["scale1"][0].detach().cpu().numpy()[[1, 0]]
    kpts0 = kpts0 / scale0
    kpts1 = kpts1 / scale1

    if len(kpts0) >= 8:
        _, inliers = cv2.findFundamentalMat(
            kpts0,
            kpts1,
            method=cv2.FM_RANSAC,
            ransacReprojThreshold=3.0,
            confidence=0.999,
        )
        if inliers is not None:
            inliers = inliers.ravel().astype(bool)
            kpts0 = kpts0[inliers]
            kpts1 = kpts1[inliers]
            epi_errs = epi_errs[inliers]

    alpha = dynamic_alpha(len(epi_errs))
    conf_thr = 1e-4 if batch["dataset_name"][0].lower() == "megadepth" else 5e-4
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)
    precision = float((epi_errs < conf_thr).mean()) if len(epi_errs) > 0 else 0.0
    r_err = float(np.mean(batch["R_errs"][0])) if batch["R_errs"] else float("inf")
    t_err = float(np.mean(batch["t_errs"][0])) if batch["t_errs"] else float("inf")
    text = [
        f"#Matches {len(kpts0)}",
        f"Precision {precision * 100:.1f}%",
        f"R_err {r_err:.2f}, t_err {t_err:.2f}",
    ]
    fig = make_matching_figure_color(img0, img1, kpts0, kpts1, color, text=text, dpi=250)
    fig.savefig(output_dir / "matches.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def normalize_map(attn_map):
    attn_map = attn_map.astype(np.float32)
    attn_min = float(attn_map.min())
    attn_max = float(attn_map.max())
    denom = max(attn_max - attn_min, 1e-8)
    return (attn_map - attn_min) / denom


def resize_heatmap(heat, out_hw):
    heat = normalize_map(heat)
    heat = cv2.resize(heat, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(heat, 0.0, 1.0)


def resize_heatmap_pixelated(heat, out_hw):
    heat = normalize_map(heat)
    heat = cv2.resize(heat, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_NEAREST)
    return np.clip(heat, 0.0, 1.0)


def build_grid_edges(length, cells):
    return np.linspace(0, length, cells + 1, dtype=np.int32)


def highlight_grid_pil(image_bgr, grid_indexes, grid_size):
    if not isinstance(grid_size, tuple):
        grid_size = (grid_size, grid_size)

    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)
    width, height = image.size
    cell_h = height / grid_size[0]
    cell_w = width / grid_size[1]
    image = image.copy()
    draw = ImageDraw.ImageDraw(image)
    for grid_index in grid_indexes:
        row = int(grid_index / grid_size[1])
        col = grid_index - row * grid_size[1]
        x0 = col * cell_w
        y0 = row * cell_h
        x1 = col * cell_w + cell_w
        y1 = row * cell_h + cell_h
        draw.rectangle(
            [(x0, y0), (x1, y1)],
            fill=None,
            outline="white",
            width=5,
        )
        draw.rectangle(
            [(x0, y0), (x1, y1)],
            fill=None,
            outline="red",
            width=3,
        )
    return image


def refine_attention_grid(mask, mode):
    mask = mask.astype(np.float32)
    if mask.max() > 0:
        mask = mask / mask.max()

    # Remove broad low-frequency bias that otherwise appears as border glow.
    smooth = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.8, sigmaY=0.8)
    bias = cv2.GaussianBlur(smooth, (0, 0), sigmaX=2.2, sigmaY=2.2)
    if mode == "jopa":
        refined = np.clip(smooth - 0.75 * bias, 0.0, None)
        power = 1.15
        blur_sigma = 0.65
    else:
        refined = np.clip(smooth - 0.55 * bias, 0.0, None)
        power = 1.45
        blur_sigma = 0.55

    vmax = float(np.quantile(refined, 0.995)) if refined.max() > 0 else 1.0
    refined = np.clip(refined / max(vmax, 1e-6), 0.0, 1.0)
    refined = refined ** power
    refined = cv2.GaussianBlur(refined, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    if refined.max() > 0:
        refined = refined / refined.max()
    return refined


def make_raw_attention_figure(att_map, grid_index, image0_bgr, image1_bgr, grid_size0, grid_size1, alpha=0.6, mode="jmpr"):
    query_image = highlight_grid_pil(image0_bgr, [grid_index], grid_size0)
    ref_image = Image.fromarray(cv2.cvtColor(image1_bgr, cv2.COLOR_BGR2RGB))

    mask = att_map[grid_index].reshape(grid_size1[0], grid_size1[1]).astype(np.float32)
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


def make_pixelated_overlay(image_bgr, heat_grid, alpha=0.75, top_ratio=0.10, min_cells=6):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    heat_grid = normalize_map(heat_grid)
    grid_h, grid_w = heat_grid.shape
    flat = heat_grid.reshape(-1)
    if flat.size == 0 or float(flat.max()) <= 1e-8:
        return np.clip(image_rgb, 0.0, 1.0)

    top_k = max(min_cells, int(np.ceil(flat.size * top_ratio)))
    top_k = min(top_k, flat.size)
    order = np.argsort(flat)
    active_ids = order[-top_k:]
    active_values = flat[active_ids]
    value_min = float(active_values.min())
    value_max = float(active_values.max())
    denom = max(value_max - value_min, 1e-6)

    overlay = image_rgb.copy()
    edge_y = build_grid_edges(image_rgb.shape[0], grid_h)
    edge_x = build_grid_edges(image_rgb.shape[1], grid_w)

    for flat_idx in active_ids:
        row = flat_idx // grid_w
        col = flat_idx % grid_w
        y0, y1 = edge_y[row], edge_y[row + 1]
        x0, x1 = edge_x[col], edge_x[col + 1]
        if y1 <= y0 or x1 <= x0:
            continue

        raw_value = float(heat_grid[row, col])
        norm_value = np.clip((raw_value - value_min) / denom, 0.0, 1.0)
        norm_value = norm_value ** 0.65
        color = np.array(cm.rainbow(0.20 + 0.80 * norm_value)[:3], dtype=np.float32)
        block_alpha = min(0.92, alpha * (0.55 + 0.45 * norm_value))

        block = overlay[y0:y1, x0:x1]
        overlay[y0:y1, x0:x1] = block * (1.0 - block_alpha) + color * block_alpha

        border_alpha = min(1.0, 0.55 + 0.35 * norm_value)
        border_color = 0.15 + 0.85 * color
        overlay[y0:y1, x0:x0 + 1] = overlay[y0:y1, x0:x0 + 1] * (1.0 - border_alpha) + border_color * border_alpha
        overlay[y0:y1, x1 - 1:x1] = overlay[y0:y1, x1 - 1:x1] * (1.0 - border_alpha) + border_color * border_alpha
        overlay[y0:y0 + 1, x0:x1] = overlay[y0:y0 + 1, x0:x1] * (1.0 - border_alpha) + border_color * border_alpha
        overlay[y1 - 1:y1, x0:x1] = overlay[y1 - 1:y1, x0:x1] * (1.0 - border_alpha) + border_color * border_alpha

    return np.clip(overlay, 0.0, 1.0)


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
        raise ValueError(f"Cannot infer grid size from {num_tokens} tokens")
    return best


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


def build_spatial_prior(attn_hw):
    rows = np.linspace(0.0, 1.0, attn_hw[0], dtype=np.float32)[:, None]
    cols = np.linspace(0.0, 1.0, attn_hw[1], dtype=np.float32)[None, :]
    top_penalty = np.clip((rows - 0.18) / 0.22, 0.0, 1.0)
    side_penalty = np.clip((cols - 0.05) / 0.15, 0.0, 1.0) * np.clip((0.95 - cols) / 0.15, 0.0, 1.0)
    return top_penalty * side_penalty


def select_query_from_matches(batch, attn_hw, image0_bgr):
    if "mkpts0_f" not in batch or batch["mkpts0_f"].numel() == 0:
        return -1

    kpts0 = batch["mkpts0_f"].detach().cpu().numpy()
    kpts1 = batch["mkpts1_f"].detach().cpu().numpy()
    mconf = batch["mconf"].detach().cpu().numpy() if "mconf" in batch else np.ones(len(kpts0), dtype=np.float32)
    scale0 = batch["scale0"][0].detach().cpu().numpy()[[1, 0]]
    scale1 = batch["scale1"][0].detach().cpu().numpy()[[1, 0]]
    kpts0 = kpts0 / scale0
    kpts1 = kpts1 / scale1

    texture = build_texture_map(image0_bgr, attn_hw)
    prior = build_spatial_prior(attn_hw)
    score_grid = np.zeros(attn_hw, dtype=np.float32)

    disp = np.linalg.norm(kpts1 - kpts0, axis=1)
    if disp.max() > 0:
        disp = disp / (disp.max() + 1e-8)

    cols = np.clip((kpts0[:, 0] * attn_hw[1] / float(image0_bgr.shape[1])).astype(np.int32), 0, attn_hw[1] - 1)
    rows = np.clip((kpts0[:, 1] * attn_hw[0] / float(image0_bgr.shape[0])).astype(np.int32), 0, attn_hw[0] - 1)

    for idx, (row, col) in enumerate(zip(rows, cols)):
        local_score = float(mconf[idx]) * (0.55 + 0.45 * float(disp[idx]))
        local_score *= float(prior[row, col]) * (0.40 + 0.60 * float(texture[row, col]))
        if local_score > score_grid[row, col]:
            score_grid[row, col] = local_score

    if score_grid.max() <= 0:
        return -1
    return int(score_grid.reshape(-1).argmax())


def select_query_index(batch, mean_map, query_idx, image0_bgr):
    if query_idx >= 0:
        return query_idx
    attn_h0, attn_w0 = infer_hw(mean_map.shape[0], image0_bgr.shape)
    matched_query = select_query_from_matches(batch, (attn_h0, attn_w0), image0_bgr)
    if matched_query >= 0:
        return matched_query
    kpts0 = batch["mkpts0_f"].detach().cpu().numpy()
    scale0 = batch["scale0"][0].detach().cpu().numpy()[[1, 0]]
    kpts0 = kpts0 / scale0
    texture = build_texture_map(image0_bgr, (attn_h0, attn_w0))
    density = build_match_density(kpts0, (attn_h0, attn_w0), image0_bgr.shape[:2])
    prior = build_spatial_prior((attn_h0, attn_w0))
    entropy = -(mean_map * np.log(mean_map + 1e-8)).sum(axis=1)
    entropy = entropy.reshape(attn_h0, attn_w0)
    entropy = entropy / (entropy.max() + 1e-8)
    structure = mean_map.var(axis=1).reshape(attn_h0, attn_w0)
    if structure.max() > 0:
        structure = structure / (structure.max() + 1e-8)
    structure = structure ** 0.75
    score = 0.30 * texture + 0.25 * density + 0.15 * entropy + 0.30 * structure
    score *= prior * (0.05 + 0.95 * structure)
    return int(score.reshape(-1).argmax())


def export_attention_maps(batch, output_dir, indices, query_index=-1, attention_style="pure", attention_alpha=0.55):
    cache = get_local.cache.get("Attention.attention", [])
    if not cache:
        return []

    image0_bgr = batch["image0_color"][0].detach().cpu().numpy()
    image1_bgr = batch["image1_color"][0].detach().cpu().numpy()
    exported = []
    selected_query = query_index
    for layer_id, idx in enumerate(indices, start=1):
        if idx >= len(cache):
            continue
        attn = np.asarray(cache[idx][0])  # [L, S, H]
        mean_map = attn.mean(axis=-1)
        attn_h0, attn_w0 = infer_hw(mean_map.shape[0], image0_bgr.shape)
        attn_h1, attn_w1 = infer_hw(mean_map.shape[1], image1_bgr.shape)
        if selected_query < 0:
            selected_query = select_query_index(batch, mean_map, query_index, image0_bgr)
        query_idx = selected_query
        heat_grid = mean_map[query_idx].reshape(int(attn_h1), int(attn_w1))
        if attention_style == "raw":
            fig = make_raw_attention_figure(
                mean_map,
                query_idx,
                image0_bgr,
                image1_bgr,
                (int(attn_h0), int(attn_w0)),
                (int(attn_h1), int(attn_w1)),
                alpha=attention_alpha,
                mode=str(batch.get("method_name", ["jmpr"])[0]).lower() if "method_name" in batch else "jmpr",
            )
        elif attention_style == "overlay_pixel":
            heat = make_pixelated_overlay(image1_bgr, heat_grid, alpha=attention_alpha)
            fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
            axes[0].imshow(highlight_grid_pil(image0_bgr, [query_idx], (int(attn_h0), int(attn_w0))))
            axes[0].axis("off")
            axes[1].imshow(heat)
            axes[1].axis("off")
            axes[0].set_title("Query")
            axes[1].set_title(f"Cross-Attn {layer_id}")
        else:
            heat = resize_heatmap(heat_grid, image1_bgr.shape[:2])
            fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
            axes[0].imshow(highlight_grid_pil(image0_bgr, [query_idx], (int(attn_h0), int(attn_w0))))
            axes[0].axis("off")
            axes[1].imshow(heat, cmap="jet", vmin=0.0, vmax=1.0, interpolation="nearest")
            axes[1].axis("off")
            axes[0].set_title("Query")
            axes[1].set_title(f"Cross-Attn {layer_id}")

        save_path = output_dir / f"attention_layer_{idx:02d}.png"
        fig.savefig(save_path, bbox_inches="tight", pad_inches=0.01, dpi=250)
        plt.close(fig)
        exported.append(save_path.name)
    return exported, selected_query


def save_summary(batch, sample, output_dir, method_name, scene_npz, pair_id, attention_files, query_index):
    num_matches = int(batch["mkpts0_f"].shape[0])
    conf_thr = 1e-4 if batch["dataset_name"][0].lower() == "megadepth" else 5e-4
    precision = float((batch["epi_errs"] < conf_thr).float().mean().item()) if num_matches > 0 else 0.0
    r_err = float(np.mean(batch["R_errs"][0])) if batch["R_errs"] else float("inf")
    t_err = float(np.mean(batch["t_errs"][0])) if batch["t_errs"] else float("inf")
    lines = [
        f"method: {method_name}",
        f"dataset: {batch['dataset_name'][0]}",
        f"scene_npz: {scene_npz}",
        f"pair_id: {pair_id}",
        f"pair_names: {sample['pair_names'][0]} | {sample['pair_names'][1]}",
        f"query_index: {query_index}",
        f"num_matches: {num_matches}",
        f"precision_at_epi_1e-4: {precision:.6f}",
        f"R_err_mean_deg: {r_err:.6f}",
        f"t_err_mean_deg: {t_err:.6f}",
        f"attention_maps: {', '.join(attention_files)}",
    ]
    (output_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = build_config(args)
    dataset = make_dataset_from_args(args)
    sample = dataset[args.pair_id]
    batch = to_batch(sample, device)

    matcher = load_matcher(config, args.ckpt, device)
    get_local.clear()
    with torch.no_grad():
        with torch.autocast(enabled=config.JOPA.MP and device.type == "cuda", device_type="cuda" if device.type == "cuda" else "cpu"):
            matcher(batch)

    export_matching_figure(batch, config, output_dir)
    indices = [int(x) for x in args.attention_layer_indices.split(",") if x.strip()]
    attention_files, selected_query = export_attention_maps(
        batch,
        output_dir,
        indices,
        query_index=args.query_index,
        attention_style=args.attention_style,
        attention_alpha=args.attention_alpha,
    )
    save_summary(batch, sample, output_dir, args.method_name, args.scene_npz, args.pair_id, attention_files, selected_query)


if __name__ == "__main__":
    main()
