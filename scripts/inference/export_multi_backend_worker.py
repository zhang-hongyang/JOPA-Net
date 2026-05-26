import argparse
import copy
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qualitative_common import (
    compute_display_scale,
    compute_match_metrics,
    ensure_dir,
    export_attention_maps,
    export_matching_figure,
    load_manifest,
    preprocess_gray,
    read_display_image,
    save_summary,
    scale_points,
)
from src.utils.project import ensure_runtime_ready, external_root, weights_root


ensure_runtime_ready()


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VISUALIZER_ROOT = PROJECT_ROOT / "Visualizer"
EXTERNAL_ROOT = external_root()

BACKEND_REPOS = {
    "jmpr": PROJECT_ROOT,
    "jopa_base": PROJECT_ROOT,
    "jopa": EXTERNAL_ROOT / "JOPA",
    "comatch": EXTERNAL_ROOT / "CoMatch",
    "roma": EXTERNAL_ROOT / "RoMa",
    "omniglue": EXTERNAL_ROOT / "omniglue",
}

ATTN_CACHE_KEYS = {
    "jmpr": "Attention.attention",
    "jopa_base": "LinearAttention.forward",
    "jopa": "Attention.save_attention",
    "comatch": "Attention.save_attention",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run one qualitative backend on a manifest.")
    parser.add_argument("--backend", required=True, choices=["jmpr", "jopa_base", "jopa", "comatch", "roma", "omniglue"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attention-layer-indices", default="14")
    parser.add_argument(
        "--jmpr-visual-ransac-pixel-thr",
        type=float,
        default=0.35,
        help="Tighter RANSAC pixel threshold used only for JMPR match visualization.",
    )
    parser.add_argument("--jmpr-ckpt", required=True)
    parser.add_argument("--jopa-base-ckpt", required=True)
    parser.add_argument("--jopa-ckpt", required=True)
    parser.add_argument("--comatch-ckpt", required=True)
    parser.add_argument("--omniglue-og-export", default=str(weights_root() / "omniglue/og_export"))
    parser.add_argument("--omniglue-sp-export", default=str(weights_root() / "omniglue/sp_v6"))
    parser.add_argument("--omniglue-dino-export", default=str(weights_root() / "omniglue/dinov2_vitb14_pretrain.pth"))
    return parser.parse_args()


def reset_repo_modules():
    for name in list(sys.modules.keys()):
        if name == "src" or name.startswith("src.") or name == "visualizer" or name.startswith("visualizer."):
            sys.modules.pop(name, None)


def prepend_paths(*paths):
    clean = [str(p) for p in paths if p]
    sys.path[:] = clean + [p for p in sys.path if p not in clean]


def load_attention_hook():
    prepend_paths(VISUALIZER_ROOT)
    from visualizer import get_local

    get_local.activate()
    return get_local


def load_jmpr_model(dataset, ckpt_path, device, get_local):
    prepend_paths(PROJECT_ROOT, VISUALIZER_ROOT)
    from scripts.inference.export_pair_figures import build_config, load_matcher

    cfg_args = argparse.Namespace(
        dataset=dataset,
        scene_npz=None,
        pair_id=0,
        ckpt=None,
        method_name="jmpr",
        output_dir="",
        resize=1152,
        thr=0.1,
        device=str(device),
        attention_layer_indices="14",
        query_index=-1,
        attention_style="raw",
        attention_alpha=0.6,
    )
    config = build_config(cfg_args)
    matcher = load_matcher(config, ckpt_path, device)
    return matcher, config


def load_jopa_model(backend, ckpt_path, device, dataset_name=None):
    repo = BACKEND_REPOS[backend]
    prepend_paths(repo, VISUALIZER_ROOT)
    if backend == "jopa_base":
        from src.jopa import JOPA, default_cfg

        matcher = JOPA(config=copy.deepcopy(default_cfg))
        state = torch.load(ckpt_path, map_location="cpu")
        matcher.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
        matcher = matcher.eval().to(device)
        return matcher, {"mp": False}

    if backend == "jopa":
        from src.jopa import JOPA, full_default_cfg, reparameter

        cfg = copy.deepcopy(full_default_cfg)
        cfg["match_coarse"]["thr"] = 0.1
        matcher = JOPA(config=cfg)
        state = torch.load(ckpt_path, map_location="cpu")
        matcher.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
        matcher = reparameter(matcher).eval().to(device)
        return matcher, {"mp": bool(cfg.get("mp", False))}

    if backend == "comatch":
        from src.config.default import get_cfg_defaults
        from src.jopa import JOPA
        from src.utils.misc import lower_config

        config = get_cfg_defaults()
        config.merge_from_file(str(repo / "configs/jopa/comatch_full.py"))
        if dataset_name == "megadepth":
            config.JOPA.COARSE.NPE = [832, 832, 1152, 1152]
        elif dataset_name == "scannet":
            config.JOPA.COARSE.NPE = [832, 832, 640, 640]
        config.JOPA.MATCH_COARSE.THR = 0.2
        matcher = JOPA(config=lower_config(config.JOPA))
        state = torch.load(ckpt_path, map_location="cpu")
        matcher.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=False)
        matcher = matcher.eval().to(device)
        return matcher, {"mp": bool(config.JOPA.MP)}

    raise ValueError(f"Unsupported JOPA-style backend: {backend}")


def load_roma_model(device):
    prepend_paths(BACKEND_REPOS["roma"])
    from romatch import roma_outdoor

    return roma_outdoor(device=device)


def load_omniglue_model(args):
    prepend_paths(BACKEND_REPOS["omniglue"], BACKEND_REPOS["omniglue"] / "src")
    import omniglue

    return omniglue.OmniGlue(
        og_export=args.omniglue_og_export,
        sp_export=args.omniglue_sp_export,
        dino_export=args.omniglue_dino_export,
    )


def make_pair_batch(pair_meta, device):
    dataset_key = pair_meta["dataset_key"]
    proc0 = preprocess_gray(pair_meta["image0_path"], dataset_key, device=device)
    proc1 = preprocess_gray(pair_meta["image1_path"], dataset_key, device=device)
    batch = {
        "image0": proc0["image"],
        "image1": proc1["image"],
        "mask0": proc0["mask"],
        "mask1": proc1["mask"],
        "K0": torch.tensor(pair_meta["K0"], dtype=torch.float32, device=device)[None],
        "K1": torch.tensor(pair_meta["K1"], dtype=torch.float32, device=device)[None],
        "T_0to1": torch.tensor(pair_meta["T_0to1"], dtype=torch.float32, device=device)[None],
        "T_1to0": torch.tensor(pair_meta["T_1to0"], dtype=torch.float32, device=device)[None],
        "scale0": torch.tensor(proc0["coord_scale"], dtype=torch.float32, device=device)[None],
        "scale1": torch.tensor(proc1["coord_scale"], dtype=torch.float32, device=device)[None],
        "dataset_name": [pair_meta["dataset_name"]],
    }
    display0 = read_display_image(pair_meta["image0_path"], dataset_key)
    display1 = read_display_image(pair_meta["image1_path"], dataset_key)
    return batch, proc0, proc1, display0, display1


def remap_shared_query_index_to_jopa(query_index, display_hw, target_grid_hw, source_stride=32):
    if query_index is None or int(query_index) < 0:
        return int(query_index)
    target_h, target_w = int(target_grid_hw[0]), int(target_grid_hw[1])
    if target_h <= 0 or target_w <= 0:
        return int(query_index)

    src_h = max(1, int(round(display_hw[0] / float(source_stride))))
    src_w = max(1, int(round(display_hw[1] / float(source_stride))))
    src_tokens = src_h * src_w
    if src_tokens <= 0:
        return int(query_index)

    src_index = int(np.clip(int(query_index), 0, src_tokens - 1))
    src_row = src_index // src_w
    src_col = src_index % src_w

    # The shared query index comes from the paper-selection backend on a coarser
    # grid. Convert it to a normalized spatial location before mapping to JOPA's
    # own coarse grid so different backbones point to the same image region.
    norm_y = (src_row + 0.5) / float(src_h)
    norm_x = (src_col + 0.5) / float(src_w)
    dst_row = int(np.clip(np.floor(norm_y * target_h), 0, target_h - 1))
    dst_col = int(np.clip(np.floor(norm_x * target_w), 0, target_w - 1))
    return dst_row * target_w + dst_col


def run_jopa_style_backend(backend, pair_meta, matcher, device, get_local, mp_enabled=False):
    batch, proc0, proc1, display0, display1 = make_pair_batch(pair_meta, device)
    batch["use_epipolar_mask"] = backend == "jmpr"
    batch["method_name"] = [backend]
    visual_query_index = int(pair_meta.get("query_index", -1))
    if backend in {"jopa_base", "jopa"}:
        query_index = visual_query_index
        if "mask0" in batch:
            mask0 = batch["mask0"][0]
            valid_h0 = int(mask0.sum(dim=-2)[0].item())
            valid_w0 = int(mask0.sum(dim=-1)[0].item())
            query_index = remap_shared_query_index_to_jopa(
                query_index,
                display0.shape[:2],
                (valid_h0, valid_w0),
            )
            visual_query_index = query_index
        for module in matcher.modules():
            if module.__class__.__name__ in {"LinearAttention", "Attention", "FullAttention"}:
                module.capture_query_index = query_index
    get_local.clear()
    with torch.no_grad():
        use_autocast = mp_enabled and device.type == "cuda"
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", enabled=use_autocast):
            matcher(batch)

    mkpts0 = batch["mkpts0_f"].detach().cpu().numpy()
    mkpts1 = batch["mkpts1_f"].detach().cpu().numpy()
    mconf = batch["mconf"].detach().cpu().numpy() if "mconf" in batch else np.ones((len(mkpts0),), dtype=np.float32)

    # JOPA-family already outputs keypoints in the original image coordinate system
    # because scale0/scale1 are consumed inside coarse/fine matching.
    mkpts0_orig = mkpts0
    mkpts1_orig = mkpts1

    display_scale0 = compute_display_scale(proc0["orig_hw"], display0.shape[:2])
    display_scale1 = compute_display_scale(proc1["orig_hw"], display1.shape[:2])
    mkpts0_disp = mkpts0_orig / display_scale0[None]
    mkpts1_disp = mkpts1_orig / display_scale1[None]
    grid0 = None
    grid1 = None
    grid1_pad = None
    if backend in {"jopa_base", "jopa"} and "hw0_c" in batch and "hw1_c" in batch:
        grid1_pad = tuple(int(x) for x in batch["hw1_c"])
        if "mask0" in batch and "mask1" in batch:
            mask0 = batch["mask0"][0]
            mask1 = batch["mask1"][0]
            valid_h0 = int(mask0.sum(dim=-2)[0].item())
            valid_w0 = int(mask0.sum(dim=-1)[0].item())
            valid_h1 = int(mask1.sum(dim=-2)[0].item())
            valid_w1 = int(mask1.sum(dim=-1)[0].item())
            grid0 = (valid_h0, valid_w0)
            grid1 = (valid_h1, valid_w1)
        else:
            grid0 = tuple(int(x) for x in batch["hw0_c"])
            grid1 = tuple(int(x) for x in batch["hw1_c"])
    return {
        "display0": display0,
        "display1": display1,
        "mkpts0_orig": mkpts0_orig,
        "mkpts1_orig": mkpts1_orig,
        "mkpts0_disp": mkpts0_disp,
        "mkpts1_disp": mkpts1_disp,
        "mconf": mconf,
        "grid0": grid0,
        "grid1": grid1,
        "grid1_pad": grid1_pad,
        "visual_query_index": visual_query_index,
    }


def run_roma_backend(pair_meta, model, device):
    image0 = cv2.cvtColor(cv2.imread(pair_meta["image0_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    image1 = cv2.cvtColor(cv2.imread(pair_meta["image1_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h0, w0 = image0.shape[:2]
    h1, w1 = image1.shape[:2]
    warp, certainty = model.match(pair_meta["image0_path"], pair_meta["image1_path"], device=str(device))
    matches, certainty = model.sample(warp, certainty)
    kpts0, kpts1 = model.to_pixel_coordinates(matches, h0, w0, h1, w1)
    kpts0 = kpts0.detach().cpu().numpy()
    kpts1 = kpts1.detach().cpu().numpy()
    certainty = certainty.detach().cpu().numpy()

    display0 = read_display_image(pair_meta["image0_path"], pair_meta["dataset_key"])
    display1 = read_display_image(pair_meta["image1_path"], pair_meta["dataset_key"])
    display_scale0 = compute_display_scale((h0, w0), display0.shape[:2])
    display_scale1 = compute_display_scale((h1, w1), display1.shape[:2])
    return {
        "display0": display0,
        "display1": display1,
        "mkpts0_orig": kpts0,
        "mkpts1_orig": kpts1,
        "mkpts0_disp": kpts0 / display_scale0[None],
        "mkpts1_disp": kpts1 / display_scale1[None],
        "mconf": certainty,
    }


def run_omniglue_backend(pair_meta, model):
    image0 = cv2.cvtColor(cv2.imread(pair_meta["image0_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    image1 = cv2.cvtColor(cv2.imread(pair_meta["image1_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h0, w0 = image0.shape[:2]
    h1, w1 = image1.shape[:2]
    kpts0, kpts1, conf = model.FindMatches(image0, image1)
    display0 = read_display_image(pair_meta["image0_path"], pair_meta["dataset_key"])
    display1 = read_display_image(pair_meta["image1_path"], pair_meta["dataset_key"])
    display_scale0 = compute_display_scale((h0, w0), display0.shape[:2])
    display_scale1 = compute_display_scale((h1, w1), display1.shape[:2])
    return {
        "display0": display0,
        "display1": display1,
        "mkpts0_orig": np.asarray(kpts0, dtype=np.float32),
        "mkpts1_orig": np.asarray(kpts1, dtype=np.float32),
        "mkpts0_disp": np.asarray(kpts0, dtype=np.float32) / display_scale0[None],
        "mkpts1_disp": np.asarray(kpts1, dtype=np.float32) / display_scale1[None],
        "mconf": np.asarray(conf, dtype=np.float32),
    }


def main():
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    manifest = load_manifest(args.manifest)
    output_root = ensure_dir(args.output_root)
    layer_indices = [int(x) for x in args.attention_layer_indices.split(",") if x.strip()]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    reset_repo_modules()
    get_local = load_attention_hook() if args.backend in ATTN_CACHE_KEYS else None

    if args.backend == "jmpr":
        model, runtime_cfg = load_jmpr_model(manifest["dataset"], args.jmpr_ckpt, device, get_local)
    elif args.backend == "jopa_base":
        model, runtime_cfg = load_jopa_model("jopa_base", args.jopa_base_ckpt, device, manifest["dataset"])
    elif args.backend == "jopa":
        model, runtime_cfg = load_jopa_model("jopa", args.jopa_ckpt, device, manifest["dataset"])
    elif args.backend == "comatch":
        model, runtime_cfg = load_jopa_model("comatch", args.comatch_ckpt, device, manifest["dataset"])
    elif args.backend == "roma":
        model = load_roma_model(device)
        runtime_cfg = {}
    elif args.backend == "omniglue":
        model = load_omniglue_model(args)
        runtime_cfg = {}
    else:
        raise ValueError(args.backend)

    for idx, pair_meta in enumerate(manifest["pairs"], start=1):
        pair_root = ensure_dir(output_root / pair_meta["pair_key"] / args.backend)
        if args.backend in {"jmpr", "jopa", "jopa", "comatch"}:
            result = run_jopa_style_backend(
                args.backend,
                pair_meta,
                model,
                device,
                get_local,
                mp_enabled=runtime_cfg.get("mp", False),
            )
        elif args.backend == "roma":
            result = run_roma_backend(pair_meta, model, device)
        else:
            result = run_omniglue_backend(pair_meta, model)

        metrics = compute_match_metrics(result["mkpts0_orig"], result["mkpts1_orig"], pair_meta, pair_meta["dataset_name"])
        plot_inlier_mask = None
        if args.backend == "jmpr" and args.jmpr_visual_ransac_pixel_thr > 0:
            visual_metrics = compute_match_metrics(
                result["mkpts0_orig"],
                result["mkpts1_orig"],
                pair_meta,
                pair_meta["dataset_name"],
                ransac_pixel_thr=args.jmpr_visual_ransac_pixel_thr,
            )
            plot_inlier_mask = visual_metrics["inlier_mask"]
        export_matching_figure(
            pair_root,
            result["display0"],
            result["display1"],
            result["mkpts0_disp"],
            result["mkpts1_disp"],
            metrics,
            args.backend,
            pair_meta["dataset_name"],
            plot_inlier_mask=plot_inlier_mask,
        )

        attention_files = []
        query_index = int(result.get("visual_query_index", pair_meta.get("query_index", -1)))
        if args.backend in ATTN_CACHE_KEYS:
            attention_files, query_index = export_attention_maps(
                get_local,
                ATTN_CACHE_KEYS[args.backend],
                pair_root,
                layer_indices,
                query_index,
                result["display0"],
                result["display1"],
                result["mkpts0_disp"],
                result["mkpts1_disp"],
                result["mconf"],
                args.backend,
                grid_size0=result.get("grid0"),
                grid_size1=result.get("grid1"),
                source_pad_grid_size=result.get("grid1_pad"),
            )

        save_summary(pair_root, args.backend, pair_meta, metrics, attention_files, query_index)
        print(f"[{args.backend}] {idx}/{len(manifest['pairs'])} exported {pair_meta['pair_key']}")


if __name__ == "__main__":
    main()
