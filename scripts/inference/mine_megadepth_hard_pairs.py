from pathlib import Path
import sys

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.default import get_cfg_defaults
from src.datasets.megadepth import MegaDepthDataset
from src.jopa import JOPA
from src.jopa.utils.full_config import lower_config
from src.utils.metrics import compute_pose_errors, compute_symmetrical_epipolar_errors


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run JMPR and JOPA on MegaDepth test pairs and mine pairs where JMPR is clearly better."
    )
    parser.add_argument("--jmpr-ckpt", required=True, help="JMPR checkpoint path")
    parser.add_argument("--jopa-ckpt", required=True, help="JOPA checkpoint path")
    parser.add_argument(
        "--npz-list",
        default="assets/megadepth_test_1500_scene_info/megadepth_test_1500.txt",
        help="List of MegaDepth scene npz names without suffix",
    )
    parser.add_argument(
        "--npz-root",
        default="assets/megadepth_test_1500_scene_info",
        help="Directory containing MegaDepth scene npz files",
    )
    parser.add_argument(
        "--data-root",
        default="data/megadepth/test",
        help="MegaDepth image root",
    )
    parser.add_argument("--resize", type=int, default=1152, help="Long side resize")
    parser.add_argument("--thr", type=float, default=0.1, help="Matching threshold")
    parser.add_argument("--device", default="cuda:0", help="Inference device")
    parser.add_argument(
        "--full-csv",
        default="assets/megadepth_test_1500_scene_info/megadepth_pair_comparison.csv",
        help="Full comparison csv output",
    )
    parser.add_argument(
        "--selected-csv",
        default="assets/megadepth_test_1500_scene_info/megadepth_jmpr_better_pairs.csv",
        help="Selected better-pair csv output",
    )
    parser.add_argument(
        "--min-pose-gain",
        type=float,
        default=0.5,
        help="Minimum pose error reduction, where pose error = max(R_err, t_err)",
    )
    parser.add_argument(
        "--min-precision-gain",
        type=float,
        default=0.02,
        help="Minimum precision gain for selecting a pair",
    )
    parser.add_argument(
        "--min-match-gain",
        type=int,
        default=None,
        help="Optional minimum match count gain for selecting a pair",
    )
    parser.add_argument(
        "--min-pose-ratio",
        type=float,
        default=0.15,
        help="Minimum relative pose improvement ratio",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=0,
        help="Only process the first N pairs in total. 0 means all.",
    )
    return parser.parse_args()


def build_config(args):
    config = get_cfg_defaults()
    config.merge_from_file("configs/jopa/jopa_full.py")
    config.merge_from_file("configs/data/megadepth_test_1500.py")
    config.DATASET.MGDPT_IMG_RESIZE = args.resize
    config.JOPA.COARSE.NPE = [832, 832, args.resize, args.resize]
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


def compute_pair_metrics(batch, config):
    compute_symmetrical_epipolar_errors(batch)
    compute_pose_errors(batch, config)

    b_mask = batch["m_bids"] == 0
    epi_errs = batch["epi_errs"][b_mask].detach().cpu().numpy()
    conf_thr = 1e-4
    precision = float((epi_errs < conf_thr).mean()) if len(epi_errs) > 0 else 0.0
    r_err = float(np.mean(batch["R_errs"][0])) if batch["R_errs"] else float("inf")
    t_err = float(np.mean(batch["t_errs"][0])) if batch["t_errs"] else float("inf")
    pose_err = max(r_err, t_err)
    return {
        "num_matches": int(batch["mkpts0_f"].shape[0]),
        "precision": precision,
        "r_err": r_err,
        "t_err": t_err,
        "pose_err": pose_err,
    }


def run_pair(matcher, sample, config, device):
    batch = to_batch(sample, device)
    with torch.no_grad():
        with torch.autocast(
            enabled=config.JOPA.MP and device.type == "cuda",
            device_type="cuda" if device.type == "cuda" else "cpu",
        ):
            matcher(batch)
    return compute_pair_metrics(batch, config)


def is_selected(row, args):
    pose_gain = row["elo_pose_err"] - row["jmpr_pose_err"]
    pose_ratio = pose_gain / max(row["elo_pose_err"], 1e-6)
    precision_gain = row["jmpr_precision"] - row["elo_precision"]
    match_gain = row["jmpr_num_matches"] - row["elo_num_matches"]
    selected = (
        pose_gain >= args.min_pose_gain
        and pose_ratio >= args.min_pose_ratio
        and precision_gain >= args.min_precision_gain
        and row["jmpr_r_err"] < row["elo_r_err"]
        and row["jmpr_t_err"] < row["elo_t_err"]
    )
    if args.min_match_gain is not None:
        selected = selected and match_gain >= args.min_match_gain
    return selected


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config = build_config(args)

    npz_root = Path(args.npz_root)
    full_csv = Path(args.full_csv)
    selected_csv = Path(args.selected_csv)
    full_csv.parent.mkdir(parents=True, exist_ok=True)
    selected_csv.parent.mkdir(parents=True, exist_ok=True)

    npz_names = [
        f"{line.strip()}.npz"
        for line in Path(args.npz_list).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pair_keys = []
    pair_meta = {}
    method_results = {"jmpr": {}, "elo": {}}

    fieldnames = [
        "scene_npz",
        "pair_id",
        "image0",
        "image1",
        "jmpr_num_matches",
        "jmpr_precision",
        "jmpr_r_err",
        "jmpr_t_err",
        "jmpr_pose_err",
        "elo_num_matches",
        "elo_precision",
        "elo_r_err",
        "elo_t_err",
        "elo_pose_err",
        "match_gain",
        "precision_gain",
        "pose_gain",
        "pose_gain_ratio",
        "selected",
    ]

    selected_rows = []
    total_pairs = 0
    method_specs = (("jmpr", args.jmpr_ckpt), ("elo", args.jopa_ckpt))
    for method_name, ckpt_path in method_specs:
        matcher = load_matcher(config, ckpt_path, device)
        processed_pairs = 0
        for npz_name in npz_names:
            dataset = MegaDepthDataset(
                root_dir=str(Path(args.data_root)),
                npz_path=str(npz_root / npz_name),
                mode="test",
                min_overlap_score=0.0,
                img_resize=args.resize,
                df=8,
                img_padding=True,
                depth_padding=True,
                fp16=False,
            )
            for pair_id in range(len(dataset)):
                if args.max_pairs > 0 and processed_pairs >= args.max_pairs:
                    break
                sample = dataset[pair_id]
                key = (npz_name, pair_id)
                if method_name == "jmpr":
                    pair_keys.append(key)
                    pair_meta[key] = {
                        "scene_npz": npz_name,
                        "pair_id": pair_id,
                        "image0": sample["pair_names"][0],
                        "image1": sample["pair_names"][1],
                    }
                method_results[method_name][key] = run_pair(matcher, sample, config, device)
                processed_pairs += 1
                if processed_pairs % 50 == 0:
                    print(f"[progress] method={method_name} processed_pairs={processed_pairs}")
            if args.max_pairs > 0 and processed_pairs >= args.max_pairs:
                break
        del matcher
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with full_csv.open("w", newline="", encoding="utf-8") as full_handle:
        writer = csv.DictWriter(full_handle, fieldnames=fieldnames)
        writer.writeheader()
        for key in pair_keys:
                total_pairs += 1
                meta = pair_meta[key]
                jmpr_metrics = method_results["jmpr"][key]
                elo_metrics = method_results["elo"][key]
                row = {
                    "scene_npz": meta["scene_npz"],
                    "pair_id": meta["pair_id"],
                    "image0": meta["image0"],
                    "image1": meta["image1"],
                    "jmpr_num_matches": jmpr_metrics["num_matches"],
                    "jmpr_precision": f"{jmpr_metrics['precision']:.6f}",
                    "jmpr_r_err": f"{jmpr_metrics['r_err']:.6f}",
                    "jmpr_t_err": f"{jmpr_metrics['t_err']:.6f}",
                    "jmpr_pose_err": f"{jmpr_metrics['pose_err']:.6f}",
                    "elo_num_matches": elo_metrics["num_matches"],
                    "elo_precision": f"{elo_metrics['precision']:.6f}",
                    "elo_r_err": f"{elo_metrics['r_err']:.6f}",
                    "elo_t_err": f"{elo_metrics['t_err']:.6f}",
                    "elo_pose_err": f"{elo_metrics['pose_err']:.6f}",
                }
                pose_gain = elo_metrics["pose_err"] - jmpr_metrics["pose_err"]
                precision_gain = jmpr_metrics["precision"] - elo_metrics["precision"]
                match_gain = jmpr_metrics["num_matches"] - elo_metrics["num_matches"]
                row["match_gain"] = match_gain
                row["precision_gain"] = f"{precision_gain:.6f}"
                row["pose_gain"] = f"{pose_gain:.6f}"
                row["pose_gain_ratio"] = f"{pose_gain / max(elo_metrics['pose_err'], 1e-6):.6f}"

                judge_row = {
                    "jmpr_r_err": jmpr_metrics["r_err"],
                    "jmpr_t_err": jmpr_metrics["t_err"],
                    "jmpr_pose_err": jmpr_metrics["pose_err"],
                    "jmpr_precision": jmpr_metrics["precision"],
                    "jmpr_num_matches": jmpr_metrics["num_matches"],
                    "elo_r_err": elo_metrics["r_err"],
                    "elo_t_err": elo_metrics["t_err"],
                    "elo_pose_err": elo_metrics["pose_err"],
                    "elo_precision": elo_metrics["precision"],
                    "elo_num_matches": elo_metrics["num_matches"],
                }
                selected = is_selected(judge_row, args)
                row["selected"] = int(selected)
                writer.writerow(row)
                if selected:
                    selected_rows.append(row)

    selected_rows.sort(
        key=lambda row: (
            float(row["pose_gain"]),
            float(row["precision_gain"]),
            int(row["match_gain"]),
        ),
        reverse=True,
    )
    with selected_csv.open("w", newline="", encoding="utf-8") as selected_handle:
        writer = csv.DictWriter(selected_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected_rows)

    print(
        f"[done] total_pairs={total_pairs} "
        f"selected_pairs={len(selected_rows)} "
        f"full_csv={full_csv} selected_csv={selected_csv}"
    )


if __name__ == "__main__":
    main()
