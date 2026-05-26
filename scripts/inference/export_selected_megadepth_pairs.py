import argparse
import csv
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from export_pair_figures import (
    build_config,
    export_attention_maps,
    export_matching_figure,
    load_matcher,
    make_dataset_from_args,
    save_summary,
    to_batch,
)
from visualizer import get_local


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export JMPR and JOPA figures for selected MegaDepth pairs."
    )
    parser.add_argument(
        "--pair-list",
        required=True,
        help="CSV file produced by mine_megadepth_hard_pairs.py",
    )
    parser.add_argument("--jmpr-ckpt", required=True, help="JMPR checkpoint path")
    parser.add_argument("--jopa-ckpt", required=True, help="JOPA checkpoint path")
    parser.add_argument("--output-root", required=True, help="Root directory for all exports")
    parser.add_argument("--resize", type=int, default=1152, help="Long side resize")
    parser.add_argument("--thr", type=float, default=0.1, help="Matching threshold")
    parser.add_argument("--device", default="cuda:0", help="Inference device")
    parser.add_argument("--attention-layer-indices", default="14", help="Cross-attention cache indices")
    parser.add_argument("--query-index", type=int, default=-1, help="Fixed query index")
    parser.add_argument(
        "--attention-style",
        default="raw",
        choices=["pure", "overlay_pixel", "raw"],
        help="Attention rendering style",
    )
    parser.add_argument("--attention-alpha", type=float, default=0.6, help="Overlay alpha")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only export the first N selected pairs. 0 means all.",
    )
    return parser.parse_args()


def read_selected_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [row for row in reader]
    return rows


def main():
    args = parse_args()
    rows = read_selected_rows(args.pair_list)
    if args.limit > 0:
        rows = rows[: args.limit]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config_args = argparse.Namespace(
        dataset="megadepth",
        scene_npz=None,
        pair_id=0,
        ckpt=None,
        method_name="",
        output_dir="",
        resize=args.resize,
        thr=args.thr,
        device=args.device,
        attention_layer_indices=args.attention_layer_indices,
        query_index=args.query_index,
        attention_style=args.attention_style,
        attention_alpha=args.attention_alpha,
    )
    config = build_config(config_args)
    jmpr_matcher = load_matcher(config, args.jmpr_ckpt, device)
    jopa_matcher = load_matcher(config, args.jopa_ckpt, device)
    indices = [int(x) for x in args.attention_layer_indices.split(",") if x.strip()]

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows, start=1):
        scene_npz = row["scene_npz"]
        pair_id = int(row["pair_id"])
        config_args.scene_npz = scene_npz
        config_args.pair_id = pair_id
        dataset = make_dataset_from_args(config_args)
        sample = dataset[pair_id]
        pair_root = output_root / f"{Path(scene_npz).stem}_pair{pair_id:04d}"
        pair_root.mkdir(parents=True, exist_ok=True)

        shared_query_index = args.query_index
        for method_name, matcher in (("jmpr", jmpr_matcher), ("jopa", jopa_matcher)):
            output_dir = pair_root / method_name
            output_dir.mkdir(parents=True, exist_ok=True)
            batch = to_batch(sample, device)
            batch["use_epipolar_mask"] = method_name != "jopa"
            batch["method_name"] = [method_name]
            get_local.clear()
            with torch.no_grad():
                with torch.autocast(
                    enabled=config.JOPA.MP and device.type == "cuda",
                    device_type="cuda" if device.type == "cuda" else "cpu",
                ):
                    matcher(batch)

            export_matching_figure(batch, config, output_dir)
            attention_files, selected_query = export_attention_maps(
                batch,
                output_dir,
                indices,
                query_index=shared_query_index,
                attention_style=args.attention_style,
                attention_alpha=args.attention_alpha,
            )
            if shared_query_index < 0:
                shared_query_index = selected_query
            save_summary(
                batch,
                sample,
                output_dir,
                method_name.upper(),
                scene_npz,
                pair_id,
                attention_files,
                selected_query,
            )
        print(f"[progress] {idx}/{len(rows)} exported {scene_npz} pair {pair_id}")


if __name__ == "__main__":
    main()
