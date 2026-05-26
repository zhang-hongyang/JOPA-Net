import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.megadepth import MegaDepthDataset
from src.datasets.scannet import ScanNetDataset
from src.utils.project import data_root, ensure_runtime_ready, weights_root


ensure_runtime_ready()
PROJECT_ROOT = Path(__file__).resolve().parents[2]


MEGADEPTH_NPZ_ROOT = PROJECT_ROOT / "assets/megadepth_test_1500_scene_info"
MEGADEPTH_DATA_ROOT = data_root() / "megadepth/test"
SCANNET_NPZ_PATH = PROJECT_ROOT / "assets/scannet_test_1500/test.npz"
SCANNET_INTRINSICS_PATH = PROJECT_ROOT / "assets/scannet_test_1500/intrinsics.npz"
SCANNET_DATA_ROOT = data_root() / "scannet/test"

BACKEND_DEFAULT_LAYERS = {
    "jmpr": "14",
    "jopa_base": "0",
    "jopa": "0",
    "comatch": "0",
    "roma": "",
    "omniglue": "",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Export qualitative figures for multiple backends.")
    parser.add_argument("--dataset", required=True, choices=["megadepth", "scannet"])
    parser.add_argument("--pair-list", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--selection-root", default="", help="Existing selected-result root used to filter the final pair set.")
    parser.add_argument("--backends", default="jopa_base,jopa,comatch,roma,omniglue,jmpr")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--attention-layer-indices",
        default="auto",
        help="Comma-separated layer indices, or 'auto' to use backend-specific defaults.",
    )
    parser.add_argument(
        "--jmpr-ckpt",
        default=str(weights_root() / "jmpr.ckpt"),
    )
    parser.add_argument("--jopa-base-ckpt", default=str(weights_root() / "jopa_base.ckpt"))
    parser.add_argument("--jopa-ckpt", default=str(weights_root() / "jopa_outdoor.ckpt"))
    parser.add_argument("--comatch-ckpt", default=str(weights_root() / "comatch_outdoor.ckpt"))
    parser.add_argument("--omniglue-og-export", default=str(weights_root() / "omniglue/og_export"))
    parser.add_argument("--omniglue-sp-export", default=str(weights_root() / "omniglue/sp_v6"))
    parser.add_argument("--omniglue-dino-export", default=str(weights_root() / "omniglue/dinov2_vitb14_pretrain.pth"))
    return parser.parse_args()


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mega_pair_key(row):
    return f"{Path(row['scene_npz']).stem}_pair{int(row['pair_id']):04d}"


def scannet_pair_key(row):
    return f"{row['scene_id']}_pair{int(row['pair_id']):04d}"


def read_existing_selection(selection_root):
    selection_root = Path(selection_root)
    selected = {}
    if not selection_root.exists():
        return selected
    for pair_dir in selection_root.iterdir():
        if not pair_dir.is_dir():
            continue
        query_index = -1
        summary_path = pair_dir / "jmpr" / "summary.txt"
        if summary_path.exists():
            for line in summary_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("query_index:"):
                    try:
                        query_index = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        query_index = -1
                    break
        selected[pair_dir.name] = {"query_index": query_index}
    return selected


def load_megadepth_datasets(rows):
    datasets = {}
    for row in rows:
        scene_npz = row["scene_npz"]
        if scene_npz in datasets:
            continue
        datasets[scene_npz] = MegaDepthDataset(
            root_dir=str(MEGADEPTH_DATA_ROOT),
            npz_path=str(MEGADEPTH_NPZ_ROOT / scene_npz),
            mode="test",
            min_overlap_score=0.0,
            img_resize=1152,
            df=8,
            img_padding=True,
            depth_padding=True,
            fp16=False,
        )
    return datasets


def build_manifest(args, rows):
    selection = read_existing_selection(args.selection_root) if args.selection_root else {}
    if selection:
        key_fn = mega_pair_key if args.dataset == "megadepth" else scannet_pair_key
        rows = [row for row in rows if key_fn(row) in selection]
    elif rows and "selected" in rows[0]:
        rows = [row for row in rows if str(row["selected"]).strip() == "1"]

    pairs = []
    if args.dataset == "megadepth":
        datasets = load_megadepth_datasets(rows)
        for row in rows:
            scene_npz = row["scene_npz"]
            pair_id = int(row["pair_id"])
            pair_key = mega_pair_key(row)
            sample = datasets[scene_npz][pair_id]
            rel0, rel1 = sample["pair_names"]
            pair_meta = {
                "dataset_key": "megadepth",
                "dataset_name": "MegaDepth",
                "scene_npz": scene_npz,
                "scene_id": str(sample["scene_id"]),
                "pair_id": pair_id,
                "pair_key": pair_key,
                "pair_names": [str(rel0), str(rel1)],
                "image0_path": str(MEGADEPTH_DATA_ROOT / rel0),
                "image1_path": str(MEGADEPTH_DATA_ROOT / rel1),
                "K0": sample["K0"].cpu().numpy().tolist(),
                "K1": sample["K1"].cpu().numpy().tolist(),
                "T_0to1": sample["T_0to1"].cpu().numpy().tolist(),
                "T_1to0": sample["T_1to0"].cpu().numpy().tolist(),
                "query_index": selection.get(pair_key, {}).get("query_index", -1),
            }
            pairs.append(pair_meta)
    else:
        dataset = ScanNetDataset(
            root_dir=str(SCANNET_DATA_ROOT),
            npz_path=str(SCANNET_NPZ_PATH),
            intrinsic_path=str(SCANNET_INTRINSICS_PATH),
            mode="test",
            img_resize=(640, 480),
            min_overlap_score=0.0,
            fp16=False,
        )
        for row in rows:
            pair_id = int(row["pair_id"])
            pair_key = scannet_pair_key(row)
            sample = dataset[pair_id]
            rel0, rel1 = sample["pair_names"]
            pair_meta = {
                "dataset_key": "scannet",
                "dataset_name": "ScanNet",
                "scene_npz": None,
                "scene_id": str(sample["scene_id"]),
                "pair_id": pair_id,
                "pair_key": pair_key,
                "pair_names": [str(rel0), str(rel1)],
                "image0_path": str(SCANNET_DATA_ROOT / rel0),
                "image1_path": str(SCANNET_DATA_ROOT / rel1),
                "K0": sample["K0"].cpu().numpy().tolist(),
                "K1": sample["K1"].cpu().numpy().tolist(),
                "T_0to1": sample["T_0to1"].cpu().numpy().tolist(),
                "T_1to0": sample["T_1to0"].cpu().numpy().tolist(),
                "query_index": selection.get(pair_key, {}).get("query_index", -1),
            }
            pairs.append(pair_meta)

    return {"dataset": args.dataset, "pairs": pairs}


def run_backend(args, manifest_path, backend):
    worker = PROJECT_ROOT / "scripts/inference/export_multi_backend_worker.py"
    layer_indices = args.attention_layer_indices
    if layer_indices == "auto":
        layer_indices = BACKEND_DEFAULT_LAYERS.get(backend, "")
    cmd = [
        sys.executable,
        str(worker),
        "--backend",
        backend,
        "--manifest",
        str(manifest_path),
        "--output-root",
        str(Path(args.output_root)),
        "--device",
        args.device,
        "--attention-layer-indices",
        layer_indices,
        "--jmpr-ckpt",
        args.jmpr_ckpt,
        "--jopa-base-ckpt",
        args.jopa_base_ckpt,
        "--jopa-ckpt",
        args.jopa_ckpt,
        "--comatch-ckpt",
        args.comatch_ckpt,
        "--omniglue-og-export",
        args.omniglue_og_export,
        "--omniglue-sp-export",
        args.omniglue_sp_export,
        "--omniglue-dino-export",
        args.omniglue_dino_export,
    ]
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = read_csv_rows(args.pair_list)
    manifest = build_manifest(args, rows)
    if not manifest["pairs"]:
        raise RuntimeError("No pairs selected for export.")

    manifest_path = output_root / f"{args.dataset}_pair_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] saved {manifest_path} with {len(manifest['pairs'])} pairs")

    backends = [item.strip() for item in args.backends.split(",") if item.strip()]
    for backend in backends:
        print(f"[backend] running {backend}")
        run_backend(args, manifest_path, backend)


if __name__ == "__main__":
    main()
