import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.project import ensure_runtime_ready, weights_root


ensure_runtime_ready()
WORKER = PROJECT_ROOT / "scripts/inference/export_multi_backend_worker.py"

DEFAULT_BACKENDS = ["jopa_base", "jopa", "comatch", "roma", "omniglue", "jmpr"]
LAYER_MAP = {
    "jmpr": "14",
    "jopa_base": "0",
    "jopa": "0",
    "comatch": "0",
    "roma": "",
    "omniglue": "",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Export swapped qualitative figures for all selected paper pairs.")
    parser.add_argument("--base-root", required=True, help="Root directory that contains swapped manifests and will store outputs.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--backends",
        default=",".join(DEFAULT_BACKENDS),
        help="Comma-separated backend list.",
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


def run_backend(args, dataset, backend):
    manifest = Path(args.base_root) / dataset / f"{dataset}_pair_manifest_swapped.json"
    output_root = Path(args.base_root) / dataset
    cmd = [
        sys.executable,
        str(WORKER),
        "--backend",
        backend,
        "--manifest",
        str(manifest),
        "--output-root",
        str(output_root),
        "--device",
        args.device,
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
    layer = LAYER_MAP.get(backend, "")
    if layer:
        cmd.extend(["--attention-layer-indices", layer])
    print(f"[run] dataset={dataset} backend={backend}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT_ROOT))


def main():
    args = parse_args()
    backends = [item.strip() for item in args.backends.split(",") if item.strip()]
    for dataset in ["megadepth", "scannet"]:
        for backend in backends:
            run_backend(args, dataset, backend)
    print("[done] swapped exports finished")


if __name__ == "__main__":
    main()
