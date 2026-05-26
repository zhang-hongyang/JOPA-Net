import argparse
import os
import pprint
import sys

import pytorch_lightning as pl
import torch
from loguru import logger as loguru_logger

from src.config.default import get_cfg_defaults
from src.lightning.data import MultiSceneDataModule
from src.lightning.lightning_jopa import PL_JOPA
from src.utils.profiler import build_profiler
from src.utils.project import dump_root, ensure_runtime_ready, weights_root


DEFAULT_EVAL_ARGS = {
    "main_cfg_path": "configs/jopa/jopa_full.py",
    "profiler_name": "inference",
    "gpus": 1,
    "num_nodes": 1,
    "num_workers": 4,
    "batch_size": 1,
    "ckpt_path": str(weights_root() / "jopa_outdoor.ckpt"),
    "megasize": 1152,
    "thr": 0.1,
    "deter": True,
    "ransac_times": 5,
    "npe": True,
    "benchmark": True,
    "accelerator": "gpu",
    "strategy": "ddp",
}


def build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("data_cfg_path", type=str, nargs="?", help="data config path")
    parser.add_argument("main_cfg_path", type=str, nargs="?", help="main config path")
    parser.add_argument("--ckpt_path", type=str, default=str(weights_root() / "jopa_outdoor.ckpt"), help="path to the checkpoint")
    parser.add_argument("--dump_dir", type=str, default=None, help="if set, matching results will be written here")
    parser.add_argument("--profiler_name", type=str, default=None, help="options: [inference, pytorch]")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size per gpu")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--thr", type=float, default=None, help="coarse-level matching threshold")
    parser.add_argument("--pixel_thr", type=float, default=None, help="RANSAC threshold")
    parser.add_argument("--ransac", type=str, default=None, help="RANSAC method")
    parser.add_argument("--scannetX", type=int, default=None, help="ScanNet resize X")
    parser.add_argument("--scannetY", type=int, default=None, help="ScanNet resize Y")
    parser.add_argument("--megasize", type=int, default=None, help="MegaDepth resize")
    parser.add_argument("--npe", action="store_true", default=False)
    parser.add_argument("--fp32", action="store_true", default=False)
    parser.add_argument("--ransac_times", type=int, default=None, help="repeat RANSAC for robust evaluation")
    parser.add_argument("--rmbd", type=int, default=None, help="remove border matches")
    parser.add_argument("--deter", action="store_true", default=False, help="use deterministic mode")
    parser.add_argument("--half", action="store_true", default=False, help="pure16")
    parser.add_argument("--flash", action="store_true", default=False, help="enable flash attention path")
    return pl.Trainer.add_argparse_args(parser)


def _inject_default_argv(defaults: dict) -> None:
    args = {**DEFAULT_EVAL_ARGS, **defaults}
    ckpt_path = os.environ.get("JOPA_CKPT", args["ckpt_path"])
    dump_dir = args["dump_dir"]
    if dump_dir is not None and not os.path.isabs(dump_dir):
        dump_dir = str(dump_root() / dump_dir)
    sys.argv = [
        sys.argv[0],
        args["data_cfg_path"],
        args["main_cfg_path"],
        f"--ckpt_path={ckpt_path}",
        f"--dump_dir={dump_dir}",
        f"--gpus={args['gpus']}",
        f"--num_nodes={args['num_nodes']}",
        f"--batch_size={args['batch_size']}",
        f"--num_workers={args['num_workers']}",
        f"--profiler_name={args['profiler_name']}",
        f"--accelerator={args['accelerator']}",
        f"--strategy={args['strategy']}",
    ]
    if args.get("benchmark"):
        sys.argv.append("--benchmark")
    if args.get("npe"):
        sys.argv.append("--npe")
    if args.get("deter"):
        sys.argv.append("--deter")
    if args.get("half"):
        sys.argv.append("--half")
    if args.get("flash"):
        sys.argv.append("--flash")
    if args.get("megasize") is not None:
        sys.argv.extend([f"--megasize={args['megasize']}"])
    if args.get("thr") is not None:
        sys.argv.extend(["--thr", str(args["thr"])])
    if args.get("ransac_times") is not None:
        sys.argv.extend(["--ransac_times", str(args["ransac_times"])])
    if args.get("pixel_thr") is not None:
        sys.argv.extend(["--pixel_thr", str(args["pixel_thr"])])
    if args.get("ransac") is not None:
        sys.argv.extend(["--ransac", str(args["ransac"])])
    if args.get("scannetX") is not None and args.get("scannetY") is not None:
        sys.argv.extend([f"--scannetX={args['scannetX']}", f"--scannetY={args['scannetY']}"])
    if args.get("rmbd") is not None:
        sys.argv.extend(["--rmbd", str(args["rmbd"])])


def run_evaluation(defaults: dict | None = None) -> None:
    ensure_runtime_ready(chdir=True)
    if defaults and len(sys.argv) == 1:
        _inject_default_argv(defaults)

    parser = build_eval_parser()
    args = parser.parse_args()
    pprint.pprint(vars(args))

    config = get_cfg_defaults()
    config.merge_from_file(args.main_cfg_path)
    config.merge_from_file(args.data_cfg_path)

    if config.JOPA.COARSE.NPE is None:
        config.JOPA.COARSE.NPE = [832, 832, 832, 832]
    if args.deter:
        torch.backends.cudnn.deterministic = True
    pl.seed_everything(config.TRAINER.SEED)

    if args.thr is not None:
        config.JOPA.MATCH_COARSE.THR = args.thr
    if args.scannetX is not None and args.scannetY is not None:
        config.DATASET.SCAN_IMG_RESIZEX = args.scannetX
        config.DATASET.SCAN_IMG_RESIZEY = args.scannetY
    if args.megasize is not None:
        config.DATASET.MGDPT_IMG_RESIZE = args.megasize

    if args.npe:
        if config.JOPA.COARSE.ROPE:
            assert config.DATASET.NPE_NAME is not None
        if config.DATASET.NPE_NAME == "megadepth":
            config.JOPA.COARSE.NPE = [
                832,
                832,
                config.DATASET.MGDPT_IMG_RESIZE,
                config.DATASET.MGDPT_IMG_RESIZE,
            ]
        elif config.DATASET.NPE_NAME == "scannet":
            config.JOPA.COARSE.NPE = [
                832,
                832,
                config.DATASET.SCAN_IMG_RESIZEX,
                config.DATASET.SCAN_IMG_RESIZEX,
            ]
    else:
        config.JOPA.COARSE.NPE = [832, 832, 832, 832]

    if args.ransac_times is not None:
        config.JOPA.EVAL_TIMES = args.ransac_times
    if args.rmbd is not None:
        config.JOPA.MATCH_COARSE.BORDER_RM = args.rmbd
    if args.pixel_thr is not None:
        config.TRAINER.RANSAC_PIXEL_THR = args.pixel_thr
    if args.ransac is not None:
        config.TRAINER.POSE_ESTIMATION_METHOD = args.ransac
        if args.ransac == "LO-RANSAC" and config.TRAINER.RANSAC_PIXEL_THR == 0.5:
            config.TRAINER.RANSAC_PIXEL_THR = 2.0
    if args.fp32:
        config.JOPA.MP = False
    if args.half:
        config.JOPA.HALF = True
        config.DATASET.FP16 = True
    else:
        config.JOPA.HALF = False
        config.DATASET.FP16 = False
    if args.flash:
        config.JOPA.COARSE.NO_FLASH = False

    loguru_logger.info("Args and config initialized.")
    profiler = build_profiler(args.profiler_name)
    model = PL_JOPA(config, pretrained_ckpt=args.ckpt_path, profiler=profiler, dump_dir=args.dump_dir)
    loguru_logger.info("JOPA lightning module initialized.")

    data_module = MultiSceneDataModule(args, config)
    loguru_logger.info("DataModule initialized.")

    trainer = pl.Trainer.from_argparse_args(args, replace_sampler_ddp=False, logger=False)
    loguru_logger.info("Start testing.")
    trainer.test(model, datamodule=data_module, verbose=False)


def default_eval_defaults(data_cfg_path: str, dump_dir: str, **overrides) -> dict:
    defaults = {"data_cfg_path": data_cfg_path, "dump_dir": dump_dir}
    defaults.update(overrides)
    return defaults
