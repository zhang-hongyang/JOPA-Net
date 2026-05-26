import math
import argparse
import pprint
from distutils.util import strtobool
from pathlib import Path
import sys

import pytorch_lightning as pl
import torch
from loguru import logger as loguru_logger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities import rank_zero_only

PROJECT_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "src").exists())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.default import get_cfg_defaults
from src.lightning.data import MultiSceneDataModule
from src.lightning.lightning_jopa import PL_JOPA
from src.utils.misc import get_rank_zero_only_logger, setup_gpus
from src.utils.profiler import build_profiler
from src.utils.project import ensure_runtime_ready, log_root


loguru_logger = get_rank_zero_only_logger(loguru_logger)


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("data_cfg_path", type=str, nargs="?", default="configs/data/megadepth_trainval_832.py", help="data config path")
    parser.add_argument("main_cfg_path", type=str, nargs="?", default="configs/jopa/jopa_full.py", help="main config path")
    parser.add_argument("--exp_name", type=str, default="jopa_multigpu")
    parser.add_argument("--batch_size", type=int, default=2, help="batch_size per gpu")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=lambda x: bool(strtobool(x)), nargs="?", default=True)
    parser.add_argument("--ckpt_path", type=str, default=None, help="checkpoint path for resuming or warm start")
    parser.add_argument("--disable_ckpt", action="store_true", help="disable checkpoint saving")
    parser.add_argument("--profiler_name", type=str, default=None, help="options: [inference, pytorch]")
    parser.add_argument("--parallel_load_data", action="store_true", help="load datasets with multiple processes")
    parser.add_argument("--thr", type=float, default=0.1)
    parser.add_argument("--train_coarse_percent", type=float, default=0.1, help="training trick to save GPU memory")
    parser.add_argument("--disable_mp", action="store_true", default=True, help="disable mixed precision")
    parser.add_argument("--deter", action="store_true", default=True, help="use deterministic mode")
    parser = pl.Trainer.add_argparse_args(parser)
    parser.set_defaults(
        max_epochs=30,
        accelerator="gpu",
        gpus=4,
        num_nodes=1,
        check_val_every_n_epoch=1,
        log_every_n_steps=100,
        limit_val_batches=1.0,
        num_sanity_val_steps=10,
        benchmark=True,
    )
    return parser.parse_args()


def main():
    ensure_runtime_ready(chdir=True)
    args = parse_args()
    rank_zero_only(pprint.pprint)(vars(args))

    config = get_cfg_defaults()
    config.merge_from_file(args.main_cfg_path)
    config.merge_from_file(args.data_cfg_path)

    if config.JOPA.COARSE.NPE is None:
        config.JOPA.COARSE.NPE = [832, 832, 832, 832]
    if args.deter:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    pl.seed_everything(config.TRAINER.SEED)

    args.gpus = _n_gpus = setup_gpus(args.gpus)
    config.TRAINER.WORLD_SIZE = _n_gpus * args.num_nodes
    config.TRAINER.TRUE_BATCH_SIZE = config.TRAINER.WORLD_SIZE * args.batch_size
    scaling = config.TRAINER.TRUE_BATCH_SIZE / config.TRAINER.CANONICAL_BS
    config.TRAINER.SCALING = scaling
    config.TRAINER.TRUE_LR = config.TRAINER.CANONICAL_LR * scaling
    config.TRAINER.WARMUP_STEP = math.floor(config.TRAINER.WARMUP_STEP / scaling)

    if args.thr is not None:
        config.JOPA.MATCH_COARSE.THR = args.thr
    if args.disable_mp:
        config.JOPA.MP = False

    profiler = build_profiler(args.profiler_name)
    model = PL_JOPA(config, pretrained_ckpt=args.ckpt_path, profiler=profiler)
    loguru_logger.info("JOPA LightningModule initialized.")

    data_module = MultiSceneDataModule(args, config)
    loguru_logger.info("JOPA DataModule initialized.")

    logger = TensorBoardLogger(save_dir=str(log_root() / "tb_logs"), name=args.exp_name, default_hp_metric=False)
    ckpt_dir = Path(logger.log_dir) / "checkpoints"

    ckpt_callback = ModelCheckpoint(
        monitor="auc@10",
        verbose=True,
        save_top_k=5,
        mode="max",
        save_last=True,
        dirpath=str(ckpt_dir),
        filename="{epoch}-{auc@5:.3f}-{auc@10:.3f}-{auc@20:.3f}",
    )
    callbacks = [LearningRateMonitor(logging_interval="step")]
    if not args.disable_ckpt:
        callbacks.append(ckpt_callback)

    trainer = pl.Trainer.from_argparse_args(
        args,
        strategy=DDPStrategy(find_unused_parameters=False),
        gradient_clip_val=config.TRAINER.GRADIENT_CLIPPING,
        callbacks=callbacks,
        logger=logger,
        sync_batchnorm=config.TRAINER.WORLD_SIZE > 1,
        replace_sampler_ddp=False,
        reload_dataloaders_every_n_epochs=0,
        profiler=profiler,
    )
    loguru_logger.info("Trainer initialized.")
    loguru_logger.info("Start training.")
    trainer.fit(model, datamodule=data_module, ckpt_path=args.ckpt_path)


if __name__ == "__main__":
    main()
