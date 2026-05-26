"""
GeoFormer training config: extends the full JOPA config with
Geometry-as-Attention (GBA + ESC + EpiPE) modules.

To train:
    python train.py --config configs/jopa/jopa_geoformer.py
"""
from src.config.default import _CN as cfg

# ---- Training config (same as full model baseline) ----
cfg.TRAINER.CANONICAL_LR = 8e-3
cfg.TRAINER.WARMUP_STEP = 1875  # 3 epochs
cfg.TRAINER.WARMUP_RATIO = 0.1
cfg.TRAINER.MSLR_MILESTONES = [8, 12, 16, 20, 24]
cfg.TRAINER.RANSAC_PIXEL_THR = 0.5
cfg.TRAINER.OPTIMIZER = "adamw"
cfg.TRAINER.ADAMW_DECAY = 0.1
cfg.TRAINER.EPI_ERR_THR = 5e-4
cfg.TRAINER.GRADIENT_CLIPPING = 0.0
cfg.JOPA.LOSS.FINE_TYPE = 'l2'
cfg.JOPA.LOSS.COARSE_OVERLAP_WEIGHT = True
cfg.JOPA.LOSS.FINE_OVERLAP_WEIGHT = True
cfg.JOPA.LOSS.LOCAL_WEIGHT = 0.25
cfg.JOPA.MATCH_COARSE.TRAIN_COARSE_PERCENT = 0.3
cfg.JOPA.MATCH_COARSE.SPARSE_SPVS = True

# ---- Model config ----
cfg.JOPA.RESOLUTION = (8, 1)
cfg.JOPA.FINE_WINDOW_SIZE = 8
cfg.JOPA.ALIGN_CORNER = False
cfg.JOPA.MP = True
cfg.JOPA.REPLACE_NAN = True
cfg.JOPA.EVAL_TIMES = 5
cfg.JOPA.COARSE.NO_FLASH = True
cfg.JOPA.MATCH_COARSE.THR = 0.2
cfg.JOPA.MATCH_FINE.LOCAL_REGRESS_TEMPERATURE = 10.0
cfg.JOPA.MATCH_FINE.LOCAL_REGRESS_SLICEDIM = 8

# ---- GeoFormer config ----
cfg.JOPA.USE_GEOFORMER = True  # Enable GeoFormer pipeline
cfg.JOPA.GEOFORMER.ESC_WEIGHT = 0.1     # Epipolar Self-Consistency loss weight
cfg.JOPA.GEOFORMER.POSE_WEIGHT = 0.5    # Pose supervision loss weight
cfg.JOPA.GEOFORMER.USE_EPIPE = False     # EpiPE disabled by default (Phase 3)

# ---- GeoFormer loss weights ----
cfg.JOPA.LOSS.ESC_WEIGHT = 0.1
cfg.JOPA.LOSS.POSE_WEIGHT = 0.5

# ---- Dataset config ----
cfg.DATASET.FP16 = False

# ---- Full model config ----
cfg.JOPA.MATCH_COARSE.FP16MATMUL = False
