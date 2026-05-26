# JOPA-Net

JOPA-Net is a detector-free matcher for robust semi-dense image matching under noisy pose priors.

![Overview](figs/multi_platform_and_pose_prior.png)

## Introduction

JOPA-Net injects pose priors into matching instead of using geometry only as a post-filter. The released codebase is organized as an independent `JOPA` project for training, evaluation, and qualitative export.

Main ideas:

- Geometry-guided routing attention to focus matching on epipolar-feasible regions.
- Differentiable pose refinement to feed geometric updates back into the matcher.
- Uncertainty-aware bandwidth control for noisy priors.
- A coarse-to-fine pipeline for close-range, vehicle, airborne, and satellite imagery.

![Architecture](figs/network.png)

## Installation

### Option A: use existing `jopa`

```bash
conda activate jopa
pip install -r requirements_jopa.txt
```

### Option B: create a new environment

```bash
conda env create -f environment.yaml
conda activate jopa
pip install -r requirements.txt
```

## Data

Configure local paths with `.env`:

```bash
cp .env.example .env
```

Important variables:

- `JOPA_DATA_ROOT`
- `JOPA_WEIGHTS_ROOT`
- `JOPA_EXTERNAL_ROOT`
- `JOPA_LOG_ROOT`
- `JOPA_DUMP_ROOT`
- `JOPA_CKPT`

Datasets used in this project:

| Scenario | Dataset | Local folder | Source |
| --- | --- | --- | --- |
| Close-range outdoor | MegaDepth | `data/megadepth` | Li and Snavely, CVPR 2018, *MegaDepth: Learning Single-View Depth from Internet Photos* |
| Close-range indoor | ScanNet | `data/scannet` | Dai et al., CVPR 2017, *ScanNet: Richly-Annotated 3D Reconstructions of Indoor Scenes* |
| Airborne cross-spectral | MTV | `data/mtv` | Liu et al., Remote Sensing 2022, *A Multi-View Thermal-Visible Image Dataset for Cross-Spectral Matching* |
| Satellite multi-view | WHU-TLC SatMVS | `data/satellite` | Gao et al., ICCV 2021, *Rational polynomial camera model warping for deep learning based satellite multi-view stereo matching* |

Notes:

- `assets/megadepth_test_1500_scene_info` and `assets/scannet_test_1500` are bundled evaluation metadata.
- Public datasets should be downloaded from their official release channels.

## Quick Start

### Inference

```bash
python scripts/test_general.py \
  configs/data/megadepth_test_1500.py \
  configs/jopa/jopa_full.py \
  --ckpt_path weights/jopa_outdoor.ckpt \
  --dump_dir dump/jopa_full_megadepth \
  --gpus=1 --accelerator gpu --strategy ddp \
  --batch_size=1 --num_workers=4 --profiler_name inference \
  --benchmark --megasize 1152 --npe --thr 0.1 --deter --ransac_times 5
```

Shortcut scripts:

```bash
python test_mega.py
python test_scan.py
python test_mtv.py
python test_satellite.py
```

Example qualitative result:

![ScanNet](figs/scannet_compare.png)

### Training

```bash
python train.py \
  configs/data/megadepth_trainval_832.py \
  configs/jopa/jopa_full.py \
  --exp_name jopa_outdoor \
  --gpus=1 --accelerator gpu --strategy ddp \
  --batch_size=2 --num_workers=4 --thr 0.1 --disable_mp --deter
```

Resume training:

```bash
python train_resume.py \
  configs/data/megadepth_trainval_832.py \
  configs/jopa/jopa_full.py \
  --exp_name jopa_resume \
  --ckpt_path weights/jopa_outdoor.ckpt \
  --gpus=1 --accelerator gpu --strategy ddp
```

Multi-GPU helper:

```bash
JOPA_VISIBLE_DEVICES=0,1 JOPA_NUM_GPUS=2 bash run_train_2gpu.sh
```

## Evaluation

Reproduce benchmark scripts:

```bash
bash scripts/reproduce_test/outdoor_full_auc.sh
bash scripts/reproduce_test/indoor_full_auc.sh
bash scripts/reproduce_test/outdoor_opt_auc.sh
bash scripts/reproduce_test/indoor_opt_auc.sh
```

Qualitative export:

```bash
python scripts/inference/export_pair_figures.py \
  --dataset megadepth \
  --scene-npz 0015_0.1_0.3.npz \
  --pair-id 0 \
  --ckpt weights/jopa_outdoor.ckpt \
  --method-name jopa \
  --output-dir dump/qualitative
```

## Project Structure

```text
JOPA-Net/
├── assets/
├── configs/
├── docs/
├── figs/
├── gt_creation/
├── scripts/
├── src/
├── train.py
├── train_resume.py
└── test_*.py
```
