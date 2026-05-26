
from collections import defaultdict
import os
import pprint
from loguru import logger
from pathlib import Path

import torch
import numpy as np
import pytorch_lightning as pl
from matplotlib import pyplot as plt

from src.jopa import JOPA
from src.jopa.utils.supervision import compute_supervision_coarse, compute_supervision_fine
from src.losses.jopa_loss import JOPALoss
from src.optimizers import build_optimizer, build_scheduler
from src.utils.metrics import (
    compute_symmetrical_epipolar_errors,
    compute_pose_errors,
    compute_depth_errors,
    aggregate_metrics,
    aggregate_metrics_save,
    rotate_image_tensor,
    rotate_image_color_tensor,
    apply_inverse_affine_to_points,
)
from src.utils.plotting import make_matching_figures, make_matching_figures_color
from src.utils.comm import gather, all_gather
from src.utils.misc import lower_config, flattenList
from src.utils.profiler import PassThroughProfiler

from torch.profiler import profile
import torch.distributed as dist

def reparameter(matcher):
    module = matcher.backbone.layer0
    if hasattr(module, 'switch_to_deploy'):
        module.switch_to_deploy()
    for modules in [matcher.backbone.layer1, matcher.backbone.layer2, matcher.backbone.layer3]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    for modules in [matcher.fine_preprocess.layer2_outconv2, matcher.fine_preprocess.layer1_outconv2]:
        for module in modules:
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()
    return matcher


class PL_JOPA(pl.LightningModule):
    def __init__(self, config, pretrained_ckpt=None, profiler=None, dump_dir=None):
        """
        TODO:
            - use the new version of PL logging API.
        """
        super().__init__()
        # Misc
        self.config = config  # full config
        if self.config.JOPA.COARSE.NPE is None:
            self.config.JOPA.COARSE.NPE = [832, 832, 832, 832]
        _config = lower_config(self.config)
        self.jopa_cfg = lower_config(_config['jopa'])
        self.profiler = profiler or PassThroughProfiler()
        self.n_vals_plot = max(config.TRAINER.N_VAL_PAIRS_TO_PLOT // config.TRAINER.WORLD_SIZE, 1)

        # Matcher: JOPA
        self.matcher = JOPA(config=_config['jopa'], profiler=self.profiler)
        self.loss = JOPALoss(_config)

        # Pretrained weights
        if pretrained_ckpt:
            state_dict = torch.load(pretrained_ckpt, map_location='cpu')['state_dict']
            msg=self.matcher.load_state_dict(state_dict, strict=False)
            logger.info(f"Load \'{pretrained_ckpt}\' as pretrained checkpoint")
        
        # Testing
        self.dump_dir = dump_dir
        self.warmup = False
        self.reparameter = False
        self.use_cuda_timing = torch.cuda.is_available()
        self.start_event = torch.cuda.Event(enable_timing=True) if self.use_cuda_timing else None
        self.end_event = torch.cuda.Event(enable_timing=True) if self.use_cuda_timing else None
        self.total_ms = 0

    def configure_optimizers(self):
        # FIXME: The scheduler did not work properly when `--resume_from_checkpoint`
        optimizer = build_optimizer(self, self.config)
        scheduler = build_scheduler(self.config, optimizer)
        return [optimizer], [scheduler]
    
    def optimizer_step(
            self, epoch, batch_idx, optimizer, optimizer_idx,
            optimizer_closure, on_tpu, using_native_amp, using_lbfgs):
        # learning rate warm up
        warmup_step = self.config.TRAINER.WARMUP_STEP
        if self.trainer.global_step < warmup_step:
            if self.config.TRAINER.WARMUP_TYPE == 'linear':
                base_lr = self.config.TRAINER.WARMUP_RATIO * self.config.TRAINER.TRUE_LR
                lr = base_lr + \
                    (self.trainer.global_step / self.config.TRAINER.WARMUP_STEP) * \
                    abs(self.config.TRAINER.TRUE_LR - base_lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
            elif self.config.TRAINER.WARMUP_TYPE == 'constant':
                pass
            else:
                raise ValueError(f'Unknown lr warm-up strategy: {self.config.TRAINER.WARMUP_TYPE}')

        # update params
        optimizer.step(closure=optimizer_closure)
        optimizer.zero_grad()
    
    def _trainval_inference(self, batch):
        with self.profiler.profile("Compute coarse supervision"):
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_coarse(batch, self.config)
        
        with self.profiler.profile("JOPA"):
            with torch.autocast(enabled=self.config.JOPA.MP, device_type='cuda'):
                self.matcher(batch)
        
        with self.profiler.profile("Compute fine supervision"):
            with torch.autocast(enabled=False, device_type='cuda'):
                compute_supervision_fine(batch, self.config, self.logger)
            
        with self.profiler.profile("Compute losses"):
            with torch.autocast(enabled=self.config.JOPA.MP, device_type='cuda'):
                self.loss(batch)
    
    def _compute_metrics(self, batch):
        compute_symmetrical_epipolar_errors(batch)  # compute epi_errs for each match
        compute_pose_errors(batch, self.config)  # compute R_errs, t_errs, pose_errs for each pair
        compute_depth_errors(batch, self.config)  # compute depth errors for each pair

        rel_pair_names = list(zip(*batch['pair_names']))
        bs = batch['image0'].size(0)
        metrics = {
            # to filter duplicate pairs caused by DistributedSampler
            'identifiers': ['#'.join(rel_pair_names[b]) for b in range(bs)],
            'epi_errs': [(batch['epi_errs'].reshape(-1,1))[batch['m_bids'] == b].reshape(-1).cpu().numpy() for b in range(bs)],
            'R_errs': batch['R_errs'],
            't_errs': batch['t_errs'],
            'depth_errs': [batch['depth_errs'][batch['m_bids'] == b].cpu().numpy() for b in range(bs)],
            'inliers': batch['inliers'],
            'num_matches': [batch['mconf'].shape[0]], # batch size = 1 only
            }
        ret_dict = {'metrics': metrics}
        return ret_dict, rel_pair_names
    
    def training_step(self, batch, batch_idx):
        self._trainval_inference(batch)
        
        # logging
        if self.trainer.global_rank == 0 and self.global_step % self.trainer.log_every_n_steps == 0:
            # scalars
            for k, v in batch['loss_scalars'].items():
                self.logger.experiment.add_scalar(f'train/{k}', v, self.global_step)

            # figures
            if self.config.TRAINER.ENABLE_PLOTTING:
                compute_symmetrical_epipolar_errors(batch)  # compute epi_errs for each match
                figures = make_matching_figures(batch, self.config, self.config.TRAINER.PLOT_MODE)
                for k, v in figures.items():
                    self.logger.experiment.add_figure(f'train_match/{k}', v, self.global_step)
        return {'loss': batch['loss']}

    def training_epoch_end(self, outputs):
        avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
        if self.trainer.global_rank == 0:
            self.logger.experiment.add_scalar(
                'train/avg_loss_on_epoch', avg_loss,
                global_step=self.current_epoch)

    def on_validation_epoch_start(self):
        self.matcher.fine_matching.validate = True

    def validation_step(self, batch, batch_idx):
        self._trainval_inference(batch)
        
        ret_dict, _ = self._compute_metrics(batch)
        
        val_plot_interval = max(self.trainer.num_val_batches[0] // self.n_vals_plot, 1)
        figures = {self.config.TRAINER.PLOT_MODE: []}  # 初始化 figures，确保键存在
        
        # 仅在 rank 0 执行绘图，避免其他进程参与绘图
        if self.trainer.global_rank == 0 and batch_idx % val_plot_interval == 0:
            generated_figures = make_matching_figures(batch, self.config, mode=self.config.TRAINER.PLOT_MODE)
            # 确保返回的值是 Matplotlib 的 Figure 对象
            if isinstance(generated_figures, dict):
                figures[self.config.TRAINER.PLOT_MODE] = [
                    fig for fig in generated_figures.values() if isinstance(fig, plt.Figure)
                ]
    
        return {
            **ret_dict,
            'loss_scalars': batch['loss_scalars'],
            'figures': figures,
        }

    def validation_epoch_end(self, outputs):
        self.matcher.fine_matching.validate = False
        multi_outputs = [outputs] if not isinstance(outputs[0], (list, tuple)) else outputs
        multi_val_metrics = defaultdict(list)
        
        for valset_idx, outputs in enumerate(multi_outputs):
            cur_epoch = self.trainer.current_epoch
            # PL 1.8+: running_sanity_check was renamed to _run_sanity_check
            is_sanity = getattr(self.trainer, 'running_sanity_check',
                                getattr(self.trainer, '_run_sanity_check', False))
            if not getattr(self.trainer, 'resume_from_checkpoint', None) and is_sanity:
                cur_epoch = -1
    
            # 1. loss_scalars: dict of list, on cpu
            _loss_scalars = [o['loss_scalars'] for o in outputs]
            loss_scalars = {k: flattenList(all_gather([_ls[k] for _ls in _loss_scalars])) for k in _loss_scalars[0]}
    
            # 2. val metrics: dict of list, numpy
            _metrics = [o['metrics'] for o in outputs]
            metrics = {k: flattenList(all_gather(flattenList([_me[k] for _me in _metrics]))) for k in _metrics[0]}
            val_metrics_4tb = aggregate_metrics(metrics, self.config.TRAINER.EPI_ERR_THR, config=self.config)
            for thr in [5, 10, 20]:
                multi_val_metrics[f'auc@{thr}'].append(val_metrics_4tb[f'auc@{thr}'])
            
            # 3. figures
            _figures = [o['figures'] for o in outputs]
            figures = defaultdict(list)
            for k in _figures[0]:
                gathered_figures = gather(flattenList([_me[k] for _me in _figures]))
                # 过滤非 Matplotlib Figure 类型的值
                figures[k].extend([fig for fig in gathered_figures if isinstance(fig, plt.Figure)])
    
            # tensorboard records only on rank 0
            if self.trainer.global_rank == 0:
                for k, v in loss_scalars.items():
                    mean_v = torch.stack(v).mean()
                    self.logger.experiment.add_scalar(f'val_{valset_idx}/avg_{k}', mean_v, global_step=cur_epoch)
    
                for k, v in val_metrics_4tb.items():
                    self.logger.experiment.add_scalar(f"metrics_{valset_idx}/{k}", v, global_step=cur_epoch)
                
                for k, v in figures.items():
                    for plot_idx, fig in enumerate(v):
                        if isinstance(fig, plt.Figure):  # 确保是 Matplotlib Figure 对象
                            self.logger.experiment.add_figure(
                                f'val_match_{valset_idx}/{k}/pair-{plot_idx}', fig, cur_epoch, close=True)
                plt.close('all')
    
        for thr in [5, 10, 20]:
            self.log(f'auc@{thr}', torch.tensor(np.mean(multi_val_metrics[f'auc@{thr}'])))

    def test_step(self, batch, batch_idx):
        use_cuda = self.use_cuda_timing and batch['image0'].is_cuda
        if (self.config.JOPA.BACKBONE_TYPE == 'RepVGG') and not self.reparameter:
            self.matcher = reparameter(self.matcher)
            if self.config.JOPA.HALF:
                self.matcher = self.matcher.eval().half()
            self.reparameter = True

        # target_str = '269327741'
        # target_str = 'scene0713_00/color/1575.jpg'
        # target_str = 'DJI_20210704174603_0006_Z'
        # pair_names = batch['pair_names']
        # all_paths = [p[0] for p in pair_names]
        # if not any(target_str in path for path in all_paths):
        #     return  # 跳过后续 test 步骤

        if not self.warmup:
            if self.config.JOPA.HALF:
                for i in range(50):
                    self.matcher(batch)
            else:
                with torch.autocast(enabled=self.config.JOPA.MP and use_cuda, device_type='cuda'):
                    for i in range(50):
                        self.matcher(batch)
            self.warmup = True
            if use_cuda:
                torch.cuda.synchronize()

        if 'rotate_angle1' in batch:
            angles = batch['rotate_angle']  # shape: [B, 2]
            if isinstance(angles, torch.Tensor):
                angles = angles.detach().cpu().numpy()
            angles = np.array(angles).reshape(-1, 2)  # shape: [B, 2]

            new_image0 = []
            new_image1 = []
            new_image0_color = []
            new_image1_color = []
            B = batch['image0'].shape[0]
            for i in range(B):
                angle0 = float(angles[i, 0])
                angle1 = float(angles[i, 1])
                img0 = batch['image0'][i]
                img1 = batch['image1'][i]
                img0_color = batch['image0_color'][i]
                img1_color = batch['image1_color'][i]

                img0_rot = rotate_image_tensor(img0, angle0)
                img1_rot = rotate_image_tensor(img1, angle1)
                img0_color_rot = rotate_image_color_tensor(img0_color, angle0)
                img1_color_rot = rotate_image_color_tensor(img1_color, angle1)

                new_image0.append(img0_rot)
                new_image1.append(img1_rot)
                new_image0_color.append(img0_color_rot)
                new_image1_color.append(img1_color_rot)
            batch['image0'] = torch.stack(new_image0, dim=0)
            batch['image1'] = torch.stack(new_image1, dim=0)
            batch['image0_color'] = torch.stack(new_image0_color, dim=0)
            batch['image1_color'] = torch.stack(new_image1_color, dim=0)

        if self.config.JOPA.HALF:
            if use_cuda:
                self.start_event.record()
            self.matcher(batch)
            if use_cuda:
                self.end_event.record()
                torch.cuda.synchronize()
                self.total_ms += self.start_event.elapsed_time(self.end_event)
        else:
            with torch.autocast(enabled=self.config.JOPA.MP and use_cuda, device_type='cuda'):
                if use_cuda:
                    self.start_event.record()
                self.matcher(batch)
                if use_cuda:
                    self.end_event.record()
                    torch.cuda.synchronize()
                    self.total_ms += self.start_event.elapsed_time(self.end_event)

        ret_dict, rel_pair_names = self._compute_metrics(batch)

        # 匹配点逆旋转
        if 'rotate_angle1' in batch and 'mkpts0_f' in batch and 'mkpts1_f' in batch:
            angles = batch['rotate_angle']
            if isinstance(angles, torch.Tensor):
                angles = angles.detach().cpu().numpy()
            angles = np.array(angles).reshape(-1, 2)  # [B,2]
            B = batch['image0'].shape[0]
            for i in range(B):
                angle0 = float(angles[i, 0])
                angle1 = float(angles[i, 1])
                # 获取当前batch的匹配点
                mkpts0 = batch['mkpts0_f'][i].detach().cpu().numpy()
                mkpts1 = batch['mkpts1_f'][i].detach().cpu().numpy()
                # 获取当前图像shape
                img0_shape = batch['image0_color'][i].shape  # torch tensor, shape [H,W,3] or [3,H,W]
                img1_shape = batch['image1_color'][i].shape
                if len(img0_shape) == 3 and img0_shape[0] in [1,3]:
                    img0_shape = (img0_shape[1], img0_shape[2])
                else:
                    img0_shape = (img0_shape[0], img0_shape[1])
                if len(img1_shape) == 3 and img1_shape[0] in [1,3]:
                    img1_shape = (img1_shape[1], img1_shape[2])
                else:
                    img1_shape = (img1_shape[0], img1_shape[1])
                # 逆旋转
                mkpts0_inv = apply_inverse_affine_to_points(mkpts0, angle0, img0_shape)
                mkpts1_inv = apply_inverse_affine_to_points(mkpts1, angle1, img1_shape)
                # 回写到batch（如需后续评估/可视化用）
                batch['mkpts0_f'][i] = torch.from_numpy(mkpts0_inv).type_as(batch['mkpts0_f'][i])
                batch['mkpts1_f'][i] = torch.from_numpy(mkpts1_inv).type_as(batch['mkpts1_f'][i])

        generated_figures = {self.config.TRAINER.PLOT_MODE: []}  # 初始化 figures，确保键存在
        if not self.training and self.dump_dir is not None:
            save_path = os.path.join(self.dump_dir, 'viz')
            pair_names = batch['pair_names']
            scene_id = batch['scene_id']
            scene_id_last = os.path.basename(str(scene_id[0]))
            img_name = '_'.join([scene_id_last] + [os.path.splitext(os.path.basename(p[0]))[0] for p in pair_names]) + '.png'
            save_file = os.path.join(save_path, img_name)
            os.makedirs(save_path, exist_ok=True)
            generated_figures = make_matching_figures_color(batch, self.config, mode='evaluation')
            if isinstance(generated_figures, dict):
                for name, figs in generated_figures.items():
                    if isinstance(figs, list):
                        for idx, fig in enumerate(figs):
                            fig.savefig(f"{save_file}.png")
                            plt.close(fig)
                    else:
                        figs.savefig(f"{save_file}_{name}.png")
                        plt.close(figs)
            else:
                generated_figures.savefig(save_file)
                plt.close(generated_figures)

        return ret_dict

    def test_epoch_end(self, outputs):
        # metrics: dict of list, numpy
        _metrics = [o['metrics'] for o in outputs]
        metrics = {k: flattenList(gather(flattenList([_me[k] for _me in _metrics]))) for k in _metrics[0]}

        # [{key: [{...}, *#bs]}, *#batch]
        if self.trainer.global_rank == 0:
            print('Averaged Matching time over 1500 pairs: {:.2f} ms'.format(self.total_ms / 1500))
            if self.dump_dir is not None:
                csv_path = os.path.join(self.dump_dir, 'metrics.csv')
                Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
            else:
                csv_path = None
            val_metrics_4tb = aggregate_metrics_save(metrics, self.config.TRAINER.EPI_ERR_THR, config=self.config, csv_path=csv_path)
            logger.info('\n' + pprint.pformat(val_metrics_4tb))
