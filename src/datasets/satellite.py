import os.path as osp
import numpy as np
import torch
import os
import torch.nn.functional as F
from torch.utils.data import Dataset
from loguru import logger

from src.utils.dataset import read_satellite_gray, read_megadepth_depth, read_satellite_color


class satelliteDataset(Dataset):
    def __init__(self,
                 root_dir,
                 npz_path,
                 mode='train',
                 min_overlap_score=0.4,
                 img_resize=None,
                 df=None,
                 img_padding=False,
                 depth_padding=False,
                 augment_fn=None,
                 fp16=False,
                 **kwargs):
        """
        Manage one scene(npz_path) of MegaDepth dataset.
        
        Args:
            root_dir (str): megadepth root directory that has `phoenix`.
            npz_path (str): {scene_id}.npz path. This contains image pair information of a scene.
            mode (str): options are ['train', 'val', 'test']
            min_overlap_score (float): how much a pair should have in common. In range of [0, 1]. Set to 0 when testing.
            img_resize (int, optional): the longer edge of resized images. None for no resize. 640 is recommended.
                                        This is useful during training with batches and testing with memory intensive algorithms.
            df (int, optional): image size division factor. NOTE: this will change the final image size after img_resize.
            img_padding (bool): If set to 'True', zero-pad the image to squared size. This is useful during training.
            depth_padding (bool): If set to 'True', zero-pad depthmap to (2000, 2000). This is useful during training.
            augment_fn (callable, optional): augments images with pre-defined visual effects.
        """
        super().__init__()
        npz_path = npz_path.rstrip('.npz')
        base = os.path.basename(npz_path)
        scene = base.split('_')[0]
        # mode = base.split('_')[1]
        npz_dir = os.path.dirname(npz_path)

        npz_path = os.path.join(npz_dir, f"{scene}.npz")

        self.root_dir = root_dir
        self.mode = mode
        self.scene_id = scene

        if mode == 'test':
            logger.warning("You are using `min_overlap_score`!=0 in test mode. Set to 0.")
        self.scene_info = dict(np.load(npz_path, allow_pickle=True))
        self.pair_infos = self.scene_info['pair_infos'].copy()

        del self.scene_info['pair_infos']
        self.pair_infos = [pair_info for pair_info in self.pair_infos]

        # parameters for image resizing, padding and depthmap padding
        if mode == 'train':
            assert img_resize is not None and img_padding and depth_padding
        self.img_resize = img_resize
        self.df = df
        self.img_padding = img_padding
        self.depth_max_size = 2000 if depth_padding else None  # the upperbound of depthmaps size in megadepth.

        # for training JOPA
        self.augment_fn = augment_fn if mode == 'train' else None
        self.coarse_scale = getattr(kwargs, 'coarse_scale', 0.125)
        
        self.fp16 = fp16
        
    def __len__(self):
        return len(self.pair_infos)

    def __getitem__(self, idx):
        (idx0, idx1), matching_score, rotate_angle = self.pair_infos[idx]

        # read grayscale image and mask. (1, h, w) and (h, w)
        img_name0 = osp.join(self.root_dir, self.scene_info['image_paths'][idx0])
        img_name1 = osp.join(self.root_dir, self.scene_info['image_paths'][idx1])
    
        # TODO: Support augmentation & handle seeds for each worker correctly.
        image0, mask0, scale0 = read_satellite_gray(
            img_name0, self.img_resize, self.df, None)
            # np.random.choice([self.augment_fn, None], p=[0.5, 0.5]))
        image1, mask1, scale1 = read_satellite_gray(
            img_name1, self.img_resize, self.df, None)
            # np.random.choice([self.augment_fn, None], p=[0.5, 0.5]))

        # read depth. shape: (h, w)
        if self.mode in ['train', 'val', 'test']:
            depth0 = read_megadepth_depth(
                osp.join(self.root_dir, self.scene_info['depth_paths'][idx0]), pad_to=None)
            depth1 = read_megadepth_depth(
                osp.join(self.root_dir, self.scene_info['depth_paths'][idx1]), pad_to=None)
        else:
            depth0 = depth1 = torch.tensor([])

        # read intrinsics of original size
        K_0 = torch.tensor(np.array(self.scene_info['intrinsics'][idx0], dtype=np.float32)).reshape(3, 3)
        K_1 = torch.tensor(np.array(self.scene_info['intrinsics'][idx1], dtype=np.float32)).reshape(3, 3)

        # read and compute relative poses
        T0 = np.array(self.scene_info['poses'][idx0], dtype=np.float64)
        T1 = np.array(self.scene_info['poses'][idx1], dtype=np.float64)
        T_0to1_np = np.matmul(T1, np.linalg.inv(T0))
        T_0to1 = torch.tensor(T_0to1_np, dtype=torch.float)[:4, :4]  # (4, 4)
        T_1to0 = T_0to1.inverse()

        if self.fp16:
            image0, image1, depth0, depth1, scale0, scale1 = map(lambda x: x.half(),
                                                                 [image0, image1, depth0, depth1, scale0, scale1])
        data = {
            'image0': image0,  # (1, h, w)
            'depth0': depth0,  # (h, w)
            'image1': image1,
            'depth1': depth1,
            'T_0to1': T_0to1,  # (4, 4)
            'T_1to0': T_1to0,
            'K0': K_0,  # (3, 3)
            'K1': K_1,
            'scale0': scale0,  # [scale_w, scale_h]
            'scale1': scale1,
            'dataset_name': 'satellite',
            'scene_id': self.scene_id,
            'pair_id': idx,
            'pair_names': (self.scene_info['image_paths'][idx0], self.scene_info['image_paths'][idx1]),
            'matching_score': matching_score,  # for filtering image pairs during training
            'rotate_angle': rotate_angle,  # clockwise
        }

        if self.mode == 'test':
            image0_color = read_satellite_color(img_name0, resize=self.img_resize, augment_fn=None)
            image1_color = read_satellite_color(img_name1, resize=self.img_resize, augment_fn=None)

        if self.mode == 'test':
            data.update({
                'image0_color': image0_color,  # (h, w, 3), BGR order
                'image1_color': image1_color,
            })

        # for JOPA training
        if mask0 is not None:  # img_padding is True
            if self.coarse_scale:
                [ts_mask_0, ts_mask_1] = F.interpolate(torch.stack([mask0, mask1], dim=0)[None].float(),
                                                        scale_factor=self.coarse_scale,
                                                        mode='nearest',
                                                        recompute_scale_factor=False)[0].bool()
            data.update({'mask0': ts_mask_0, 'mask1': ts_mask_1})

        return data
