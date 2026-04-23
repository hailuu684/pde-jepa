# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for Physics-Informed V-JEPA (PDE)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import numpy as np
import scipy.io
import h5py
from logging import getLogger

import torch
from torch.utils.data import Dataset, DataLoader

# If you use Meta's custom dataloader wrappers, you can import them here.
# Otherwise, we use standard PyTorch DataLoaders.
# from src.datasets.utils.dataloader import NondeterministicDataLoader

logger = getLogger()


def init_data_pde(args, rank, world_size, collator, transform):
    """
    Adapter to initialize the PDEDataset within the V-JEPA training loop.
    """
    cfgs_data = args.get("data")
    dataset_paths = cfgs_data.get("datasets", [])
    batch_size = cfgs_data.get("batch_size")
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    num_workers = cfgs_data.get("num_workers", 1)
    pin_mem = cfgs_data.get("pin_mem", False)
    
    # Navier-Stokes specifics
    mat_file = dataset_paths[0]  # Path to your .mat file
    t_in = dataset_fpcs[0]       # Usually 30 for your NS dataset

    dataset, loader, sampler = make_pdedataset(
        mat_file_path=mat_file,
        batch_size=batch_size,
        t_in=t_in,
        num_clips=1,             # Standard for V-JEPA pretraining
        transform=transform,
        rank=rank,
        world_size=world_size,
        collator=collator,       # V-JEPA generates the masks here! 
        num_workers=num_workers,
        pin_mem=pin_mem,
        training=True,
        train_split=0.9          # Use more data for pretraining
    )
    
    return loader, sampler

    
# ==========================================
# 1. ROBUST FILE LOADER
# ==========================================
def load_mat_file(file_path):
    """Safely loads both standard and massive v7.3 HDF5 MATLAB files."""
    try:
        logger.info(f"Loading standard .mat file: {os.path.basename(file_path)}")
        data = scipy.io.loadmat(file_path)
        return {k: v for k, v in data.items() if not k.startswith('__')}
    except NotImplementedError:
        logger.info(f"Large v7.3 file detected. Utilizing h5py for {os.path.basename(file_path)}...")
        data = {}
        with h5py.File(file_path, 'r') as f:
            for k in f.keys():
                # Transpose HDF5 arrays to match standard (N, X, Y, T) format
                data[k] = np.array(f[k]).T
        return data

# ==========================================
# 2. V-JEPA COMPATIBLE PDE DATASET
# ==========================================
class PDEDataset(Dataset):
    """PDE Spatiotemporal dataset adapted to mimic V-JEPA VideoDataset."""

    def __init__(
        self,
        mat_file_path,
        t_in=10,
        num_clips=1,
        transform=None,
        shared_transform=None,
        train=True,
        train_split=0.8
    ):
        self.t_in = t_in
        self.num_clips = num_clips
        self.transform = transform
        self.shared_transform = shared_transform
        
        # 1. Load Data
        data = load_mat_file(mat_file_path)
        tensor_key = 'u' if 'u' in data else list(data.keys())[0]
        u_data = data[tensor_key].astype(np.float32)
        
        total_samples = u_data.shape[0]
        num_train = int(total_samples * train_split)
        
        # 2. Apply Train/Test Split
        if train:
            u_data = u_data[:num_train]
        else:
            u_data = u_data[num_train:]
            
        logger.info(f"Initialized PDEDataset (Train={train}) | Samples: {u_data.shape[0]}")
        
        # 3. Permute to PyTorch/Decord intermediate formats
        # Raw is [N, X, Y, T]. V-JEPA SharedTransforms often expect [T, H, W, C]
        self.u_tensor = u_data.transpose((0, 3, 1, 2))  # [N, T, X, Y]

    def __len__(self):
        return self.u_tensor.shape[0]

    def __getitem__(self, index):
        # Extract the sequence: [T, X, Y]
        # We slice it to t_in. For V-JEPA pretraining, the target is the context itself!
        clip_numpy = self.u_tensor[index, :self.t_in, :, :]
        
        # Add a dummy Channel dimension to mimic Grayscale Video [T, H, W, 1]
        clip_numpy = np.expand_dims(clip_numpy, axis=-1)
        
        # Repeat the 1 channel 3 times to mimic RGB [T, H, W, 3]
        clip_numpy = np.repeat(clip_numpy, 3, axis=-1)

        # 1. Apply Shared Transform (if any)
        if self.shared_transform is not None:
            clip_numpy = self.shared_transform(clip_numpy)
            
        # V-JEPA expects a LIST of clips (for multi-crop augmentations)
        # Usually num_clips = 1 for standard JEPA pre-training
        buffer = [clip_numpy for _ in range(self.num_clips)]
        
        # 2. Apply Standard Transform (Convert to Tensor, Normalize, etc.)
        if self.transform is not None:
            buffer = [self.transform(clip) for clip in buffer]
        else:
            # Fallback if no transform is supplied: convert to standard PyTorch [1, T, X, Y]
            buffer = [torch.from_numpy(clip).permute(3, 0, 1, 2) for clip in buffer]
            
        # Dummy label (0) since Self-Supervised Learning ignores labels
        label = 0
        clip_indices = [np.arange(self.t_in) for _ in range(self.num_clips)]

        # Must exactly match the return signature V-JEPA's MaskCollator expects!
        return buffer, label, clip_indices

# ==========================================
# 3. V-JEPA DATALOADER GENERATOR
# ==========================================
def make_pdedataset(
    mat_file_path,
    batch_size,
    t_in=10,
    num_clips=1,
    transform=None,
    shared_transform=None,
    rank=0,
    world_size=1,
    collator=None,
    drop_last=True,
    num_workers=10,
    pin_mem=True,
    persistent_workers=True,
    deterministic=True,
    training=True,           # Dictates Train vs Test split
    train_split=0.8
):
    dataset = PDEDataset(
        mat_file_path=mat_file_path,
        t_in=t_in,
        num_clips=num_clips,
        transform=transform,
        shared_transform=shared_transform,
        train=training,
        train_split=train_split
    )

    logger.info("PDEDataset created")
    
    # Setup Distributed Sampler
    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True
    )

    # Initialize DataLoader
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator,    # CRITICAL: This is where V-JEPA generates the masks!
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0) and persistent_workers,
    )
    
    logger.info("PDEDataset unsupervised data loader created")

    return dataset, data_loader, dist_sampler