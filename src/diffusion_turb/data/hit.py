from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import torch
from einops import rearrange
from torch.utils.data import DataLoader, TensorDataset

from diffusion_turb.config.experiment import DataConfig

PI = math.pi
TOTAL_TIME = 30
DT = 2.5e-3
K = 20


def _series_path(root: str | Path, split: str, index: int, data_res: int) -> Path:
    stem = f"{split}{index} 2D HIT n={data_res} T={TOTAL_TIME} dt={DT:.4f} K={K} data.h5"
    return Path(root) / f"{split} data" / stem


def _load_split(root: str | Path, split: str, count: int, cfg: DataConfig) -> torch.Tensor:
    data = np.zeros((count, cfg.use_data, cfg.data_res, cfg.data_res, cfg.channels), dtype=np.float64)
    for idx in range(count):
        path = _series_path(root, split, idx + 1, cfg.data_res)
        with h5py.File(path, "r") as handle:
            data[idx] = handle["w"][cfg.start : cfg.start + cfg.use_data]
    tensor = torch.from_numpy(data)
    return tensor.transpose(2, 3).transpose(2, 4)


def load_forecasting_splits(root: str | Path, cfg: DataConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train = _load_split(root, "Training", cfg.train_count, cfg)
    val = _load_split(root, "Validation", cfg.val_count, cfg)
    test = _load_split(root, "Test", cfg.test_count, cfg)

    training_rms = torch.std(train[:, 0, :, :, :], dim=(2, 3), correction=0)
    scaling = torch.mean(training_rms[:, 0])

    train = train / scaling
    val = val / scaling
    test = test / scaling
    return train, val, test, scaling


def make_forecasting_loader(data: torch.Tensor, cfg: DataConfig, batch_size: int, shuffle: bool) -> DataLoader:
    input_field = rearrange(data[:, : cfg.use_data - cfg.lead_time, :, :, :], "s t c h w -> (t s) c h w").to(torch.float32)
    target = rearrange(data[:, cfg.lead_time :, :, :, :], "s t c h w -> (t s) c h w").to(torch.float32)
    dataset = TensorDataset(input_field, target)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=cfg.num_workers)
