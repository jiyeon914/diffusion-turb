from __future__ import annotations

import math

import numpy as np
import torch

PI = math.pi


def correlation_and_mse(target: torch.Tensor, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    target_mean = torch.mean(target, dim=(2, 3), keepdims=True)
    pred_mean = torch.mean(prediction, dim=(2, 3), keepdims=True)

    target_fluc = target - target_mean
    pred_fluc = prediction - pred_mean

    target_rms = torch.std(target_fluc, dim=(2, 3), correction=0)
    pred_rms = torch.std(pred_fluc, dim=(2, 3), correction=0)

    corr_coeff = torch.mean(target_fluc * pred_fluc, dim=(2, 3)) / (target_rms * pred_rms)
    mse = torch.mean((prediction - target) ** 2, dim=(2, 3))
    return corr_coeff, mse


def build_wavenumbers(data_res: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    domain_length = 2 * PI
    kx = [(2 * PI / domain_length) * px for px in range(data_res // 2 + 1)]
    ky = [(2 * PI / domain_length) * py if py < data_res / 2 else (2 * PI / domain_length) * py - data_res for py in range(data_res)]
    kx_tensor = torch.unsqueeze(torch.DoubleTensor(kx), dim=0)
    ky_tensor = torch.unsqueeze(torch.DoubleTensor(ky), dim=-1)
    k_mag = kx_tensor**2 + ky_tensor**2
    k_round = torch.round(torch.sqrt(k_mag)).to(torch.int16)
    k_index, k_count = torch.unique(k_round, return_counts=True)
    return k_round, k_index, k_count


def enstrophy_spectrum_average(target: torch.Tensor, prediction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, height, width = target.shape
    k_round, k_index, _ = build_wavenumbers(width)

    targetk = torch.fft.rfft2(target, dim=(2, 3), norm="forward")
    predk = torch.fft.rfft2(prediction, dim=(2, 3), norm="forward")

    target_ens_2d = PI * torch.reshape(k_round, [1, 1, height, width // 2 + 1]) * torch.abs(targetk) ** 2
    pred_ens_2d = PI * torch.reshape(k_round, [1, 1, height, width // 2 + 1]) * torch.abs(predk) ** 2

    target_ens_spectrum = torch.zeros([target.shape[0], target.shape[1], int(torch.max(k_round)) + 1], dtype=torch.float64)
    pred_ens_spectrum = torch.zeros_like(target_ens_spectrum)
    for idx in k_index:
        target_ens_spectrum[:, :, idx] = torch.sum(target_ens_2d[:, :, k_round == idx], dim=-1)
        pred_ens_spectrum[:, :, idx] = torch.sum(pred_ens_2d[:, :, k_round == idx], dim=-1)

    return k_index, torch.mean(target_ens_spectrum, dim=0), torch.mean(pred_ens_spectrum, dim=0)


def two_point_corr(var: np.ndarray) -> np.ndarray:
    samples, timesteps, height, width = var.shape
    fluc = var - np.mean(var, axis=(-2, -1), keepdims=True)
    rx = np.zeros((samples, timesteps, width))
    ry = np.zeros((samples, timesteps, height))
    for sample in range(samples):
        for time_index in range(timesteps):
            for i in range(width):
                rx[sample, time_index, i] = np.mean(fluc[sample, time_index] * np.roll(fluc[sample, time_index], -i, axis=-1)) / np.std(
                    fluc[sample, time_index]
                ) ** 2
            for j in range(height):
                ry[sample, time_index, j] = np.mean(fluc[sample, time_index] * np.roll(fluc[sample, time_index], -j, axis=-2)) / np.std(
                    fluc[sample, time_index]
                ) ** 2
    return 0.5 * (rx + ry)
