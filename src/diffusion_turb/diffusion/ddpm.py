from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)
PI = math.pi


class BetaSchedule:
    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> None:
        self.timesteps = timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

    def cosine_beta_schedule(self, s: float = 0.008) -> torch.Tensor:
        steps = self.timesteps + 1
        t = torch.linspace(0, self.timesteps, steps)
        f = torch.cos((t / self.timesteps + s) / (1 + s) * PI * 0.5) ** 2
        alpha_bar = f / f[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        return torch.clip(betas, self.beta_start, 0.9999)


class Diffusion(BetaSchedule):
    def __init__(self, img_size: int, timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02, device: str = "cuda") -> None:
        super().__init__(timesteps=timesteps, beta_start=beta_start, beta_end=beta_end)
        self.img_size = img_size
        self.device = device

        self.betas = self.cosine_beta_schedule().to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.alpha_bar_prev = F.pad(self.alpha_bar[:-1], (1, 0), value=1.0)
        self.beta_tilde = (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar) * self.betas

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha_bar_t = torch.sqrt(self.alpha_bar[t][:, None, None, None])
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - self.alpha_bar[t][:, None, None, None])
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise, noise

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(low=0, high=self.timesteps, size=(batch_size,))


class ConditionalDiffusion(Diffusion):
    def __init__(
        self,
        img_size: int,
        timesteps: int,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        sampling_timesteps: int | None = None,
        ddim_eta: float = 0.0,
        device: str = "cuda",
    ) -> None:
        super().__init__(img_size=img_size, timesteps=timesteps, beta_start=beta_start, beta_end=beta_end, device=device)
        self.sampling_timesteps = self.timesteps if sampling_timesteps is None else sampling_timesteps
        self.ddim_eta = ddim_eta

    @torch.inference_mode()
    def p_sample(
        self,
        model: torch.nn.Module,
        x_t: torch.Tensor,
        t_index: int,
        n: int,
        sample_mode: str,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        t = (torch.ones(n, device=self.device) * t_index).long()
        predicted_noise = model(x_t, t, condition)

        betas = self.betas[t][:, None, None, None]
        alphas = self.alphas[t][:, None, None, None]
        alpha_bar = self.alpha_bar[t][:, None, None, None]
        one_minus_alpha_bar = 1.0 - alpha_bar
        alpha_bar_prev = self.alpha_bar_prev[t][:, None, None, None]
        beta_tildes = self.beta_tilde[t][:, None, None, None]

        x0_pred = 1 / torch.sqrt(alpha_bar) * (x_t - torch.sqrt(one_minus_alpha_bar) * predicted_noise)
        x0_pred -= torch.mean(x0_pred, dim=(2, 3), keepdim=True)

        if sample_mode == "xt_x0":
            mean_coeff1 = 1 / one_minus_alpha_bar * torch.sqrt(alphas) * (1 - alpha_bar_prev)
            mean_coeff2 = 1 / one_minus_alpha_bar * torch.sqrt(alpha_bar_prev) * betas
            mean = mean_coeff1 * x_t + mean_coeff2 * x0_pred
        elif sample_mode == "x0_eps":
            noise_coeff = (1.0 - alpha_bar_prev) * torch.sqrt(alphas / one_minus_alpha_bar)
            mean = torch.sqrt(alpha_bar_prev) * x0_pred + noise_coeff * predicted_noise
        elif sample_mode == "xt_eps":
            mean = 1 / torch.sqrt(alphas) * (x_t - betas / torch.sqrt(one_minus_alpha_bar) * predicted_noise)
        else:
            raise NotImplementedError(f"Unsupported sample mode: {sample_mode}")

        if t_index > 0:
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(beta_tildes) * noise

        mean -= torch.mean(mean, dim=(2, 3), keepdim=True)
        return mean

    @torch.inference_mode()
    def p_sample_loop(
        self,
        model: torch.nn.Module,
        x_t: torch.Tensor,
        t_index: int,
        sample_mode: str,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        n = x_t.shape[0]
        LOGGER.info("Sampling %s images with %s from t=%s", n, sample_mode, t_index)
        x = x_t.clone()
        trajectory = [x]
        for i in reversed(range(t_index)):
            x = self.p_sample(model, x, i, n, sample_mode, condition)
            trajectory.append(x)
        return torch.cat(trajectory, dim=1)
