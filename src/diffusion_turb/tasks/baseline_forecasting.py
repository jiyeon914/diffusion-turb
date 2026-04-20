from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn, optim

from diffusion_turb.config.experiment import ExperimentConfig
from diffusion_turb.data.hit import K, DT, load_forecasting_splits, make_forecasting_loader
from diffusion_turb.diffusion.ddpm import ConditionalDiffusion
from diffusion_turb.eval.forecasting import correlation_and_mse, enstrophy_spectrum_average
from diffusion_turb.models.unet import UNet
from diffusion_turb.utils.io import append_csv_row, ensure_dir

LOGGER = logging.getLogger(__name__)


def resolve_device(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        LOGGER.warning("CUDA requested but unavailable; falling back to cpu.")
        return "cpu"
    return requested


def build_model(cfg: ExperimentConfig, device: str) -> UNet:
    return UNet(
        dim=cfg.model.dim,
        channels=cfg.model.channels,
        dim_mults=cfg.model.dim_mults,
        self_condition=cfg.model.self_condition,
        time_conditioning=cfg.model.time_conditioning,
    ).to(device)


def build_diffusion(cfg: ExperimentConfig, device: str) -> ConditionalDiffusion:
    return ConditionalDiffusion(
        img_size=cfg.data.data_res,
        timesteps=cfg.diffusion.time_steps,
        beta_start=cfg.diffusion.beta_start,
        beta_end=cfg.diffusion.beta_end,
        sampling_timesteps=cfg.diffusion.sampling_timesteps,
        ddim_eta=cfg.diffusion.ddim_eta,
        device=device,
    )


def _experiment_dir(cfg: ExperimentConfig) -> Path:
    return ensure_dir(Path(cfg.paths.output_dir) / cfg.name)


def _checkpoint_dir(cfg: ExperimentConfig) -> Path:
    return ensure_dir(_experiment_dir(cfg) / "checkpoints")


def _checkpoint_path(cfg: ExperimentConfig, epoch: int) -> Path:
    return _checkpoint_dir(cfg) / f"epoch-{epoch:04d}.pt"


def train_baseline(cfg: ExperimentConfig, device: str) -> None:
    device = resolve_device(device)
    output_dir = _experiment_dir(cfg)
    train_data, _, test_data, scaling = load_forecasting_splits(cfg.paths.data_dir, cfg.data)
    train_loader = make_forecasting_loader(train_data, cfg.data, cfg.train.batch_size, shuffle=True)

    model = build_model(cfg, device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.train.lr)
    loss_fn = nn.HuberLoss(reduction="none")
    diffusion = build_diffusion(cfg, device)

    metrics_path = output_dir / "training_metrics.csv"
    metadata_path = output_dir / "run_metadata.txt"
    metadata_path.write_text(
        "\n".join(
            [
                f"name={cfg.name}",
                f"device={device}",
                f"data_dir={cfg.paths.data_dir}",
                f"legacy_sources={','.join(cfg.legacy_sources)}",
                f"scaling={float(scaling):.12f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        last_loss = None
        for step, (cond_input, target) in enumerate(train_loader, start=1):
            cond_input = cond_input.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            t = diffusion.sample_timesteps(target.shape[0]).to(device)
            x_t, noise = diffusion.q_sample(target, t)
            predicted_noise = model(x_t, t, cond_input)
            loss = loss_fn(noise, predicted_noise)
            loss = torch.sum(torch.mean(loss, dim=(2, 3)))
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())

            if step == 1 or step % 200 == 0:
                LOGGER.info("epoch=%s step=%s loss=%.10f", epoch, step, last_loss)

        append_csv_row(metrics_path, ["epoch", "loss"], [epoch, last_loss])
        LOGGER.info("epoch=%s complete loss=%.10f", epoch, last_loss)

        if epoch % cfg.train.checkpoint_every == 0 or epoch == cfg.train.epochs:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config_name": cfg.name,
            }
            torch.save(checkpoint, _checkpoint_path(cfg, epoch))

            preview = sample_test_sequence(cfg, model, test_data[-1:, :, :, :, :], device)
            torch.save(preview, output_dir / f"preview_epoch_{epoch:04d}.pt")


def sample_test_sequence(cfg: ExperimentConfig, model: UNet, test_subset: torch.Tensor, device: str) -> torch.Tensor:
    device = resolve_device(device)
    diffusion = build_diffusion(cfg, device)
    batch_size = cfg.data.seq_length + 1
    test_loader = make_forecasting_loader(test_subset, cfg.data, batch_size=batch_size, shuffle=False)
    predictions = []
    for cond_input, _ in test_loader:
        cond_input = cond_input.to(device)
        x_t = torch.randn_like(cond_input)
        prediction = diffusion.p_sample_loop(
            model=model,
            x_t=x_t,
            t_index=cfg.diffusion.time_steps,
            sample_mode=cfg.diffusion.sample_mode,
            condition=cond_input,
        )[:, -1:, :, :]
        predictions.append(prediction.detach().cpu().to(torch.float64))
    return torch.cat(predictions, dim=0)


def test_baseline(cfg: ExperimentConfig, device: str) -> dict[str, float]:
    device = resolve_device(device)
    _, _, test_data, _ = load_forecasting_splits(cfg.paths.data_dir, cfg.data)
    batch_size = cfg.test.batch_size or cfg.data.test_count
    if batch_size != cfg.data.test_count:
        raise ValueError("Baseline test path expects test.batch_size to equal data.test_count for timestep-aligned reconstruction.")
    test_loader = make_forecasting_loader(test_data, cfg.data, batch_size=batch_size, shuffle=False)

    model = build_model(cfg, device)
    checkpoint = torch.load(_checkpoint_path(cfg, cfg.test.checkpoint_epoch), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    diffusion = build_diffusion(cfg, device)
    sample_mode = cfg.diffusion.sample_mode
    seq_length = cfg.data.seq_length + 1
    num_test = test_data.shape[0]
    prediction = torch.zeros((num_test, seq_length, cfg.data.data_res, cfg.data.data_res), dtype=torch.float64)

    for index, (cond_input, _) in enumerate(test_loader):
        cond_input = cond_input.to(device)
        x_t = torch.randn_like(cond_input)
        pred_field = diffusion.p_sample_loop(model, x_t, cfg.diffusion.time_steps, sample_mode, cond_input)[:, -1:, :, :]
        prediction[:, index : index + 1, :, :] = pred_field.detach().cpu().to(torch.float64)
        LOGGER.info("test batch=%s complete", index + 1)

    target = test_data[:, cfg.data.lead_time :, 0, :, :]
    corr_coeff, mse = correlation_and_mse(target, prediction)
    corr_avg = torch.mean(corr_coeff, dim=0)
    mse_avg = torch.mean(mse, dim=0)

    _, target_spectrum, pred_spectrum = enstrophy_spectrum_average(target, prediction)

    output_dir = _experiment_dir(cfg)
    torch.save(
        {
            "prediction": prediction,
            "target": target,
            "corr_coeff": corr_coeff,
            "mse": mse,
            "corr_avg": corr_avg,
            "mse_avg": mse_avg,
            "target_enstrophy_spectrum_avg": target_spectrum,
            "pred_enstrophy_spectrum_avg": pred_spectrum,
            "time_values": [DT * K * (q + cfg.data.start + cfg.data.lead_time) for q in range(seq_length)],
        },
        output_dir / f"test_epoch_{cfg.test.checkpoint_epoch:04d}.pt",
    )

    summary = {
        "corr_t0": float(corr_avg[0].item()),
        "mse_t0": float(mse_avg[0].item()),
        "corr_mean": float(torch.mean(corr_avg).item()),
        "mse_mean": float(torch.mean(mse_avg).item()),
    }
    summary_path = output_dir / f"test_summary_epoch_{cfg.test.checkpoint_epoch:04d}.txt"
    summary_path.write_text("\n".join(f"{key}={value:.10f}" for key, value in summary.items()) + "\n", encoding="utf-8")
    return summary
