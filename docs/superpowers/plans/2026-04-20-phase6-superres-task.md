# Phase 6 — Superres Task

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the superres task family (legacy `20250306 superres` and `20250321 nt{20,40,80} superres pred one-step`) into the refactor as a new task module `tasks/superres_forecasting.py`, with `recursive` and `one_step` inference modes and a new `configs/superres/` family.

**Architecture:** Shallow split. `tasks/superres_forecasting.py` imports `resolve_device`, `build_model`, `build_diffusion`, and the run-directory helpers from `tasks/baseline_forecasting.py`. A new `data/hit_superres.py` handles coarse / upsample / spectral-cutoff conditioning using `data/spectral_ops.py` primitives from Phase 4. Inference mode (`recursive` vs `one_step`) is selected by `TestConfig.inference_mode`. No `tasks/_common.py` yet — promotion happens only when a third task arrives.

**Tech Stack:** Python 3.11, PyTorch 2.8, `h5py`, `einops`, pytest.

**Spec references:** Decision **D7** and the Phase 6 section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

**Prerequisite:** Phase 3 merged. Phase 4 strongly recommended (this phase depends on `data/spectral_ops.py`). If Phase 4 has not merged yet, either wait or include a subset of `spectral_ops.py` scoped to `coarse_graining` + `upsample_spatial_dims` in this branch — prefer waiting.

---

## Preflight

- [ ] **Step 0: Branch from main (after Phase 3, ideally Phase 4, is merged)**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/6-superres-task
```

Sanity-check `src/diffusion_turb/data/spectral_ops.py` exists; if missing, go implement Phase 4 first.

---

## Task 1: `TestConfig.inference_mode` field

**Files:**
- Modify: `src/diffusion_turb/config/experiment.py`
- Modify: `tests/test_config_loading.py`

- [ ] **Step 1.1: Write failing test**

Append to `tests/test_config_loading.py`:

```python
from diffusion_turb.config.experiment import TestConfig


def test_test_config_default_inference_mode():
    cfg = TestConfig()
    assert cfg.inference_mode == "default"


def test_test_config_inference_mode_values():
    for mode in ("default", "recursive", "one_step"):
        cfg = TestConfig(inference_mode=mode)
        assert cfg.inference_mode == mode


import pytest

def test_test_config_rejects_unknown_inference_mode():
    with pytest.raises(ValueError):
        TestConfig(inference_mode="teleport")
```

- [ ] **Step 1.2: Run tests, see them fail**

```bash
pytest tests/test_config_loading.py::test_test_config_default_inference_mode -v
```

Expected: `AttributeError`.

- [ ] **Step 1.3: Add the field and validation**

In `src/diffusion_turb/config/experiment.py`, replace `TestConfig` with:

```python
_VALID_INFERENCE_MODES = ("default", "recursive", "one_step")


@dataclass(slots=True)
class TestConfig:
    checkpoint_epoch: int = 100
    batch_size: int | None = None
    inference_mode: str = "default"

    def __post_init__(self) -> None:
        if self.inference_mode not in _VALID_INFERENCE_MODES:
            raise ValueError(
                f"inference_mode={self.inference_mode!r} not in {_VALID_INFERENCE_MODES}"
            )
```

- [ ] **Step 1.4: Run, see tests pass**

```bash
pytest tests/test_config_loading.py -v
```

Expected: all pass.

- [ ] **Step 1.5: Commit**

```bash
git add src/diffusion_turb/config/experiment.py tests/test_config_loading.py
git commit -m "Add TestConfig.inference_mode with validation"
```

---

## Task 2: `data/hit_superres.py` loader

**Files:**
- Create: `src/diffusion_turb/data/hit_superres.py`
- Create: `tests/test_hit_superres.py`

Legacy (`20250306 superres/data_loader.py`) exposes `read_data_coarse` (apply `coarse_graining` to raw field), `read_data_increase` (coarse + upsample so the conditioning has the target's resolution), and `read_data_wave` (spectral cutoff variant). All return `(train, val, test, scaling1, scaling2)`. The refactor wraps these under one `load_superres_splits` that branches on `cfg.data.superres_mode`.

- [ ] **Step 2.1: Write failing tests**

Create `tests/test_hit_superres.py`:

```python
from pathlib import Path

import pytest
import torch

from diffusion_turb.config.experiment import DataConfig
from diffusion_turb.data.hit_superres import load_superres_splits
from tests.fixtures.mini_hit import write_mini_dataset


@pytest.fixture
def mini_root(tmp_path) -> Path:
    root = tmp_path / "hit"
    write_mini_dataset(root, data_res=8, samples_per_split={"Training": 2, "Validation": 1, "Test": 2})
    return root


def _cfg(**kw) -> DataConfig:
    params = dict(
        data_res=8,
        seq_length=2,
        lead_time=1,
        start=0,
        train_count=2,
        val_count=1,
        test_count=2,
        channels=1,
        num_workers=0,
    )
    params.update(kw)
    return DataConfig(**params)


def test_superres_coarse_returns_paired_cond_and_target(mini_root):
    cfg = _cfg(superres_mode="coarse", scale=2)
    train_cond, train_target, _, _, _, _, scaling1, scaling2 = load_superres_splits(mini_root, cfg)
    # target retains full resolution, cond is downsampled.
    assert train_target.shape[-2:] == (8, 8)
    assert train_cond.shape[-2:] == (4, 4)
    assert scaling1.ndim == 0 and scaling2.ndim == 0


def test_superres_upsample_matches_target_resolution(mini_root):
    cfg = _cfg(superres_mode="upsample", scale=2)
    train_cond, train_target, _, _, _, _, _, _ = load_superres_splits(mini_root, cfg)
    assert train_cond.shape == train_target.shape


def test_superres_spectral_cutoff_zeros_high_modes(mini_root):
    cfg = _cfg(superres_mode="spectral_cutoff", cutoff_k=2)
    train_cond, _, _, _, _, _, _, _ = load_superres_splits(mini_root, cfg)
    from diffusion_turb.data.spectral_ops import wavenumber_magnitudes
    h, w = train_cond.shape[-2:]
    k = wavenumber_magnitudes(h, w)
    fk = torch.fft.rfft2(train_cond, dim=(-2, -1), norm="forward")
    assert torch.allclose(torch.abs(fk[..., k > 2]), torch.zeros_like(torch.abs(fk[..., k > 2])), atol=1e-10)


def test_superres_requires_mode(mini_root):
    cfg = _cfg(superres_mode=None)
    with pytest.raises(ValueError):
        load_superres_splits(mini_root, cfg)
```

- [ ] **Step 2.2: Run, see tests fail**

```bash
pytest tests/test_hit_superres.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 2.3: Implement `hit_superres.py`**

Create `src/diffusion_turb/data/hit_superres.py`:

```python
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from einops import rearrange

from diffusion_turb.config.experiment import DataConfig
from diffusion_turb.data.hit import _read_raw_split
from diffusion_turb.data.hit_filtered import normalize_by_training_rms
from diffusion_turb.data.spectral_ops import (
    coarse_graining,
    spectral_cut_off,
    upsample_spatial_dims,
)


def _condition_from_target(target: torch.Tensor, cfg: DataConfig) -> torch.Tensor:
    mode = cfg.superres_mode
    if mode is None:
        raise ValueError("superres_mode is required for superres loading")
    if mode == "coarse":
        if cfg.scale is None:
            raise ValueError("superres_mode='coarse' requires scale")
        return coarse_graining(target, scale=cfg.scale)
    if mode == "upsample":
        if cfg.scale is None:
            raise ValueError("superres_mode='upsample' requires scale")
        coarse_h = 2 * cfg.scale
        if coarse_h >= target.shape[-1]:
            return coarse_graining(target, scale=cfg.scale)
        ratio = target.shape[-1] // coarse_h
        coarse = coarse_graining(target, scale=cfg.scale)
        return upsample_spatial_dims(coarse, ratio=ratio)
    if mode == "spectral_cutoff":
        if cfg.cutoff_k is None:
            raise ValueError("superres_mode='spectral_cutoff' requires cutoff_k")
        return spectral_cut_off(target, cutoff_k=cfg.cutoff_k)
    raise ValueError(f"Unsupported superres_mode: {mode!r}")


def load_superres_splits(
    root: Path | str, cfg: DataConfig
) -> tuple[
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """Load superres splits.

    Returns a flat tuple ``(train_cond, train_target, val_cond, val_target,
    test_cond, test_target, scaling1, scaling2)``. Target retains full
    resolution (after normalization); conditioning is the coarse /
    upsampled-coarse / spectral-filtered version of the same field.
    """
    root = Path(root)
    if cfg.superres_mode is None:
        raise ValueError("superres_mode must be set for superres loading")
    train = _read_raw_split(root, "Training", cfg.train_count, cfg)
    val = _read_raw_split(root, "Validation", cfg.val_count, cfg)
    test = _read_raw_split(root, "Test", cfg.test_count, cfg)

    train, val, test, scaling1 = normalize_by_training_rms(train, val, test)
    # Conditioning is derived from the target after first normalization and
    # before a second normalization (legacy normalizes twice — once on raw,
    # once on filtered).
    train_cond = _condition_from_target(train, cfg)
    val_cond = _condition_from_target(val, cfg)
    test_cond = _condition_from_target(test, cfg)

    # Re-normalize the conditioning branch by its own training RMS so the
    # superres network sees zero-mean unit-variance input.
    train_cond, val_cond, test_cond, scaling2 = normalize_by_training_rms(train_cond, val_cond, test_cond)
    return train_cond, train, val_cond, val, test_cond, test, scaling1, scaling2


def make_superres_loader(
    cond: torch.Tensor,
    target: torch.Tensor,
    cfg: DataConfig,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Pair each (cond_t, target_t) across timesteps and yield a DataLoader.

    Unlike baseline forecasting, superres has no lead_time offset: each frame
    at t pairs with the *same* t. Legacy `get_batch_superres` used shape
    ``(s t, c, h, w)`` for both sides.
    """
    cond_flat = rearrange(cond[:, : cfg.use_data, :, :, :], "s t c h w -> (t s) c h w").to(torch.float32)
    target_flat = rearrange(target[:, : cfg.use_data, :, :, :], "s t c h w -> (t s) c h w").to(torch.float32)
    dataset = TensorDataset(cond_flat, target_flat)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=cfg.num_workers)
```

The code block above imports `normalize_by_training_rms` (no leading underscore) from `hit_filtered`. The Phase 4 implementation defined that helper as `_normalize_by_training_rms` (private). Rename it now so it becomes a supported cross-module symbol:

In `src/diffusion_turb/data/hit_filtered.py`:

1. Rename the function `_normalize_by_training_rms` to `normalize_by_training_rms`.
2. Update both callsites inside `load_fdns_splits` (currently `train, val, test, scaling1 = _normalize_by_training_rms(...)` and `train, val, test, scaling2 = _normalize_by_training_rms(...)`).
3. Update both callsites inside `load_scale_decomposition_splits` (same pattern).

Run `pytest tests/test_hit_filtered.py -v` after the rename to confirm no regression.

- [ ] **Step 2.4: Run superres loader tests**

```bash
pytest tests/test_hit_superres.py -v
```

Expected: 4 passed.

- [ ] **Step 2.5: Commit**

```bash
git add src/diffusion_turb/data/hit_superres.py src/diffusion_turb/data/hit_filtered.py tests/test_hit_superres.py
git commit -m "Add data/hit_superres.py with coarse/upsample/spectral-cutoff conditioning loaders"
```

---

## Task 3: `tasks/superres_forecasting.py` training loop

**Files:**
- Create: `src/diffusion_turb/tasks/superres_forecasting.py`

- [ ] **Step 3.1: Implement `train_superres`**

Create `src/diffusion_turb/tasks/superres_forecasting.py`:

```python
from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn, optim

from diffusion_turb.config.experiment import ExperimentConfig
from diffusion_turb.data.hit_superres import load_superres_splits, make_superres_loader
from diffusion_turb.diffusion.ddpm import ConditionalDiffusion
from diffusion_turb.eval.forecasting import correlation_and_mse, enstrophy_spectrum_average
from diffusion_turb.models.unet import UNet
from diffusion_turb.tasks.baseline_forecasting import (
    _checkpoint_dir,
    _checkpoint_path,
    _experiment_dir,
    build_diffusion,
    build_model,
    resolve_device,
)
from diffusion_turb.utils.io import append_csv_row

LOGGER = logging.getLogger(__name__)


def train_superres(cfg: ExperimentConfig, device: str) -> None:
    device = resolve_device(device)
    output_dir = _experiment_dir(cfg)
    train_cond, train_target, _, _, scaling1, scaling2 = load_superres_splits(
        cfg.paths.data_dir, cfg.data
    )
    train_loader = make_superres_loader(
        train_cond, train_target, cfg.data, cfg.train.batch_size, shuffle=True
    )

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
                f"superres_mode={cfg.data.superres_mode}",
                f"scaling1={float(scaling1):.12f}",
                f"scaling2={float(scaling2):.12f}",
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
```

- [ ] **Step 3.2: Implement `test_superres` with dispatch**

Append to `src/diffusion_turb/tasks/superres_forecasting.py`:

```python
def test_superres(cfg: ExperimentConfig, device: str) -> dict[str, float]:
    device = resolve_device(device)
    if cfg.test.inference_mode == "recursive":
        return _test_superres_recursive(cfg, device)
    if cfg.test.inference_mode == "one_step":
        return _test_superres_one_step(cfg, device)
    raise ValueError(
        f"superres requires test.inference_mode in (recursive, one_step); got {cfg.test.inference_mode!r}"
    )


def _load_model_for_test(cfg: ExperimentConfig, device: str) -> tuple[UNet, ConditionalDiffusion]:
    model = build_model(cfg, device)
    checkpoint = torch.load(_checkpoint_path(cfg, cfg.test.checkpoint_epoch), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    diffusion = build_diffusion(cfg, device)
    return model, diffusion


def _write_summary(cfg: ExperimentConfig, summary: dict[str, float], output_dir: Path) -> None:
    summary_path = output_dir / f"test_summary_epoch_{cfg.test.checkpoint_epoch:04d}.txt"
    summary_path.write_text(
        "\n".join(f"{key}={value:.10f}" for key, value in summary.items()) + "\n",
        encoding="utf-8",
    )


def _test_superres_one_step(cfg: ExperimentConfig, device: str) -> dict[str, float]:
    _, _, _, _, test_cond, test_target, _, _ = load_superres_splits(
        cfg.paths.data_dir, cfg.data
    )
    # Take (cond, target) pairs across all test samples and timesteps; predict each
    # timestep independently.
    batch_size = cfg.test.batch_size or cfg.data.test_count
    test_loader = make_superres_loader(test_cond, test_target, cfg.data, batch_size=batch_size, shuffle=False)

    model, diffusion = _load_model_for_test(cfg, device)
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for cond_input, target in test_loader:
        cond_input = cond_input.to(device)
        target = target.to(device)
        x_t = torch.randn_like(cond_input)
        pred = diffusion.p_sample_loop(
            model,
            x_t,
            t_index=cfg.diffusion.time_steps,
            sample_mode=cfg.diffusion.sample_mode,
            condition=cond_input,
        )[:, -1:, :, :]
        predictions.append(pred.detach().cpu().to(torch.float64))
        targets.append(target.detach().cpu().to(torch.float64))

    prediction = torch.cat(predictions, dim=0)
    target_tensor = torch.cat(targets, dim=0)

    corr_coeff, mse = correlation_and_mse(target_tensor, prediction)
    corr_avg = torch.mean(corr_coeff, dim=0)
    mse_avg = torch.mean(mse, dim=0)
    _, target_spec, pred_spec = enstrophy_spectrum_average(target_tensor, prediction)

    output_dir = _experiment_dir(cfg)
    torch.save(
        {
            "prediction": prediction,
            "target": target_tensor,
            "corr_coeff": corr_coeff,
            "mse": mse,
            "corr_avg": corr_avg,
            "mse_avg": mse_avg,
            "target_enstrophy_spectrum_avg": target_spec,
            "pred_enstrophy_spectrum_avg": pred_spec,
            "time_values": list(range(corr_avg.shape[0])),
            "inference_mode": "one_step",
        },
        output_dir / f"test_epoch_{cfg.test.checkpoint_epoch:04d}.pt",
    )

    summary = {
        "corr_t0": float(corr_avg[0].item()),
        "mse_t0": float(mse_avg[0].item()),
        "corr_mean": float(torch.mean(corr_avg).item()),
        "mse_mean": float(torch.mean(mse_avg).item()),
    }
    _write_summary(cfg, summary, output_dir)
    return summary


def _test_superres_recursive(cfg: ExperimentConfig, device: str) -> dict[str, float]:
    """Recursive inference: feed each predicted frame back as conditioning for the next step.

    The legacy recursive variant used `nt_recur` as the outer number of rollout
    steps. Here we infer the rollout length from the sequence dimension of the
    loaded target (len == cfg.data.use_data).

    Note: this first port approximates the legacy rollout. After Phase 6 lands,
    verify against the legacy recursive output on one small case and refine if
    the rollout or conditioning update order diverges.
    """
    _, _, _, _, test_cond, test_target, _, _ = load_superres_splits(
        cfg.paths.data_dir, cfg.data
    )

    model, diffusion = _load_model_for_test(cfg, device)
    num_test = test_cond.shape[0]
    seq_len = cfg.data.use_data
    data_res = cfg.data.data_res
    prediction = torch.zeros((num_test, seq_len, data_res, data_res), dtype=torch.float64)

    for sample_idx in range(num_test):
        current_cond = test_cond[sample_idx : sample_idx + 1, 0:1, :, :, :].to(device).to(torch.float32)
        for t_idx in range(seq_len):
            # Squeeze the extra time dim before sampling.
            cond_2d = current_cond.squeeze(1)  # (1, C, H, W)
            x_t = torch.randn_like(cond_2d)
            pred = diffusion.p_sample_loop(
                model,
                x_t,
                t_index=cfg.diffusion.time_steps,
                sample_mode=cfg.diffusion.sample_mode,
                condition=cond_2d,
            )[:, -1:, :, :]
            prediction[sample_idx, t_idx, :, :] = pred.detach().cpu().to(torch.float64)[0, 0]
            # Use the prediction as next-step conditioning.
            current_cond = pred.unsqueeze(1)

    target_tensor = test_target[:, :, 0, :, :]
    corr_coeff, mse = correlation_and_mse(target_tensor, prediction)
    corr_avg = torch.mean(corr_coeff, dim=0)
    mse_avg = torch.mean(mse, dim=0)
    _, target_spec, pred_spec = enstrophy_spectrum_average(target_tensor, prediction)

    output_dir = _experiment_dir(cfg)
    torch.save(
        {
            "prediction": prediction,
            "target": target_tensor,
            "corr_coeff": corr_coeff,
            "mse": mse,
            "corr_avg": corr_avg,
            "mse_avg": mse_avg,
            "target_enstrophy_spectrum_avg": target_spec,
            "pred_enstrophy_spectrum_avg": pred_spec,
            "time_values": list(range(seq_len)),
            "inference_mode": "recursive",
        },
        output_dir / f"test_epoch_{cfg.test.checkpoint_epoch:04d}.pt",
    )

    summary = {
        "corr_t0": float(corr_avg[0].item()),
        "mse_t0": float(mse_avg[0].item()),
        "corr_mean": float(torch.mean(corr_avg).item()),
        "mse_mean": float(torch.mean(mse_avg).item()),
    }
    _write_summary(cfg, summary, output_dir)
    return summary
```

- [ ] **Step 3.3: Smoke-level unit test (no real HDF5)**

Create `tests/test_superres_forecasting.py`:

```python
from diffusion_turb.tasks.superres_forecasting import (
    test_superres,
    train_superres,
)


def test_superres_module_imports():
    assert callable(train_superres)
    assert callable(test_superres)
```

- [ ] **Step 3.4: Run tests**

```bash
pytest tests/test_superres_forecasting.py -v
```

Expected: 1 passed.

- [ ] **Step 3.5: Commit**

```bash
git add src/diffusion_turb/tasks/superres_forecasting.py tests/test_superres_forecasting.py
git commit -m "Add tasks/superres_forecasting.py with recursive and one_step inference paths"
```

---

## Task 4: CLI entrypoints

**Files:**
- Create: `src/diffusion_turb/cli/train_superres.py`
- Create: `src/diffusion_turb/cli/test_superres.py`

- [ ] **Step 4.1: Write the train CLI**

Create `src/diffusion_turb/cli/train_superres.py`:

```python
from __future__ import annotations

import argparse
import logging

from diffusion_turb.config.experiment import load_experiment_config
from diffusion_turb.tasks.superres_forecasting import train_superres


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a diffusion-turb superres experiment.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    parser.add_argument("--device", default="cuda", help="Torch device string.")
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s: %(message)s",
        level=getattr(logging, args.log_level.upper()),
    )
    cfg = load_experiment_config(args.config)
    train_superres(cfg, device=args.device)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4.2: Write the test CLI**

Create `src/diffusion_turb/cli/test_superres.py`:

```python
from __future__ import annotations

import argparse
import logging

from diffusion_turb.config.experiment import load_experiment_config
from diffusion_turb.tasks.superres_forecasting import test_superres


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a diffusion-turb superres experiment.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    parser.add_argument("--device", default="cuda", help="Torch device string.")
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s: %(message)s",
        level=getattr(logging, args.log_level.upper()),
    )
    cfg = load_experiment_config(args.config)
    summary = test_superres(cfg, device=args.device)
    for key, value in summary.items():
        print(f"{key}={value:.10f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4.3: Smoke-import the CLIs**

```bash
python -c "import diffusion_turb.cli.train_superres; import diffusion_turb.cli.test_superres; print('ok')"
```

Expected: prints `ok`.

- [ ] **Step 4.4: Commit**

```bash
git add src/diffusion_turb/cli/train_superres.py src/diffusion_turb/cli/test_superres.py
git commit -m "Add cli.train_superres and cli.test_superres entrypoints"
```

---

## Task 5: `configs/superres/` family

**Files:**
- Create: `configs/superres/recursive_nt40.yaml`
- Create: `configs/superres/one_step_nt20.yaml`
- Create: `configs/smoke/superres_recursive_nt10.yaml`
- Create: `configs/smoke/superres_one_step_nt10.yaml`

- [ ] **Step 5.1: Write the recursive config**

Create `configs/superres/recursive_nt40.yaml`:

```yaml
name: superres_recursive_nt40
legacy_sources:
  - 20250306 superres
paths:
  data_dir: /data/jykim3994/00_Data/2D DHIT/resolution 128
  output_dir: /data/jykim3994/2.diffusion_refactor
data:
  data_res: 128
  seq_length: 100
  lead_time: 40
  start: 150
  train_count: 500
  val_count: 100
  test_count: 50
  channels: 1
  num_workers: 4
  superres_mode: upsample
  scale: 16
model:
  dim: 64
  channels: 1
  dim_mults: [1, 2, 4, 8]
  self_condition: true
  time_conditioning: shift
diffusion:
  time_steps: 500
  beta_start: 0.0001
  beta_end: 0.02
  sample_mode: xt_eps
train:
  epochs: 100
  batch_size: 32
  lr: 0.0001
  checkpoint_every: 25
test:
  checkpoint_epoch: 100
  batch_size: 50
  inference_mode: recursive
```

- [ ] **Step 5.2: Write the one-step config**

Create `configs/superres/one_step_nt20.yaml`:

```yaml
name: superres_one_step_nt20
legacy_sources:
  - 20250321 nt20 superres pred one-step
paths:
  data_dir: /data/jykim3994/00_Data/2D DHIT/resolution 128
  output_dir: /data/jykim3994/2.diffusion_refactor
data:
  data_res: 128
  seq_length: 100
  lead_time: 20
  start: 150
  train_count: 500
  val_count: 100
  test_count: 50
  channels: 1
  num_workers: 4
  superres_mode: upsample
  scale: 16
model:
  dim: 64
  channels: 1
  dim_mults: [1, 2, 4, 8]
  self_condition: true
  time_conditioning: shift
diffusion:
  time_steps: 500
  beta_start: 0.0001
  beta_end: 0.02
  sample_mode: xt_eps
train:
  epochs: 100
  batch_size: 32
  lr: 0.0001
  checkpoint_every: 25
test:
  checkpoint_epoch: 100
  batch_size: 50
  inference_mode: one_step
```

- [ ] **Step 5.3: Write smoke configs**

`configs/smoke/superres_recursive_nt10.yaml`: copy `recursive_nt40.yaml`, change `name: smoke_superres_recursive_nt10`, `lead_time: 4`, `train_count: 4`, `val_count: 1`, `test_count: 2`, `train.epochs: 1`, `test.batch_size: 2`, `train.checkpoint_every: 1`.

`configs/smoke/superres_one_step_nt10.yaml`: copy `one_step_nt20.yaml`, same reductions.

- [ ] **Step 5.4: Extend config loading tests**

Append to `tests/test_config_loading.py`:

```python
def test_load_superres_configs():
    for path, mode in (
        ("configs/superres/recursive_nt40.yaml", "recursive"),
        ("configs/superres/one_step_nt20.yaml", "one_step"),
    ):
        cfg = load_experiment_config(path)
        assert cfg.data.superres_mode == "upsample"
        assert cfg.test.inference_mode == mode
        assert cfg.model.time_conditioning == "shift"


def test_load_superres_smoke_configs():
    for path in (
        "configs/smoke/superres_recursive_nt10.yaml",
        "configs/smoke/superres_one_step_nt10.yaml",
    ):
        cfg = load_experiment_config(path)
        assert cfg.data.superres_mode == "upsample"
        assert cfg.data.train_count <= 8
```

- [ ] **Step 5.5: Run tests**

```bash
pytest tests/test_config_loading.py -v
```

Expected: pass.

- [ ] **Step 5.6: Commit**

```bash
git add configs/superres/ configs/smoke/superres_*.yaml tests/test_config_loading.py
git commit -m "Add configs/superres family and matching smoke configs"
```

---

## Task 6: Update `CLAUDE.md`

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 6.1: Add commands + architecture entries**

In `CLAUDE.md`, under `## Commands`:

```markdown
- Train a superres experiment: `python -m diffusion_turb.cli.train_superres --config configs/superres/<name>.yaml [--device cuda|cpu]`.
- Test a superres experiment: `python -m diffusion_turb.cli.test_superres --config configs/superres/<name>.yaml [--device cuda|cpu]`.
```

Under `## Architecture`, after the `tasks/baseline_forecasting.py` bullet, add:

```markdown
- `tasks/superres_forecasting.py` — superres task; imports run-dir helpers from
  `baseline_forecasting`. Dispatches `test_superres` on `cfg.test.inference_mode`
  between `recursive` and `one_step`.
- `data/hit_superres.py` — superres loader (`load_superres_splits`,
  `make_superres_loader`). Uses `data/spectral_ops.py` primitives.
```

Under `### Config families (`configs/`)`, add `superres/` to the active list.

- [ ] **Step 6.2: Commit**

```bash
git add CLAUDE.md
git commit -m "Document superres CLI, task module, and config family in CLAUDE.md"
```

---

## Task 7: Open PR

- [ ] **Step 7.1: Push + PR**

```bash
git push -u origin phase/6-superres-task
gh pr create --title "Phase 6: superres task with recursive and one-step inference" --body "$(cat <<'EOF'
## Summary
- Adds `data/hit_superres.py` and `tasks/superres_forecasting.py` (shallow task split per D7).
- Inference mode dispatch: `TestConfig.inference_mode` chooses `recursive` or `one_step`.
- New CLIs: `cli/train_superres.py`, `cli/test_superres.py`.
- New config family `configs/superres/` (`recursive_nt40`, `one_step_nt20`) plus smoke configs.

Implements decision **D7** and the Phase 6 section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

## Test plan
- [ ] `pytest -v` green, including new `tests/test_hit_superres.py` and `tests/test_superres_forecasting.py`.
- [ ] (GPU box) Smoke configs run end-to-end under both `recursive` and `one_step`.
- [ ] Baseline configs unchanged (no regression).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Acceptance criteria (summary)

- `pytest` green.
- `tasks/superres_forecasting.py` imports helpers from `baseline_forecasting` (shallow split).
- `data/hit_superres.py` handles `coarse`, `upsample`, `spectral_cutoff` superres modes.
- Two full superres configs and two smoke superres configs, all using `shift` time conditioning.
- CLIs for train and test.
- `CLAUDE.md` documents the task + CLI + configs.
- PR opened against `main`.
