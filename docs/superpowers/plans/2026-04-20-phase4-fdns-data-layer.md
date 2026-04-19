# Phase 4 — fDNS Data Layer (+ Scale Decomposition)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add filtered-DNS (fDNS) and scale-decomposition data modes to the refactor by introducing a shared primitive module `data/spectral_ops.py`, a new loader module `data/hit_filtered.py`, and the necessary `DataConfig` fields, and wire `baseline_forecasting` to dispatch on `data_mode`.

**Architecture:** `data/hit.py` stays the raw loader. `data/spectral_ops.py` hosts pure-function primitives (`spectral_cut_off`, `scale_decomposition`, `coarse_graining`, `upsample_spatial_dims`) usable by any loader, including Phase 6 superres. `data/hit_filtered.py` composes those primitives into fDNS and scale-decomposition loaders (each applies "RMS normalize → spectral op → RMS normalize" to return `(train, val, test, scaling1, scaling2)`). `baseline_forecasting` picks the loader based on `cfg.data.data_mode`.

**Tech Stack:** Python 3.11, PyTorch 2.8, `h5py`, `einops`, pytest. No new runtime deps.

**Spec references:** Decision **D6** and the "Phase 4" section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`. Also referenced by Phase 6 (shares `data/spectral_ops.py`).

**Prerequisite:** Phase 3 merged to `main`.

---

## Preflight

- [ ] **Step 0: Branch from main**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/4-fdns-data-layer
```

---

## Task 1: `data/spectral_ops.py` primitives

**Files:**
- Create: `src/diffusion_turb/data/spectral_ops.py`
- Create: `tests/test_spectral_ops.py`

The legacy `spectral_cut_off` relied on a module-level `k_round` wavenumber grid. The refactor computes it from the input shape on each call so the function is stateless and reusable.

- [ ] **Step 1.1: Write failing tests**

Create `tests/test_spectral_ops.py`:

```python
import math

import pytest
import torch

from diffusion_turb.data.spectral_ops import (
    coarse_graining,
    scale_decomposition,
    spectral_cut_off,
    upsample_spatial_dims,
)


def _sin_field(n: int, kx: int, ky: int) -> torch.Tensor:
    """Return a (1, 1, 1, n, n) field with a single wavenumber mode."""
    x = torch.linspace(0, 2 * math.pi, n + 1, dtype=torch.float64)[:n]
    y = torch.linspace(0, 2 * math.pi, n + 1, dtype=torch.float64)[:n]
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    field = torch.sin(kx * gx + ky * gy)
    return field.reshape(1, 1, 1, n, n)


def test_spectral_cut_off_keeps_low_modes():
    n = 16
    field = _sin_field(n, kx=1, ky=0)  # wavenumber magnitude = 1
    out = spectral_cut_off(field, cutoff_k=4)
    assert out.shape == field.shape
    # Low-mode content preserved (small relative error).
    assert torch.allclose(out, field, atol=1e-10)


def test_spectral_cut_off_drops_high_modes():
    n = 16
    field = _sin_field(n, kx=6, ky=0)  # wavenumber magnitude = 6
    out = spectral_cut_off(field, cutoff_k=4)
    assert out.shape == field.shape
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-10)


def test_scale_decomposition_large_keeps_only_k_le_4():
    n = 16
    low = _sin_field(n, kx=1, ky=0)
    mid = _sin_field(n, kx=10, ky=0)
    mixed = low + mid
    out = scale_decomposition(mixed, band="large")
    assert torch.allclose(out, low, atol=1e-10)


def test_scale_decomposition_small_keeps_only_k_gt_20():
    n = 64
    low = _sin_field(n, kx=1, ky=0)
    high = _sin_field(n, kx=25, ky=0)
    mixed = low + high
    out = scale_decomposition(mixed, band="small")
    assert torch.allclose(out, high, atol=1e-10)


def test_scale_decomposition_rejects_bad_band():
    n = 8
    field = _sin_field(n, kx=1, ky=0)
    with pytest.raises(ValueError):
        scale_decomposition(field, band="enormous")


def test_coarse_graining_halves_resolution():
    n = 16
    field = torch.randn(2, 3, 1, n, n, dtype=torch.float64)
    out = coarse_graining(field, scale=8)
    assert out.shape[-2:] == (n // 2, n // 2)  # nx // (2*scale) * 2? depends on def
    # Shape assertion will be tightened after implementation returns a specific convention.


def test_upsample_spatial_dims_doubles():
    low = torch.randn(2, 3, 1, 4, 4, dtype=torch.float64)
    out = upsample_spatial_dims(low, ratio=2)
    assert out.shape == (2, 3, 1, 8, 8)
```

Note on `coarse_graining`: the exact downsampled resolution depends on convention. This test is intentionally loose; refine in Step 1.3 once the implementation fixes a convention.

- [ ] **Step 1.2: Run tests, see them fail**

```bash
pytest tests/test_spectral_ops.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 1.3: Implement the primitives**

Create `src/diffusion_turb/data/spectral_ops.py`:

```python
"""Pure-function spectral operators on 2D HIT fields.

All functions accept tensors whose last two dimensions are (H, W) and leave
leading dimensions untouched. The spatial domain is [0, 2*pi) with equal x, y
resolution; the wavenumber grid is computed from the trailing (H, W) shape.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


_VALID_BANDS = ("large", "intermed", "small")


def _wavenumber_magnitudes(height: int, width: int, device: torch.device | None = None) -> torch.Tensor:
    """Integer-rounded wavenumber magnitudes on the rfft grid ``(H, W//2+1)``.

    Returns a tensor of shape (H, W//2+1) with the rounded |k|.
    """
    assert height == width, f"square grids only; got H={height}, W={width}"
    ky = torch.tensor(
        [py if py < height / 2 else py - height for py in range(height)],
        dtype=torch.float64,
        device=device,
    ).unsqueeze(-1)
    kx = torch.arange(width // 2 + 1, dtype=torch.float64, device=device).unsqueeze(0)
    k_mag = torch.sqrt(kx ** 2 + ky ** 2)
    return torch.round(k_mag).to(torch.int16)


def spectral_cut_off(data: torch.Tensor, cutoff_k: int) -> torch.Tensor:
    """Zero out Fourier modes with |k| > cutoff_k (inclusive cut)."""
    *leading, h, w = data.shape
    k_round = _wavenumber_magnitudes(h, w, device=data.device)
    data_k = torch.fft.rfft2(data, dim=(-2, -1), norm="forward")
    mask = (k_round <= cutoff_k).to(data_k.dtype)
    # Broadcast mask across leading dims.
    mask_shape = (1,) * len(leading) + mask.shape
    data_k = data_k * mask.reshape(mask_shape)
    return torch.fft.irfft2(data_k, dim=(-2, -1), norm="forward")


def scale_decomposition(data: torch.Tensor, band: str) -> torch.Tensor:
    """Return the band-limited component of ``data``.

    Bands match legacy ``scale_decomposition`` semantics:

    - ``"large"``  : |k| <= 4
    - ``"intermed"``: 4 < |k| <= 20
    - ``"small"``  : |k| > 20
    """
    if band not in _VALID_BANDS:
        raise ValueError(f"Unknown band {band!r}; expected one of {_VALID_BANDS}")
    *leading, h, w = data.shape
    k_round = _wavenumber_magnitudes(h, w, device=data.device)
    data_k = torch.fft.rfft2(data, dim=(-2, -1), norm="forward")
    if band == "large":
        mask = k_round <= 4
    elif band == "intermed":
        mask = (k_round > 4) & (k_round <= 20)
    else:  # small
        mask = k_round > 20
    mask_shape = (1,) * len(leading) + mask.shape
    data_k = data_k * mask.to(data_k.dtype).reshape(mask_shape)
    return torch.fft.irfft2(data_k, dim=(-2, -1), norm="forward")


def coarse_graining(data: torch.Tensor, scale: int) -> torch.Tensor:
    """Low-pass via spectral cutoff then downsample to ``H // (2*scale // (H // coarse_H))``.

    Matches the legacy ``coarse_graining`` convention: zero modes with |k| > scale
    and sample the inverse FFT at stride ``H // coarse_H`` where
    ``coarse_H = H * (2 * scale) // H`` (the "res_ratio" construct).
    """
    *leading, h, w = data.shape
    assert h == w, "square grids only"
    coarse_h = 2 * scale
    if coarse_h >= h:
        # nothing to downsample; only truncate modes
        return spectral_cut_off(data, cutoff_k=scale)
    filtered = spectral_cut_off(data, cutoff_k=scale)
    stride = h // coarse_h
    return filtered[..., ::stride, ::stride]


def upsample_spatial_dims(data: torch.Tensor, ratio: int) -> torch.Tensor:
    """Nearest-neighbor spatial upsample by integer ``ratio`` on the last two dims."""
    if ratio < 1:
        raise ValueError("ratio must be >= 1")
    if ratio == 1:
        return data
    original_shape = data.shape
    flattened = data.reshape(-1, 1, original_shape[-2], original_shape[-1])
    upsampled = F.interpolate(
        flattened.to(torch.float32),
        scale_factor=ratio,
        mode="nearest",
    ).to(data.dtype)
    new_shape = original_shape[:-2] + (original_shape[-2] * ratio, original_shape[-1] * ratio)
    return upsampled.reshape(new_shape)
```

- [ ] **Step 1.4: Re-run primitive tests**

```bash
pytest tests/test_spectral_ops.py -v
```

All five explicit tests should pass. The `test_coarse_graining_halves_resolution` test had an intentionally loose shape assertion — now tighten it:

In `tests/test_spectral_ops.py`, replace the `test_coarse_graining_halves_resolution` body with:

```python
def test_coarse_graining_downsamples():
    n = 16
    field = torch.randn(2, 3, 1, n, n, dtype=torch.float64)
    out = coarse_graining(field, scale=4)
    # scale=4 → coarse_h=8 → stride=2 → output 8x8
    assert out.shape[-2:] == (8, 8)
```

- [ ] **Step 1.5: Run again**

```bash
pytest tests/test_spectral_ops.py -v
```

Expected: 7 passed (the original sin-field tests plus the tightened coarse-graining one plus the upsample one).

- [ ] **Step 1.6: Commit**

```bash
git add src/diffusion_turb/data/spectral_ops.py tests/test_spectral_ops.py
git commit -m "Add data/spectral_ops.py primitives with coverage (cut-off, bands, coarse, upsample)"
```

---

## Task 2: `DataConfig` fields for fDNS + scale decomposition

**Files:**
- Modify: `src/diffusion_turb/config/experiment.py`
- Modify: `tests/test_config_loading.py`

- [ ] **Step 2.1: Write failing tests**

Append to `tests/test_config_loading.py`:

```python
import pytest

from diffusion_turb.config.experiment import DataConfig


def test_data_config_default_is_raw():
    cfg = DataConfig()
    assert cfg.data_mode == "raw"
    assert cfg.cutoff_k is None
    assert cfg.band is None
    assert cfg.scale is None


def test_data_config_spectral_cutoff_requires_cutoff_k():
    with pytest.raises(ValueError):
        DataConfig(data_mode="spectral_cutoff")  # cutoff_k missing


def test_data_config_scale_decomposition_requires_band():
    with pytest.raises(ValueError):
        DataConfig(data_mode="scale_decomposition")  # band missing


def test_data_config_unknown_mode_rejected():
    with pytest.raises(ValueError):
        DataConfig(data_mode="nonsense")
```

- [ ] **Step 2.2: Run, see tests fail**

```bash
pytest tests/test_config_loading.py::test_data_config_default_is_raw -v
```

Expected: either `AttributeError` or `TypeError` (fields do not exist).

- [ ] **Step 2.3: Add fields and `__post_init__` validation**

In `src/diffusion_turb/config/experiment.py`, replace the `DataConfig` dataclass with:

```python
_VALID_DATA_MODES = ("raw", "spectral_cutoff", "scale_decomposition")
_VALID_BANDS = ("large", "intermed", "small")
_VALID_SUPERRES_MODES = ("coarse", "upsample", "spectral_cutoff")


@dataclass(slots=True)
class DataConfig:
    data_res: int = 128
    seq_length: int = 100
    lead_time: int = 40
    start: int = 150
    train_count: int = 500
    val_count: int = 100
    test_count: int = 50
    channels: int = 1
    num_workers: int = 4
    data_mode: str = "raw"
    superres_mode: str | None = None
    cutoff_k: int | None = None
    band: str | None = None
    scale: int | None = None

    @property
    def use_data(self) -> int:
        return self.seq_length + self.lead_time + 1

    def __post_init__(self) -> None:
        if self.data_mode not in _VALID_DATA_MODES:
            raise ValueError(
                f"data_mode={self.data_mode!r} not in {_VALID_DATA_MODES}"
            )
        if self.data_mode == "spectral_cutoff" and self.cutoff_k is None:
            raise ValueError("data_mode=spectral_cutoff requires cutoff_k")
        if self.data_mode == "scale_decomposition":
            if self.band is None:
                raise ValueError("data_mode=scale_decomposition requires band")
            if self.band not in _VALID_BANDS:
                raise ValueError(f"band={self.band!r} not in {_VALID_BANDS}")
        if self.superres_mode is not None:
            if self.superres_mode not in _VALID_SUPERRES_MODES:
                raise ValueError(
                    f"superres_mode={self.superres_mode!r} not in {_VALID_SUPERRES_MODES}"
                )
            # superres detail validation deferred to Phase 6; this phase only
            # reserves the field.
```

- [ ] **Step 2.4: Run, see tests pass**

```bash
pytest tests/test_config_loading.py -v
```

Expected: all prior tests plus the four new ones pass.

- [ ] **Step 2.5: Commit**

```bash
git add src/diffusion_turb/config/experiment.py tests/test_config_loading.py
git commit -m "Add DataConfig.data_mode and mode-specific validation"
```

---

## Task 3: `data/hit_filtered.py` — fDNS and scale-decomposition loaders

**Files:**
- Modify: `src/diffusion_turb/data/hit.py` (extract `_read_raw_split` helper)
- Create: `src/diffusion_turb/data/hit_filtered.py`
- Create: `tests/fixtures/__init__.py` (empty)
- Create: `tests/fixtures/mini_hit.py`
- Create: `tests/test_hit_filtered.py`

First extract the HDF5 read so `hit_filtered.py` does not duplicate it.

- [ ] **Step 3.1: Extract `_read_raw_split` in `hit.py`**

In `src/diffusion_turb/data/hit.py`, split the current `_load_split` into a reader + normalizer:

Replace:

```python
def _load_split(root: str | Path, split: str, count: int, cfg: DataConfig) -> torch.Tensor:
    data = np.zeros((count, cfg.use_data, cfg.data_res, cfg.data_res, cfg.channels), dtype=np.float64)
    for idx in range(count):
        path = _series_path(root, split, idx + 1, cfg.data_res)
        with h5py.File(path, "r") as handle:
            data[idx] = handle["w"][cfg.start : cfg.start + cfg.use_data]
    tensor = torch.from_numpy(data)
    return tensor.transpose(2, 3).transpose(2, 4)
```

with:

```python
def _read_raw_split(root: str | Path, split: str, count: int, cfg: DataConfig) -> torch.Tensor:
    """Load one split as a raw float64 tensor shaped (count, T, C, H, W) before normalization."""
    data = np.zeros((count, cfg.use_data, cfg.data_res, cfg.data_res, cfg.channels), dtype=np.float64)
    for idx in range(count):
        path = _series_path(root, split, idx + 1, cfg.data_res)
        with h5py.File(path, "r") as handle:
            data[idx] = handle["w"][cfg.start : cfg.start + cfg.use_data]
    tensor = torch.from_numpy(data)
    return tensor.transpose(2, 3).transpose(2, 4)


def _load_split(root: str | Path, split: str, count: int, cfg: DataConfig) -> torch.Tensor:
    return _read_raw_split(root, split, count, cfg)
```

The alias keeps existing internal callers working. `hit_filtered.py` will import `_read_raw_split`.

- [ ] **Step 3.2: Create the minimal HDF5 fixture helper**

Create `tests/fixtures/__init__.py` (empty) and `tests/fixtures/mini_hit.py`:

```python
"""Tiny HDF5 fixture writer so data-loading tests don't need the full DHIT dataset."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def write_mini_dataset(root: Path, *, data_res: int = 8, samples_per_split: dict[str, int] | None = None, seed: int = 0) -> None:
    """Write a minimal HDF5 dataset mimicking the legacy layout.

    Each split/sample file contains an ``"w"`` dataset with shape (frames, H, W, C=1)
    where ``frames`` is intentionally long enough to cover any reasonable
    ``DataConfig(start=0, use_data=<small>)`` probe.
    """
    samples_per_split = samples_per_split or {"Training": 2, "Validation": 1, "Test": 2}
    rng = np.random.default_rng(seed)
    total_frames = 80

    for split, count in samples_per_split.items():
        split_dir = root / f"{split} data"
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(1, count + 1):
            stem = f"{split}{idx} 2D HIT n={data_res} T=30 dt=0.0025 K=20 data.h5"
            path = split_dir / stem
            frames = rng.standard_normal((total_frames, data_res, data_res, 1)).astype(np.float64)
            with h5py.File(path, "w") as handle:
                handle.create_dataset("w", data=frames)
```

- [ ] **Step 3.3: Write failing loader tests**

Create `tests/test_hit_filtered.py`:

```python
from pathlib import Path

import pytest
import torch

from diffusion_turb.config.experiment import DataConfig
from diffusion_turb.data.hit_filtered import (
    load_fdns_splits,
    load_scale_decomposition_splits,
)
from tests.fixtures.mini_hit import write_mini_dataset


@pytest.fixture
def mini_root(tmp_path) -> Path:
    root = tmp_path / "hit"
    write_mini_dataset(root, data_res=8, samples_per_split={"Training": 2, "Validation": 1, "Test": 2})
    return root


def _mini_cfg(**overrides) -> DataConfig:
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
    params.update(overrides)
    return DataConfig(**params)


def test_load_fdns_splits_returns_two_scalings(mini_root):
    cfg = _mini_cfg(data_mode="spectral_cutoff", cutoff_k=2)
    train, val, test, scaling1, scaling2 = load_fdns_splits(mini_root, cfg)
    assert train.shape[0] == 2
    assert val.shape[0] == 1
    assert test.shape[0] == 2
    assert scaling1.ndim == 0 and scaling2.ndim == 0


def test_load_fdns_splits_drops_high_modes(mini_root):
    cfg = _mini_cfg(data_mode="spectral_cutoff", cutoff_k=1)
    train, _, _, _, _ = load_fdns_splits(mini_root, cfg)
    # After cutoff_k=1 filter, high-wavenumber energy is removed → FFT of result
    # should have zero amplitude at |k|>1.
    from diffusion_turb.data.spectral_ops import _wavenumber_magnitudes

    fk = torch.fft.rfft2(train, dim=(-2, -1), norm="forward")
    h, w = train.shape[-2:]
    k = _wavenumber_magnitudes(h, w)
    # Check energy where |k|>1 is ~0.
    high = fk[..., k > 1]
    assert torch.allclose(torch.abs(high), torch.zeros_like(torch.abs(high)), atol=1e-10)


def test_load_scale_decomposition_splits_band_large(mini_root):
    cfg = _mini_cfg(data_mode="scale_decomposition", band="large")
    train, _, _, _, _ = load_scale_decomposition_splits(mini_root, cfg)
    assert train.shape[-2:] == (8, 8)
```

- [ ] **Step 3.4: Run tests, see them fail**

```bash
pytest tests/test_hit_filtered.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 3.5: Implement `hit_filtered.py`**

Create `src/diffusion_turb/data/hit_filtered.py`:

```python
from __future__ import annotations

from pathlib import Path

import torch

from diffusion_turb.config.experiment import DataConfig
from diffusion_turb.data.hit import _read_raw_split
from diffusion_turb.data.spectral_ops import scale_decomposition, spectral_cut_off


def _normalize_by_training_rms(
    train: torch.Tensor,
    val: torch.Tensor,
    test: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    training_rms = torch.std(train[:, 0, :, :, :], dim=(2, 3), correction=0)
    scaling = torch.mean(training_rms[:, 0])
    return train / scaling, val / scaling, test / scaling, scaling


def _read_all(root: Path | str, cfg: DataConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    root = Path(root)
    return (
        _read_raw_split(root, "Training", cfg.train_count, cfg),
        _read_raw_split(root, "Validation", cfg.val_count, cfg),
        _read_raw_split(root, "Test", cfg.test_count, cfg),
    )


def load_fdns_splits(
    root: Path | str, cfg: DataConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load fDNS (spectral-cutoff) splits.

    Pipeline: RMS-normalize → spectral_cut_off(cfg.cutoff_k) → RMS-normalize again.
    Returns (train, val, test, scaling1, scaling2).
    """
    if cfg.cutoff_k is None:
        raise ValueError("load_fdns_splits requires DataConfig.cutoff_k")
    train, val, test = _read_all(root, cfg)
    train, val, test, scaling1 = _normalize_by_training_rms(train, val, test)

    train = spectral_cut_off(train, cutoff_k=cfg.cutoff_k)
    val = spectral_cut_off(val, cutoff_k=cfg.cutoff_k)
    test = spectral_cut_off(test, cutoff_k=cfg.cutoff_k)

    train, val, test, scaling2 = _normalize_by_training_rms(train, val, test)
    return train, val, test, scaling1, scaling2


def load_scale_decomposition_splits(
    root: Path | str, cfg: DataConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load scale-decomposition splits (large | intermed | small band).

    Same "normalize → band filter → normalize" pipeline as fDNS.
    """
    if cfg.band is None:
        raise ValueError("load_scale_decomposition_splits requires DataConfig.band")
    train, val, test = _read_all(root, cfg)
    train, val, test, scaling1 = _normalize_by_training_rms(train, val, test)

    train = scale_decomposition(train, band=cfg.band)
    val = scale_decomposition(val, band=cfg.band)
    test = scale_decomposition(test, band=cfg.band)

    train, val, test, scaling2 = _normalize_by_training_rms(train, val, test)
    return train, val, test, scaling1, scaling2
```

- [ ] **Step 3.6: Expose `_wavenumber_magnitudes` publicly**

The loader tests import it from `spectral_ops`. Add to `src/diffusion_turb/data/spectral_ops.py`:

```python
__all__ = [
    "spectral_cut_off",
    "scale_decomposition",
    "coarse_graining",
    "upsample_spatial_dims",
    "wavenumber_magnitudes",
]


def wavenumber_magnitudes(height: int, width: int, device: torch.device | None = None) -> torch.Tensor:
    return _wavenumber_magnitudes(height, width, device)
```

Update the loader test to use the public name:

In `tests/test_hit_filtered.py`, change `from diffusion_turb.data.spectral_ops import _wavenumber_magnitudes` to `from diffusion_turb.data.spectral_ops import wavenumber_magnitudes` and rename the call site.

- [ ] **Step 3.7: Run tests**

```bash
pytest tests/test_hit_filtered.py tests/test_spectral_ops.py -v
```

Expected: all pass.

- [ ] **Step 3.8: Commit**

```bash
git add src/diffusion_turb/data/hit.py src/diffusion_turb/data/hit_filtered.py src/diffusion_turb/data/spectral_ops.py tests/fixtures/ tests/test_hit_filtered.py
git commit -m "Add data/hit_filtered.py loaders for fDNS and scale-decomposition"
```

---

## Task 4: Dispatch in `baseline_forecasting`

**Files:**
- Modify: `src/diffusion_turb/tasks/baseline_forecasting.py`

The baseline task needs to route `data_mode != "raw"` to the fDNS/scale-decomposition loader. Since those loaders return `scaling1, scaling2` while raw returns `scaling`, wrap both under a single helper that returns a uniform dict.

- [ ] **Step 4.1: Replace the data-load block**

In `src/diffusion_turb/tasks/baseline_forecasting.py`, find:

```python
from diffusion_turb.data.hit import K, DT, load_forecasting_splits, make_forecasting_loader
```

Replace with:

```python
from diffusion_turb.data.hit import K, DT, load_forecasting_splits, make_forecasting_loader
from diffusion_turb.data.hit_filtered import (
    load_fdns_splits,
    load_scale_decomposition_splits,
)
```

Add a helper at module scope:

```python
def _load_splits(cfg: ExperimentConfig):
    """Return (train, val, test, scaling_info) where scaling_info is a dict."""
    mode = cfg.data.data_mode
    if mode == "raw":
        train, val, test, scaling = load_forecasting_splits(cfg.paths.data_dir, cfg.data)
        return train, val, test, {"scaling": float(scaling)}
    if mode == "spectral_cutoff":
        train, val, test, s1, s2 = load_fdns_splits(cfg.paths.data_dir, cfg.data)
        return train, val, test, {"scaling1": float(s1), "scaling2": float(s2)}
    if mode == "scale_decomposition":
        train, val, test, s1, s2 = load_scale_decomposition_splits(cfg.paths.data_dir, cfg.data)
        return train, val, test, {"scaling1": float(s1), "scaling2": float(s2)}
    raise ValueError(f"Unsupported data_mode: {mode}")
```

Replace the two call sites in `train_baseline` and `test_baseline`:

In `train_baseline`, change:

```python
    train_data, _, test_data, scaling = load_forecasting_splits(cfg.paths.data_dir, cfg.data)
```

to:

```python
    train_data, _, test_data, scaling_info = _load_splits(cfg)
```

and change the metadata write to:

```python
    metadata_path.write_text(
        "\n".join(
            [
                f"name={cfg.name}",
                f"device={device}",
                f"data_dir={cfg.paths.data_dir}",
                f"legacy_sources={','.join(cfg.legacy_sources)}",
                *(f"{key}={value:.12f}" for key, value in scaling_info.items()),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
```

In `test_baseline`, change:

```python
    _, _, test_data, _ = load_forecasting_splits(cfg.paths.data_dir, cfg.data)
```

to:

```python
    _, _, test_data, _ = _load_splits(cfg)
```

- [ ] **Step 4.2: Run tests**

```bash
pytest -v
```

Expected: all pass, including the new fDNS loader tests. No new behavior change for `data_mode="raw"`.

- [ ] **Step 4.3: Commit**

```bash
git add src/diffusion_turb/tasks/baseline_forecasting.py
git commit -m "Route baseline_forecasting through data_mode-aware loader dispatch"
```

---

## Task 5: fDNS config family

**Files:**
- Create: `configs/fdns/nt10.yaml`
- Create: `configs/fdns/nt20.yaml`
- Create: `configs/smoke/fdns_nt10.yaml`
- Modify: `tests/test_config_loading.py`

Reference: legacy `20250110 nt10 fDNS` sweeps `k_cut in range(4,21)`. For the first migrated configs, pin a representative `cutoff_k` (e.g., 10) and note the sweep in comments.

- [ ] **Step 5.1: Write fDNS configs**

Create `configs/fdns/nt10.yaml`:

```yaml
name: fdns_nt10
legacy_sources:
  - 20250110 nt10 fDNS
paths:
  data_dir: /data/jykim3994/00_Data/2D DHIT/resolution 128
  output_dir: /data/jykim3994/2.diffusion_refactor
data:
  data_res: 128
  seq_length: 100
  lead_time: 10
  start: 150
  train_count: 500
  val_count: 100
  test_count: 50
  channels: 1
  num_workers: 4
  data_mode: spectral_cutoff
  cutoff_k: 10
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
```

Create `configs/fdns/nt20.yaml` — same as above with `name: fdns_nt20`, `legacy_sources: [20250110 nt20 fDNS]`, `lead_time: 20`.

Create `configs/smoke/fdns_nt10.yaml` — data.train_count: 4, test_count: 2, seq_length: 4, lead_time: 2, train.epochs: 1, test.batch_size: 2. Copy the model/diffusion/paths block from the full fDNS config.

- [ ] **Step 5.2: Add config loading tests**

Append to `tests/test_config_loading.py`:

```python
def test_load_fdns_configs():
    expectations = {
        "configs/fdns/nt10.yaml": 10,
        "configs/fdns/nt20.yaml": 20,
    }
    for path, lead_time in expectations.items():
        cfg = load_experiment_config(path)
        assert cfg.data.lead_time == lead_time
        assert cfg.data.data_mode == "spectral_cutoff"
        assert cfg.data.cutoff_k == 10
        assert cfg.model.time_conditioning == "shift"


def test_load_smoke_fdns_config():
    cfg = load_experiment_config("configs/smoke/fdns_nt10.yaml")
    assert cfg.data.data_mode == "spectral_cutoff"
    assert cfg.data.cutoff_k is not None
    assert cfg.data.train_count <= 8  # smoke budget
```

- [ ] **Step 5.3: Run config tests**

```bash
pytest tests/test_config_loading.py -v
```

Expected: all pass.

- [ ] **Step 5.4: Commit**

```bash
git add configs/fdns/ configs/smoke/fdns_nt10.yaml tests/test_config_loading.py
git commit -m "Add configs/fdns family and smoke fDNS config"
```

---

## Task 6: Scale-decomposition configs (optional per spec — include if legacy parity needed)

The spec leaves the naming choice (`configs/scale_decomp/` vs under `configs/fdns/`) to implementation. This plan picks `configs/scale_decomp/`.

**Files:**
- Create: `configs/scale_decomp/nt40_large.yaml`
- Create: `configs/scale_decomp/nt40_intermed.yaml`
- Create: `configs/scale_decomp/nt40_small.yaml`

- [ ] **Step 6.1: Write three configs, one per band**

Example `configs/scale_decomp/nt40_large.yaml`:

```yaml
name: scale_decomp_nt40_large
legacy_sources:
  - 20250110 nt40 fDNS  # scaled variant lives in the same legacy data_loader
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
  data_mode: scale_decomposition
  band: large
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
```

The `intermed` and `small` variants differ only in `name` and `band`.

- [ ] **Step 6.2: Add tests**

Append to `tests/test_config_loading.py`:

```python
def test_load_scale_decomp_configs():
    expectations = {
        "configs/scale_decomp/nt40_large.yaml": "large",
        "configs/scale_decomp/nt40_intermed.yaml": "intermed",
        "configs/scale_decomp/nt40_small.yaml": "small",
    }
    for path, band in expectations.items():
        cfg = load_experiment_config(path)
        assert cfg.data.data_mode == "scale_decomposition"
        assert cfg.data.band == band
```

- [ ] **Step 6.3: Run tests**

```bash
pytest tests/test_config_loading.py -v
```

Expected: pass.

- [ ] **Step 6.4: Commit**

```bash
git add configs/scale_decomp/ tests/test_config_loading.py
git commit -m "Add configs/scale_decomp family for band-limited forecasting variants"
```

---

## Task 7: Update `CLAUDE.md` data section

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 7.1: Extend the Architecture section**

In `CLAUDE.md`, under `## Architecture`, replace the `data/hit.py — ...` bullet with:

```markdown
- `data/hit.py` — raw 2D HIT HDF5 loader (no preprocessing). `_read_raw_split` is
  reused by other loaders. Module constants `DT=2.5e-3` and `K=20` encode the
  legacy sampling cadence used for `time_values` in test output.
- `data/spectral_ops.py` — pure-function spectral primitives (`spectral_cut_off`,
  `scale_decomposition`, `coarse_graining`, `upsample_spatial_dims`) shared by
  fDNS and superres loaders. No module-level wavenumber state.
- `data/hit_filtered.py` — fDNS (`load_fdns_splits`) and scale-decomposition
  (`load_scale_decomposition_splits`) loaders. Both apply "RMS-normalize →
  spectral op → RMS-normalize" and return two scaling factors.
```

Under `### Config families (`configs/`)`, add `fdns/` and `scale_decomp/` to the active list.

- [ ] **Step 7.2: Commit**

```bash
git add CLAUDE.md
git commit -m "Document fDNS and scale-decomposition data layers in CLAUDE.md"
```

---

## Task 8: Open PR

- [ ] **Step 8.1: Push + PR**

```bash
git push -u origin phase/4-fdns-data-layer
gh pr create --title "Phase 4: fDNS + scale-decomposition data layer" --body "$(cat <<'EOF'
## Summary
- Adds `data/spectral_ops.py` with pure-function spectral primitives.
- Adds `data/hit_filtered.py` with `load_fdns_splits` and `load_scale_decomposition_splits`.
- Adds `DataConfig.data_mode` (+ `cutoff_k`/`band`/`scale`/`superres_mode` placeholders) and post-init validation.
- Wires `baseline_forecasting` to dispatch on `data_mode`.
- Adds `configs/fdns/` (nt10, nt20) and `configs/scale_decomp/` (nt40 × 3 bands) config families plus a smoke fDNS config.

Implements decision **D6** and the Phase 4 section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

## Test plan
- [ ] `pytest -v` green, including new `tests/test_spectral_ops.py`, `tests/test_hit_filtered.py`, and the extended config-loading assertions.
- [ ] (GPU box) `python -m diffusion_turb.cli.train --config configs/smoke/fdns_nt10.yaml --device cpu` completes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Acceptance criteria (summary)

- `pytest` green.
- fDNS loader passes synthetic-fixture tests for shape, scaling count, and spectral-cutoff semantics.
- `DataConfig` validates mode-specific params in `__post_init__`.
- `baseline_forecasting` handles `data_mode in {"raw", "spectral_cutoff", "scale_decomposition"}` without changing behavior for `"raw"`.
- New config families under `configs/fdns/` and `configs/scale_decomp/` round-trip through the loader and use `shift` time conditioning.
- `CLAUDE.md` updated.
- PR opened against `main`.
