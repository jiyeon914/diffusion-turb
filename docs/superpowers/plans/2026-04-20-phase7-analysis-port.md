# Phase 7 — Analysis Port

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the legacy analysis scripts into `src/diffusion_turb/analysis/` as reusable modules, each consuming existing `test_epoch_*.pt` artifacts. Add a single CLI `cli/analyze.py` that dispatches analyses by name. Do not delete anything during this phase — per decision **D3**, triage happens only after all analyses are ported and the user has seen them side-by-side.

**Architecture:** Each analysis lives in `src/diffusion_turb/analysis/<name>.py` as a pure function on loaded artifacts (plus any extra metadata needed). The CLI receives `--analysis <name>` and `--config <yaml>`, resolves the run dir, loads the artifact, runs the function, and writes the analysis output next to the artifact (`.pt` or `.plt`). Two-point correlation is already implemented in `eval/forecasting.py` and gets a thin wrapper here.

**Tech Stack:** Python 3.11, PyTorch 2.8, NumPy, pytest.

**Spec references:** Decision **D3** and the "Analysis (Phase 7)" section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

**Prerequisite:** Phase 6 merged (to have superres artifacts for coverage). Phase 3 merged (CLI patterns + export subpackage available).

---

## Preflight

- [ ] **Step 0: Branch from main**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/7-analysis-port
```

---

## Task 1: Package scaffold

**Files:**
- Create: `src/diffusion_turb/analysis/__init__.py`

- [ ] **Step 1.1: Create the empty package with a docstring**

```python
"""Post-training analyses consumed by cli.analyze.

Each module in this package exposes a top-level function that takes a loaded
artifact (and optional extra arguments) and returns a result dict or writes
`.plt` output next to the artifact. Analyses never retrain; they operate on
the frozen output of `tasks/*_forecasting.py`.
"""
```

- [ ] **Step 1.2: Commit**

```bash
git add src/diffusion_turb/analysis/__init__.py
git commit -m "Scaffold src/diffusion_turb/analysis package"
```

---

## Task 2: `analysis/pdf.py`

The legacy PDF analysis histograms field values per test case and timestep. Reference: `baseline_nt40_scale_shift_t500/test.py::probability_density`.

**Files:**
- Create: `src/diffusion_turb/analysis/pdf.py`
- Create: `tests/test_analysis_pdf.py`

- [ ] **Step 2.1: Write failing test**

Create `tests/test_analysis_pdf.py`:

```python
import numpy as np
import torch

from diffusion_turb.analysis.pdf import probability_density_stack


def test_pdf_stack_shape():
    rng = np.random.default_rng(0)
    field = rng.standard_normal((2, 3, 8, 8))
    density, edges = probability_density_stack(field, num_bins=10)
    assert density.shape == (2, 3, 10)
    assert edges.shape == (10,)  # midpoints


def test_pdf_stack_integrates_to_one():
    rng = np.random.default_rng(1)
    field = rng.standard_normal((1, 1, 16, 16))
    density, edges = probability_density_stack(field, num_bins=20)
    # Sum of (density * bin_width) across bins ~ 1.
    bin_width = float(np.mean(np.diff(edges))) if edges.size > 1 else 1.0
    integral = float(density.sum(axis=-1)[0, 0]) * bin_width
    assert abs(integral - 1.0) < 5e-2  # allow some slack for binning
```

- [ ] **Step 2.2: Run, see fail**

```bash
pytest tests/test_analysis_pdf.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 2.3: Implement**

Create `src/diffusion_turb/analysis/pdf.py`:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def probability_density_stack(
    field: "np.ndarray | torch.Tensor",
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-(sample, timestep) histograms of a 4D field.

    Returns (density, midpoints) where density has shape (S, T, num_bins) and
    midpoints has shape (num_bins,).
    """
    if isinstance(field, torch.Tensor):
        field = field.detach().cpu().numpy()
    if field.ndim != 4:
        raise ValueError(f"expected (S, T, H, W) field, got shape {field.shape}")
    s, t, h, w = field.shape
    lrange = float(field.min())
    rrange = float(field.max())
    bin_size = (rrange - lrange) / num_bins if num_bins else 0.0

    density = np.zeros((s, t, num_bins), dtype=np.float64)
    edges = np.linspace(lrange, rrange, num_bins + 1)
    for si in range(s):
        for ti in range(t):
            density[si, ti], _ = np.histogram(
                field[si, ti],
                bins=num_bins,
                range=(lrange, rrange),
                density=True,
            )
    midpoints = edges[:-1] + 0.5 * bin_size
    return density, midpoints


def export_pdf_plt(artifact_path: Path, out_dir: Path, num_bins: int = 100) -> Path:
    """Write a Tecplot `.plt` with target/prediction PDFs per timestep."""
    artifact = torch.load(Path(artifact_path), map_location="cpu", weights_only=False)
    prediction = artifact["prediction"]
    target = artifact["target"]
    time_values = artifact["time_values"]

    pred_pdf, pred_mid = probability_density_stack(prediction.numpy(), num_bins=num_bins)
    tar_pdf, tar_mid = probability_density_stack(target.numpy(), num_bins=num_bins)
    pred_avg = pred_pdf.mean(axis=0)
    tar_avg = tar_pdf.mean(axis=0)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(artifact_path).stem}_avg_pdf.plt"
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="tar","tar dist","pred","pred dist"\n')
        for q, t in enumerate(time_values):
            handle.write(f'Zone T="T={t:.4f}"\n')
            for bin_idx in range(num_bins):
                handle.write(
                    f"{tar_mid[bin_idx]} {tar_avg[q, bin_idx]} "
                    f"{pred_mid[bin_idx]} {pred_avg[q, bin_idx]}\n"
                )
    return out_path
```

- [ ] **Step 2.4: Run test**

```bash
pytest tests/test_analysis_pdf.py -v
```

Expected: 2 passed.

- [ ] **Step 2.5: Commit**

```bash
git add src/diffusion_turb/analysis/pdf.py tests/test_analysis_pdf.py
git commit -m "Port PDF analysis into analysis/pdf.py"
```

---

## Task 3: `analysis/phase_error.py`

Legacy reference: the wavenumber phase-diff routine in `20240912 ddpm nt40/test.py`. Computes per-wavenumber absolute phase difference between target and prediction FFTs.

**Files:**
- Create: `src/diffusion_turb/analysis/phase_error.py`
- Create: `tests/test_analysis_phase_error.py`

- [ ] **Step 3.1: Failing test**

Create `tests/test_analysis_phase_error.py`:

```python
import math

import torch

from diffusion_turb.analysis.phase_error import avg_phase_error


def test_zero_phase_error_when_fields_match():
    field = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    out = avg_phase_error(field, field)
    # When target == prediction, phase_diff is 0 everywhere.
    assert torch.all(out == 0.0)


def test_phase_error_shape():
    target = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    prediction = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    out = avg_phase_error(target, prediction)
    # Output shape: (max_k + 1,) after averaging over (sample, timestep).
    assert out.ndim == 1
    assert out.shape[0] >= 1
```

- [ ] **Step 3.2: Run, fail**

```bash
pytest tests/test_analysis_phase_error.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 3.3: Implement**

Create `src/diffusion_turb/analysis/phase_error.py`:

```python
from __future__ import annotations

import math
from pathlib import Path

import torch

from diffusion_turb.data.spectral_ops import wavenumber_magnitudes


def avg_phase_error(target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Average per-wavenumber absolute phase error across samples and timesteps.

    Returns a 1-D tensor of length ``max(k_round) + 1``.
    """
    if target.shape != prediction.shape:
        raise ValueError("target and prediction shapes must match")
    _, _, h, w = target.shape
    tark = torch.fft.rfft2(target, dim=(2, 3), norm="forward")
    predk = torch.fft.rfft2(prediction, dim=(2, 3), norm="forward")

    tar_phase = torch.atan2(torch.imag(tark), torch.real(tark))
    pred_phase = torch.atan2(torch.imag(predk), torch.real(predk))
    diff = tar_phase - pred_phase
    abs_diff = torch.where(torch.abs(diff) >= math.pi, 2 * math.pi - torch.abs(diff), torch.abs(diff))

    k_round = wavenumber_magnitudes(h, w, device=target.device).to(torch.int64)
    k_index, k_count = torch.unique(k_round, return_counts=True)

    sum_per_k = torch.zeros((target.shape[0], target.shape[1], int(k_round.max()) + 1), dtype=torch.float64)
    for i, count in zip(k_index.tolist(), k_count.tolist()):
        mask = k_round == i
        sum_per_k[:, :, i] = torch.sum(abs_diff[:, :, mask], dim=-1) / max(count, 1)
    return torch.mean(sum_per_k, dim=(0, 1))


def export_phase_error_plt(artifact_path: Path, out_dir: Path) -> Path:
    artifact = torch.load(Path(artifact_path), map_location="cpu", weights_only=False)
    target = artifact["target"]
    prediction = artifact["prediction"]
    phase = avg_phase_error(target, prediction)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(artifact_path).stem}_avg_phase_error.plt"
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="k","phi err"\n')
        handle.write('ZONE T="phase error"\n')
        for k_idx, value in enumerate(phase.tolist()):
            handle.write(f"{k_idx} {value:.10f}\n")
    return out_path
```

- [ ] **Step 3.4: Run**

```bash
pytest tests/test_analysis_phase_error.py -v
```

Expected: 2 passed.

- [ ] **Step 3.5: Commit**

```bash
git add src/diffusion_turb/analysis/phase_error.py tests/test_analysis_phase_error.py
git commit -m "Port per-wavenumber phase-error analysis"
```

---

## Task 4: `analysis/two_point.py`

The underlying calculation is already in `eval/forecasting.py::two_point_corr`. Phase 7 only adds a wrapper + `.plt` exporter.

**Files:**
- Create: `src/diffusion_turb/analysis/two_point.py`
- Create: `tests/test_analysis_two_point.py`

- [ ] **Step 4.1: Failing test**

Create `tests/test_analysis_two_point.py`:

```python
import torch

from diffusion_turb.analysis.two_point import two_point_correlation_avg


def test_two_point_shape():
    # (S, T, H, W) in torch.
    field = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    out = two_point_correlation_avg(field)
    # legacy: 0.5 * (Rx + Ry) averaged over samples; shape (T, W).
    assert out.shape == (3, 8)
```

- [ ] **Step 4.2: Fail**

```bash
pytest tests/test_analysis_two_point.py -v
```

- [ ] **Step 4.3: Implement**

Create `src/diffusion_turb/analysis/two_point.py`:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from diffusion_turb.eval.forecasting import two_point_corr


def two_point_correlation_avg(field: torch.Tensor) -> torch.Tensor:
    """Sample-averaged two-point correlation over x and y (legacy `Rw_*_avg`)."""
    arr = field.detach().cpu().numpy() if isinstance(field, torch.Tensor) else np.asarray(field)
    corr = two_point_corr(arr)  # (S, T, W)
    return torch.from_numpy(corr.mean(axis=0))


def export_two_point_plt(artifact_path: Path, out_dir: Path, data_res: int) -> Path:
    artifact = torch.load(Path(artifact_path), map_location="cpu", weights_only=False)
    target = artifact["target"]
    prediction = artifact["prediction"]
    tar_corr = two_point_correlation_avg(target)
    pred_corr = two_point_correlation_avg(prediction)
    time_values = artifact["time_values"]

    import math
    xs = torch.linspace(0.0, 2 * math.pi, data_res + 1, dtype=torch.float64)[:data_res] / math.pi

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(artifact_path).stem}_avg_two_point.plt"
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="r/pi","Target","DDPM"\n')
        for q, t in enumerate(time_values):
            handle.write(f'ZONE T="T={t:.4f}"\n')
            for i in range(data_res):
                handle.write(f"{float(xs[i])} {float(tar_corr[q, i])} {float(pred_corr[q, i])}\n")
    return out_path
```

- [ ] **Step 4.4: Run**

```bash
pytest tests/test_analysis_two_point.py -v
```

Expected: pass.

- [ ] **Step 4.5: Commit**

```bash
git add src/diffusion_turb/analysis/two_point.py tests/test_analysis_two_point.py
git commit -m "Wrap eval.two_point_corr in analysis/two_point.py with .plt exporter"
```

---

## Task 5: `analysis/remove_one.py`, `reverse.py`, `sparse.py`

These are more involved analyses whose legacy variants live in `~/research/legacy/diffusion-turb-raw/20240912 ddpm nt40/{remove_one,reverse,sparse}.py`. They operate on trained models and require inference, not just artifact consumption. Because of that, port them as thin task-style modules: take a config + checkpoint, run inference with the analysis twist, and save a dedicated `.pt` result.

Each of the three legacy scripts is ~200 lines. This task ports them faithfully with minimal edits. See each legacy file for the exact algorithm; the refactor cleans up only where the legacy does argparse globals (each is already defined with a `def test(args)` entrypoint; we rename to something descriptive and take `ExperimentConfig` instead).

**Files:**
- Create: `src/diffusion_turb/analysis/remove_one.py`
- Create: `src/diffusion_turb/analysis/reverse.py`
- Create: `src/diffusion_turb/analysis/sparse.py`
- Create: `tests/test_analysis_inference_smoke.py`

- [ ] **Step 5.1: Skeleton + test one at a time**

For each of the three analyses, follow this sub-procedure:

1. Copy the legacy file into `src/diffusion_turb/analysis/<name>.py`.
2. Replace the `def test(args):` entrypoint with `def run(cfg: ExperimentConfig, device: str) -> dict:`.
3. Replace each `args.<field>` access with the corresponding `cfg.<...>` path.
4. Remove module-level wavenumber globals; import from `data.spectral_ops` where needed.
5. Replace direct `.plt` writes with `torch.save` of a result dict + a sibling `.plt` writer function (mirrors `export/forecasting.py`).
6. Add a smoke-level unit test that imports the function and asserts it's callable.

- [ ] **Step 5.2: Create skeletons for all three modules**

Create `src/diffusion_turb/analysis/remove_one.py`:

```python
"""Port of legacy remove_one.py. Source: ~/research/legacy/diffusion-turb-raw/20240912 ddpm nt40/remove_one.py."""

from __future__ import annotations

from pathlib import Path

import torch

from diffusion_turb.config.experiment import ExperimentConfig


def run(cfg: ExperimentConfig, device: str) -> dict:
    """Remove-one-mode ablation on a trained checkpoint.

    Algorithm (legacy): for each wavenumber index, zero that mode in the
    conditioning input, run inference, and measure how the prediction degrades.
    Body ported verbatim from the legacy ``def test(args)`` using the
    substitution map in Step 5.6 of the Phase 7 plan.
    """
    raise NotImplementedError(
        "Fill in during Step 5.6 — copy the body from legacy remove_one.py"
    )
```

Create `src/diffusion_turb/analysis/reverse.py`:

```python
"""Port of legacy reverse.py. Source: ~/research/legacy/diffusion-turb-raw/20240912 ddpm nt40/reverse.py."""

from __future__ import annotations

from pathlib import Path

import torch

from diffusion_turb.config.experiment import ExperimentConfig


def run(cfg: ExperimentConfig, device: str) -> dict:
    """Reverse-diffusion diagnostic on a trained checkpoint.

    Algorithm (legacy): rather than sampling from random noise, start the
    reverse process from ``q_sample(target, t_start)`` at varying ``t_start``
    and measure divergence. Body ported verbatim from the legacy
    ``def test(args)`` using the substitution map in Step 5.6 of the Phase 7 plan.
    """
    raise NotImplementedError(
        "Fill in during Step 5.6 — copy the body from legacy reverse.py"
    )
```

Create `src/diffusion_turb/analysis/sparse.py`:

```python
"""Port of legacy sparse.py. Source: ~/research/legacy/diffusion-turb-raw/20240912 ddpm nt40/sparse.py."""

from __future__ import annotations

from pathlib import Path

import torch

from diffusion_turb.config.experiment import ExperimentConfig


def run(cfg: ExperimentConfig, device: str) -> dict:
    """Sparse-conditioning diagnostic on a trained checkpoint.

    Algorithm (legacy): mask portions of the conditioning input (sparse
    pattern) and measure how inference degrades. Body ported verbatim from the
    legacy ``def test(args)`` using the substitution map in Step 5.6 of the
    Phase 7 plan.
    """
    raise NotImplementedError(
        "Fill in during Step 5.6 — copy the body from legacy sparse.py"
    )
```

- [ ] **Step 5.3: Smoke-test that the modules import and expose `run`**

Create `tests/test_analysis_inference_smoke.py`:

```python
import pytest

from diffusion_turb.analysis import remove_one, reverse, sparse


@pytest.mark.parametrize("module", [remove_one, reverse, sparse])
def test_run_is_callable(module):
    assert callable(module.run)
```

- [ ] **Step 5.4: Run import smoke**

```bash
pytest tests/test_analysis_inference_smoke.py -v
```

Expected: 3 passed.

- [ ] **Step 5.5: Commit skeletons**

```bash
git add src/diffusion_turb/analysis/remove_one.py src/diffusion_turb/analysis/reverse.py src/diffusion_turb/analysis/sparse.py tests/test_analysis_inference_smoke.py
git commit -m "Add remove_one/reverse/sparse analysis skeletons with port notes"
```

- [ ] **Step 5.6: Fill in each body from the legacy source**

Substitution map (apply to every ported body):

| Legacy token | Refactor equivalent |
|---|---|
| `args.device` | `device` |
| `args.Filename` | `str(_experiment_dir(cfg))` (imported from `diffusion_turb.tasks.baseline_forecasting`) |
| `args.Data_Dir` | `cfg.paths.data_dir` |
| `args.data_res` | `cfg.data.data_res` |
| `args.seq_length` | `cfg.data.seq_length` |
| `args.lead_time` | `cfg.data.lead_time` |
| `args.start` | `cfg.data.start` |
| `args.epochs` | `cfg.test.checkpoint_epoch` (checkpoint to restore) |
| `args.batch_size` | `cfg.test.batch_size or cfg.data.test_count` |
| `args.time_steps` | `cfg.diffusion.time_steps` |
| `args.model_case` / `args.run_name` | `cfg.name` |
| Module-level wavenumber globals (`k_round`, etc.) | Import from `diffusion_turb.data.spectral_ops import wavenumber_magnitudes` and compute locally |
| `from data_loader import *` | `from diffusion_turb.data.hit import load_forecasting_splits, make_forecasting_loader` |
| `from modules import UNet` | `from diffusion_turb.models.unet import UNet` |
| `from diffusions import Diffusion, Conditional_Diffusion` | `from diffusion_turb.diffusion.ddpm import ConditionalDiffusion` |

Per-module steps (repeat for `remove_one`, `reverse`, `sparse` in that order):

1. Open the legacy file at `~/research/legacy/diffusion-turb-raw/20240912 ddpm nt40/<name>.py`.
2. Copy the body of `def test(args):` into the `def run(cfg, device) -> dict:` of the refactor module. Remove the `raise NotImplementedError(...)` line.
3. Apply the substitution map above to every identifier.
4. Replace file I/O at the end of the function: collect the analysis tensors into a `result: dict` and call `torch.save(result, _experiment_dir(cfg) / "<name>.pt")`. Delegate `.plt` writing to a sibling `def export_<name>_plt(cfg: ExperimentConfig, out_dir: Path) -> Path:` that reloads the saved `.pt`.
5. `return result` from `run`.
6. Run the smoke tests from Step 5.3 to confirm the module still imports. If the body needs additional imports (`numpy as np`, `math`, etc.), add them at module top.
7. Commit: `git commit -m "Port legacy <name>.py body into analysis/<name>.py"`.

Note: because these analyses call `diffusion.p_sample_loop`, a real run requires either the data box or the fixture HDF5 writer from Phase 4 (`tests/fixtures/mini_hit.py`). The smoke test in Step 5.3 only verifies the module imports — actual invocation of `run(cfg, device)` is a manual verification on the data box and should be recorded in the PR description.

---

## Task 6: CLI `cli/analyze.py`

**Files:**
- Create: `src/diffusion_turb/cli/analyze.py`
- Create: `tests/test_cli_analyze.py`

- [ ] **Step 6.1: Implementation**

Create `src/diffusion_turb/cli/analyze.py`:

```python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from diffusion_turb.analysis import pdf as pdf_analysis
from diffusion_turb.analysis import phase_error as phase_error_analysis
from diffusion_turb.analysis import remove_one as remove_one_analysis
from diffusion_turb.analysis import reverse as reverse_analysis
from diffusion_turb.analysis import sparse as sparse_analysis
from diffusion_turb.analysis import two_point as two_point_analysis
from diffusion_turb.config.experiment import load_experiment_config

LOGGER = logging.getLogger(__name__)

_ANALYSES = ("pdf", "phase_error", "two_point", "remove_one", "reverse", "sparse")


def _run_dir(cfg) -> Path:
    return Path(cfg.paths.output_dir) / cfg.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a post-training analysis against a frozen run.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--analysis", choices=_ANALYSES, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-bins", type=int, default=100, help="PDF bin count (pdf only).")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_experiment_config(args.config)
    run_dir = _run_dir(cfg)
    artifact_path = run_dir / f"test_epoch_{args.epoch:04d}.pt"

    if args.analysis == "pdf":
        out = pdf_analysis.export_pdf_plt(artifact_path, run_dir, num_bins=args.num_bins)
        LOGGER.info("wrote %s", out)
    elif args.analysis == "phase_error":
        out = phase_error_analysis.export_phase_error_plt(artifact_path, run_dir)
        LOGGER.info("wrote %s", out)
    elif args.analysis == "two_point":
        out = two_point_analysis.export_two_point_plt(artifact_path, run_dir, cfg.data.data_res)
        LOGGER.info("wrote %s", out)
    elif args.analysis == "remove_one":
        remove_one_analysis.run(cfg, device=args.device)
        LOGGER.info("remove_one analysis complete; result saved inside run()")
    elif args.analysis == "reverse":
        reverse_analysis.run(cfg, device=args.device)
        LOGGER.info("reverse analysis complete; result saved inside run()")
    elif args.analysis == "sparse":
        sparse_analysis.run(cfg, device=args.device)
        LOGGER.info("sparse analysis complete; result saved inside run()")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6.2: CLI test**

Create `tests/test_cli_analyze.py`:

```python
import subprocess
import sys
from pathlib import Path

import torch
import yaml


def _minimal_artifact_run_dir(tmp_path: Path, data_res: int) -> tuple[Path, Path]:
    output_dir = tmp_path / "runs"
    run_dir = output_dir / "dummy"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prediction": torch.zeros(2, 2, data_res, data_res, dtype=torch.float64),
            "target": torch.zeros(2, 2, data_res, data_res, dtype=torch.float64),
            "corr_coeff": torch.ones(2, 2, dtype=torch.float64),
            "mse": torch.zeros(2, 2, dtype=torch.float64),
            "corr_avg": torch.ones(2, dtype=torch.float64),
            "mse_avg": torch.zeros(2, dtype=torch.float64),
            "target_enstrophy_spectrum_avg": torch.zeros(2, 3, dtype=torch.float64),
            "pred_enstrophy_spectrum_avg": torch.zeros(2, 3, dtype=torch.float64),
            "time_values": [0.0, 0.1],
        },
        run_dir / "test_epoch_0001.pt",
    )
    cfg_path = tmp_path / "dummy.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "name": "dummy",
        "legacy_sources": [],
        "paths": {"data_dir": "/nowhere", "output_dir": str(output_dir)},
        "data": {"data_res": data_res, "test_count": 2},
        "model": {},
        "diffusion": {},
        "train": {},
        "test": {"checkpoint_epoch": 1},
    }))
    return run_dir, cfg_path


def _run(cfg_path: Path, analysis: str) -> None:
    subprocess.run(
        [
            sys.executable, "-m", "diffusion_turb.cli.analyze",
            "--config", str(cfg_path),
            "--epoch", "1",
            "--analysis", analysis,
        ],
        check=True,
    )


def test_analyze_pdf_writes_plt(tmp_path):
    run_dir, cfg_path = _minimal_artifact_run_dir(tmp_path, data_res=4)
    _run(cfg_path, "pdf")
    plts = list(run_dir.glob("*avg_pdf.plt"))
    assert len(plts) == 1


def test_analyze_phase_error_writes_plt(tmp_path):
    run_dir, cfg_path = _minimal_artifact_run_dir(tmp_path, data_res=4)
    _run(cfg_path, "phase_error")
    plts = list(run_dir.glob("*avg_phase_error.plt"))
    assert len(plts) == 1


def test_analyze_two_point_writes_plt(tmp_path):
    run_dir, cfg_path = _minimal_artifact_run_dir(tmp_path, data_res=4)
    _run(cfg_path, "two_point")
    plts = list(run_dir.glob("*avg_two_point.plt"))
    assert len(plts) == 1
```

- [ ] **Step 6.3: Run**

```bash
pytest tests/test_cli_analyze.py -v
```

Expected: 3 passed. `remove_one`/`reverse`/`sparse` tests are not included because they need real model checkpoints — run them manually on the data box or add gated integration tests.

- [ ] **Step 6.4: Commit**

```bash
git add src/diffusion_turb/cli/analyze.py tests/test_cli_analyze.py
git commit -m "Add cli.analyze that dispatches PDF/phase-error/two-point analyses"
```

---

## Task 7: Update `CLAUDE.md`

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 7.1: Document the analysis CLI**

Under `## Commands`:

```markdown
- Run an analysis on a frozen run: `python -m diffusion_turb.cli.analyze --config <yaml> --epoch <N> --analysis pdf|phase_error|two_point|remove_one|reverse|sparse [--num-bins <n>]`.
```

Under `## Architecture`, add:

```markdown
- `analysis/` — post-training analyses consumed by `cli.analyze`. `pdf`,
  `phase_error`, and `two_point` are pure artifact consumers; `remove_one`,
  `reverse`, and `sparse` run model inference (ported from legacy scripts).
```

- [ ] **Step 7.2: Commit**

```bash
git add CLAUDE.md
git commit -m "Document cli.analyze and the analysis subpackage in CLAUDE.md"
```

---

## Task 8: End-of-refactor triage (optional tail commit)

Per **D3**, triage only happens once all analyses are ported. If after porting the user decides some are not worth keeping, delete them in a follow-up commit:

- [ ] **Step 8.1: Discuss with the user which analyses to drop (if any)**

Produce a short memo `docs/superpowers/notes/YYYY-MM-DD-analysis-triage.md` summarizing each analysis's scientific use, expected inputs, and current condition after the port. Do not delete code without explicit approval.

- [ ] **Step 8.2: If approved, delete modules and their tests**

```bash
git rm src/diffusion_turb/analysis/<name>.py tests/test_analysis_<name>.py
git commit -m "Drop <name> analysis after triage: <reason>"
```

---

## Task 9: Open PR

- [ ] **Step 9.1: Push + PR**

```bash
git push -u origin phase/7-analysis-port
gh pr create --title "Phase 7: port legacy analyses into src/diffusion_turb/analysis" --body "$(cat <<'EOF'
## Summary
- New `src/diffusion_turb/analysis/` package with six modules: pdf, phase_error, two_point (artifact-only) and remove_one, reverse, sparse (model-inference).
- New CLI `python -m diffusion_turb.cli.analyze`.
- Unit tests cover the artifact-only trio end-to-end; model-inference analyses have import smoke tests only (full runs need the data box).

Implements decision **D3** and the Phase 7 section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

## Test plan
- [ ] `pytest -v` green, including new `tests/test_analysis_*.py` and `tests/test_cli_analyze.py`.
- [ ] (Data box) Run each of remove_one/reverse/sparse against a trained baseline and inspect output `.plt` files.
- [ ] Triage follow-up memo: `docs/superpowers/notes/YYYY-MM-DD-analysis-triage.md`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Acceptance criteria (summary)

- `src/diffusion_turb/analysis/` has: `pdf.py`, `phase_error.py`, `two_point.py`, `remove_one.py`, `reverse.py`, `sparse.py`, `__init__.py`.
- Each module has at least an import/smoke test.
- `cli/analyze.py` dispatches all six and passes unit tests for the artifact-only trio.
- `CLAUDE.md` documents the CLI.
- PR opened against `main`.
- A triage memo is produced (even if the decision is "keep everything").
