# Phase 3 — Export Subpackage + Config Cleanup

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the "separate side effects from core training" phase by (a) removing dead config fields, (b) introducing a new `diffusion_turb/export/` subpackage + `cli/export.py` CLI that reads existing `.pt`/`.csv` artifacts and emits legacy-format `.plt` Tecplot files on demand, and (c) locking down the artifact contract used by `test_baseline`.

**Architecture:** Train/test loops continue to write only `.pt` + `.csv` + a short `.txt` summary. The new `export/` subpackage is a pure consumer of those artifacts — it never touches the model or the data. A single CLI with a `--what` switch dispatches to per-artifact exporters. The CLI takes the same `--config` flag as train/test so it can resolve the run directory.

**Tech Stack:** Python 3.11, PyTorch 2.8 (for `torch.load`), `pyyaml`, pytest, `h5py` (only for fixture checks). No new runtime deps.

**Spec references:** Decision **D4** and the "Phase 3 (completion)" section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`. Also removes dead fields called out in the spec's "Dead fields (cleanup)" note.

**Prerequisite:** Phase 2-revisit merged to `main`.

---

## Preflight

- [ ] **Step 0: Branch from main**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/3-export-and-cleanup
```

---

## Task 1: Remove dead config fields

**Files:**
- Modify: `src/diffusion_turb/config/experiment.py`
- Modify: `tests/test_config_loading.py`

- [ ] **Step 1.1: Write failing test that the fields are gone**

Append to `tests/test_config_loading.py`:

```python
from dataclasses import fields as dc_fields

from diffusion_turb.config.experiment import TestConfig, TrainConfig


def test_dead_train_fields_removed():
    names = {f.name for f in dc_fields(TrainConfig)}
    assert "summary" not in names


def test_dead_test_fields_removed():
    names = {f.name for f in dc_fields(TestConfig)}
    assert "export_predictions" not in names
    assert "export_first_n_cases" not in names
```

- [ ] **Step 1.2: Run tests, see them fail**

```bash
pytest tests/test_config_loading.py::test_dead_train_fields_removed tests/test_config_loading.py::test_dead_test_fields_removed -v
```

Expected: 2 failed.

- [ ] **Step 1.3: Remove the fields**

In `src/diffusion_turb/config/experiment.py`:

Replace:

```python
@dataclass(slots=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    lr: float = 9e-5
    checkpoint_every: int = 25
    summary: bool = True
```

with:

```python
@dataclass(slots=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    lr: float = 9e-5
    checkpoint_every: int = 25
```

Replace:

```python
@dataclass(slots=True)
class TestConfig:
    checkpoint_epoch: int = 100
    batch_size: int | None = None
    export_predictions: bool = False
    export_first_n_cases: int = 2
```

with:

```python
@dataclass(slots=True)
class TestConfig:
    checkpoint_epoch: int = 100
    batch_size: int | None = None
```

- [ ] **Step 1.4: Run full test suite**

```bash
pytest -v
```

Expected: all pass (no existing config references the removed fields — they were never wired into code).

- [ ] **Step 1.5: Commit**

```bash
git add src/diffusion_turb/config/experiment.py tests/test_config_loading.py
git commit -m "Remove dead config fields TrainConfig.summary and TestConfig.export_*"
```

---

## Task 2: Pin the `test_epoch_*.pt` artifact contract as a test

**Files:**
- Create: `tests/test_artifact_contract.py`

The goal of this task is to make the `.pt` file schema a tested contract so the export subpackage can rely on it.

- [ ] **Step 2.1: Write the contract test using an in-memory fixture**

Create `tests/test_artifact_contract.py`:

```python
"""Pin the schema of test_epoch_*.pt so export code can rely on it."""

import torch


EXPECTED_KEYS = {
    "prediction",
    "target",
    "corr_coeff",
    "mse",
    "corr_avg",
    "mse_avg",
    "target_enstrophy_spectrum_avg",
    "pred_enstrophy_spectrum_avg",
    "time_values",
}


def _minimal_artifact(num_test=2, seq_len_plus1=3, data_res=8, k_bins=5):
    prediction = torch.randn(num_test, seq_len_plus1, data_res, data_res, dtype=torch.float64)
    target = torch.randn(num_test, seq_len_plus1, data_res, data_res, dtype=torch.float64)
    corr = torch.ones(num_test, seq_len_plus1, dtype=torch.float64)
    mse = torch.zeros(num_test, seq_len_plus1, dtype=torch.float64)
    spec = torch.ones(seq_len_plus1, k_bins, dtype=torch.float64)
    return {
        "prediction": prediction,
        "target": target,
        "corr_coeff": corr,
        "mse": mse,
        "corr_avg": corr.mean(dim=0),
        "mse_avg": mse.mean(dim=0),
        "target_enstrophy_spectrum_avg": spec,
        "pred_enstrophy_spectrum_avg": spec,
        "time_values": [0.1 * i for i in range(seq_len_plus1)],
    }


def test_minimal_artifact_has_required_keys():
    artifact = _minimal_artifact()
    assert set(artifact.keys()) == EXPECTED_KEYS


def test_artifact_round_trip(tmp_path):
    artifact = _minimal_artifact()
    path = tmp_path / "test_epoch_0001.pt"
    torch.save(artifact, path)
    reloaded = torch.load(path, map_location="cpu", weights_only=False)
    assert set(reloaded.keys()) == EXPECTED_KEYS
    assert reloaded["prediction"].shape == artifact["prediction"].shape
```

- [ ] **Step 2.2: Run the test**

```bash
pytest tests/test_artifact_contract.py -v
```

Expected: 2 passed.

- [ ] **Step 2.3: Commit**

```bash
git add tests/test_artifact_contract.py
git commit -m "Pin test_epoch_*.pt artifact schema as a contract test"
```

---

## Task 3: `export/forecasting.py` — predictions `.plt`

**Files:**
- Create: `src/diffusion_turb/export/__init__.py`
- Create: `src/diffusion_turb/export/forecasting.py`
- Create: `tests/test_export_forecasting.py`

Legacy Tecplot format reference (from `baseline_nt40_scale_shift_t500/test.py`):

```
VARIABLES="x/pi","y/pi","x0_sampled","target"
Zone T="T=0.5000" I=128 J=128
<trans[i]/pi> <longi[j]/pi> <predict[case, q, j, i]> <tar[case, q, j, i]>
```

Spatial grid: `trans = torch.linspace(0, 2*pi, nx+1, dtype=float64)`, same for `longi`. Note the grid has `nx+1` points, but inner loops iterate `range(nx)` — i.e., the file uses `trans[0..nx-1]` and `longi[0..ny-1]`.

- [ ] **Step 3.1: Write a failing predictions-export test**

Create `tests/test_export_forecasting.py`:

```python
import math

import pytest
import torch

from diffusion_turb.export.forecasting import export_predictions_plt


def _artifact(data_res=4, seq_len_plus1=2, num_test=3):
    return {
        "prediction": torch.arange(num_test * seq_len_plus1 * data_res * data_res, dtype=torch.float64)
            .reshape(num_test, seq_len_plus1, data_res, data_res),
        "target": torch.zeros(num_test, seq_len_plus1, data_res, data_res, dtype=torch.float64),
        "time_values": [0.1, 0.2],
    }


def test_export_predictions_plt_writes_expected_header(tmp_path):
    artifact_path = tmp_path / "test_epoch_0001.pt"
    torch.save(_artifact(), artifact_path)

    out_path = export_predictions_plt(
        artifact_path=artifact_path,
        out_dir=tmp_path,
        data_res=4,
        case_index=0,
    )

    assert out_path.exists()
    text = out_path.read_text()
    assert text.startswith('VARIABLES="x/pi","y/pi","x0_sampled","target"\n')
    # Two timesteps → two Zone blocks.
    assert text.count("Zone T=") == 2
    # Each zone produces 4*4 = 16 data rows. Plus 1 VARIABLES line + 2 Zone lines.
    assert len(text.strip().splitlines()) == 1 + 2 * (1 + 16)


def test_export_predictions_plt_emits_correct_coords(tmp_path):
    artifact_path = tmp_path / "test_epoch_0001.pt"
    torch.save(_artifact(), artifact_path)

    out_path = export_predictions_plt(
        artifact_path=artifact_path,
        out_dir=tmp_path,
        data_res=4,
        case_index=0,
    )
    lines = out_path.read_text().splitlines()
    # First data line of the first zone: trans[0]/pi = 0, longi[0]/pi = 0.
    first_data = lines[2].split()
    assert float(first_data[0]) == pytest.approx(0.0)
    assert float(first_data[1]) == pytest.approx(0.0)
    # Last data line within the first zone (row 3, col 3): trans[3]/pi = 1.5, longi[3]/pi = 1.5
    last_data = lines[2 + 15].split()
    assert float(last_data[0]) == pytest.approx(1.5, rel=1e-6)
    assert float(last_data[1]) == pytest.approx(1.5, rel=1e-6)


def test_export_predictions_plt_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        export_predictions_plt(
            artifact_path=tmp_path / "does-not-exist.pt",
            out_dir=tmp_path,
            data_res=4,
            case_index=0,
        )
```

- [ ] **Step 3.2: Run tests, see them fail**

```bash
pytest tests/test_export_forecasting.py -v
```

Expected: `ModuleNotFoundError` (module does not exist yet).

- [ ] **Step 3.3: Implement the export subpackage**

Create `src/diffusion_turb/export/__init__.py`:

```python
"""On-demand Tecplot `.plt` exporters for run artifacts."""

from diffusion_turb.export.forecasting import (
    export_predictions_plt,
    export_metrics_plt,
    export_spectrum_plt,
)

__all__ = [
    "export_predictions_plt",
    "export_metrics_plt",
    "export_spectrum_plt",
]
```

Create `src/diffusion_turb/export/forecasting.py`:

```python
from __future__ import annotations

import math
from pathlib import Path

import torch


def _spatial_grid(data_res: int) -> tuple[list[float], list[float]]:
    pi = math.pi
    # Legacy used `linspace(0, 2*pi, n+1)` and iterated `range(n)`, so we slice.
    grid = torch.linspace(0.0, 2 * pi, data_res + 1, dtype=torch.float64)[:data_res]
    normalized = (grid / pi).tolist()
    return normalized, normalized


def _load_artifact(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def export_predictions_plt(
    *,
    artifact_path: Path,
    out_dir: Path,
    data_res: int,
    case_index: int,
) -> Path:
    """Write a Tecplot `.plt` with per-timestep prediction + target for one test case.

    The layout matches legacy `{run_name} {sample_mode} test{N}.plt` output.
    """
    artifact = _load_artifact(artifact_path)
    prediction = artifact["prediction"]
    target = artifact["target"]
    time_values = artifact["time_values"]

    num_test, seq_len_plus1, ny, nx = prediction.shape
    if not (0 <= case_index < num_test):
        raise IndexError(f"case_index {case_index} out of range (num_test={num_test})")
    if nx != data_res or ny != data_res:
        raise ValueError(
            f"data_res mismatch: artifact says ({ny},{nx}), caller passed {data_res}"
        )

    xs, ys = _spatial_grid(data_res)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_path.stem  # e.g. "test_epoch_0100"
    out_path = out_dir / f"{stem}_case{case_index:04d}_predictions.plt"

    with out_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="x/pi","y/pi","x0_sampled","target"\n')
        for q in range(seq_len_plus1):
            handle.write(f'Zone T="T={time_values[q]:.4f}" I={nx} J={ny}\n')
            for j in range(ny):
                for i in range(nx):
                    handle.write(
                        f"{xs[i]} {ys[j]} "
                        f"{float(prediction[case_index, q, j, i])} "
                        f"{float(target[case_index, q, j, i])}\n"
                    )
    return out_path


def export_metrics_plt(
    *,
    artifact_path: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write two `.plt` files: averaged correlation coefficient and averaged MSE vs time."""
    artifact = _load_artifact(artifact_path)
    corr_avg = artifact["corr_avg"]
    mse_avg = artifact["mse_avg"]
    time_values = artifact["time_values"]

    if len(time_values) != corr_avg.shape[0]:
        raise ValueError("time_values length does not match corr_avg length")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_path.stem

    corr_path = out_dir / f"{stem}_avg_corr.plt"
    mse_path = out_dir / f"{stem}_avg_mse.plt"

    with corr_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="t","Corr_Coef"\n')
        handle.write('ZONE T="correlation coefficient"\n')
        for t, value in zip(time_values, corr_avg.tolist()):
            handle.write(f"{t:.2f} {value:.10f}\n")

    with mse_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="t","MSE"\n')
        handle.write('ZONE T="Mean Square Error"\n')
        for t, value in zip(time_values, mse_avg.tolist()):
            handle.write(f"{t:.2f} {value:.10f}\n")

    return corr_path, mse_path


def export_spectrum_plt(
    *,
    artifact_path: Path,
    out_dir: Path,
) -> Path:
    """Write a `.plt` with target and predicted enstrophy spectra per timestep."""
    artifact = _load_artifact(artifact_path)
    target_spec = artifact["target_enstrophy_spectrum_avg"]
    pred_spec = artifact["pred_enstrophy_spectrum_avg"]
    time_values = artifact["time_values"]

    seq_len_plus1, k_bins = target_spec.shape
    if pred_spec.shape != target_spec.shape:
        raise ValueError("target and prediction spectra shape mismatch")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = artifact_path.stem
    out_path = out_dir / f"{stem}_enstrophy_spectrum.plt"

    with out_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="k","DNS","pred"\n')
        for q in range(seq_len_plus1):
            handle.write(f'ZONE T="T={time_values[q]:.4f}"\n')
            for k in range(k_bins):
                handle.write(
                    f"{k} {float(target_spec[q, k]):.12f} {float(pred_spec[q, k]):.12f}\n"
                )
    return out_path
```

- [ ] **Step 3.4: Run predictions tests, see them pass**

```bash
pytest tests/test_export_forecasting.py -v
```

Expected: 3 passed.

- [ ] **Step 3.5: Add tests for `export_metrics_plt` and `export_spectrum_plt`**

Append to `tests/test_export_forecasting.py`:

```python
from diffusion_turb.export.forecasting import export_metrics_plt, export_spectrum_plt


def _artifact_with_metrics(seq_len_plus1=2, k_bins=3):
    return {
        "corr_avg": torch.tensor([0.9, 0.8], dtype=torch.float64),
        "mse_avg": torch.tensor([0.01, 0.02], dtype=torch.float64),
        "target_enstrophy_spectrum_avg": torch.arange(
            seq_len_plus1 * k_bins, dtype=torch.float64
        ).reshape(seq_len_plus1, k_bins),
        "pred_enstrophy_spectrum_avg": torch.arange(
            seq_len_plus1 * k_bins, dtype=torch.float64
        ).reshape(seq_len_plus1, k_bins)
        + 0.5,
        "time_values": [0.1, 0.2],
    }


def test_export_metrics_plt_produces_two_files(tmp_path):
    artifact_path = tmp_path / "test_epoch_0001.pt"
    torch.save(_artifact_with_metrics(), artifact_path)

    corr_path, mse_path = export_metrics_plt(
        artifact_path=artifact_path,
        out_dir=tmp_path,
    )
    assert corr_path.exists()
    assert mse_path.exists()
    assert 'VARIABLES="t","Corr_Coef"' in corr_path.read_text()
    assert 'VARIABLES="t","MSE"' in mse_path.read_text()


def test_export_spectrum_plt_has_one_zone_per_timestep(tmp_path):
    artifact_path = tmp_path / "test_epoch_0001.pt"
    torch.save(_artifact_with_metrics(), artifact_path)

    out_path = export_spectrum_plt(artifact_path=artifact_path, out_dir=tmp_path)
    text = out_path.read_text()
    assert text.count("ZONE T=") == 2
    assert 'VARIABLES="k","DNS","pred"' in text
```

- [ ] **Step 3.6: Run the expanded tests**

```bash
pytest tests/test_export_forecasting.py -v
```

Expected: 5 passed.

- [ ] **Step 3.7: Commit**

```bash
git add src/diffusion_turb/export/ tests/test_export_forecasting.py
git commit -m "Add diffusion_turb.export subpackage for on-demand Tecplot .plt output"
```

---

## Task 4: `export/training.py` — training MSE from CSV

**Files:**
- Create: `src/diffusion_turb/export/training.py`
- Modify: `src/diffusion_turb/export/__init__.py`
- Create: `tests/test_export_training.py`

Legacy format (from `baseline_nt40_scale_shift_t500/train.py`):

```
VARIABLES="epoch","Training MSE"
Zone T="MSE"
0 0.1234567890
1 0.0987654321
...
```

- [ ] **Step 4.1: Write failing test**

Create `tests/test_export_training.py`:

```python
from pathlib import Path

import pytest

from diffusion_turb.export.training import export_training_metrics_plt


def _write_csv(path: Path, rows: list[tuple[int, float]]) -> None:
    lines = ["epoch,loss"]
    lines.extend(f"{epoch},{loss:.10f}" for epoch, loss in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_export_training_metrics_writes_plt(tmp_path):
    csv_path = tmp_path / "training_metrics.csv"
    _write_csv(csv_path, [(1, 0.5), (2, 0.4)])

    out_path = export_training_metrics_plt(csv_path=csv_path, out_dir=tmp_path)

    text = out_path.read_text()
    assert text.startswith('VARIABLES="epoch","Training MSE"\n')
    assert 'Zone T="MSE"' in text
    assert "1 0.5000000000" in text
    assert "2 0.4000000000" in text


def test_export_training_metrics_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        export_training_metrics_plt(csv_path=tmp_path / "no.csv", out_dir=tmp_path)
```

- [ ] **Step 4.2: Run, see it fail**

```bash
pytest tests/test_export_training.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 4.3: Implement**

Create `src/diffusion_turb/export/training.py`:

```python
from __future__ import annotations

import csv
from pathlib import Path


def export_training_metrics_plt(*, csv_path: Path, out_dir: Path) -> Path:
    """Write a Tecplot `.plt` file equivalent to the legacy 'training MSE.plt'."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"training_metrics.csv not found: {csv_path}")

    rows: list[tuple[int, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append((int(row["epoch"]), float(row["loss"])))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "training_metrics.plt"
    with out_path.open("w", encoding="utf-8") as handle:
        handle.write('VARIABLES="epoch","Training MSE"\n')
        handle.write('Zone T="MSE"\n')
        for epoch, loss in rows:
            handle.write(f"{epoch} {loss:.10f}\n")
    return out_path
```

Update `src/diffusion_turb/export/__init__.py`:

```python
"""On-demand Tecplot `.plt` exporters for run artifacts."""

from diffusion_turb.export.forecasting import (
    export_predictions_plt,
    export_metrics_plt,
    export_spectrum_plt,
)
from diffusion_turb.export.training import export_training_metrics_plt

__all__ = [
    "export_predictions_plt",
    "export_metrics_plt",
    "export_spectrum_plt",
    "export_training_metrics_plt",
]
```

- [ ] **Step 4.4: Run, see it pass**

```bash
pytest tests/test_export_training.py -v
```

Expected: 2 passed.

- [ ] **Step 4.5: Commit**

```bash
git add src/diffusion_turb/export/training.py src/diffusion_turb/export/__init__.py tests/test_export_training.py
git commit -m "Add training-metrics .plt exporter"
```

---

## Task 5: `cli/export.py` CLI

**Files:**
- Create: `src/diffusion_turb/cli/export.py`
- Create: `tests/test_cli_export.py`

- [ ] **Step 5.1: Write failing CLI test**

Create `tests/test_cli_export.py`:

```python
import subprocess
import sys
from pathlib import Path

import torch
import yaml


def _write_config(path: Path, name: str, output_dir: Path, data_res: int) -> None:
    cfg = {
        "name": name,
        "legacy_sources": [],
        "paths": {"data_dir": "/nowhere", "output_dir": str(output_dir)},
        "data": {"data_res": data_res, "test_count": 2},
        "model": {},
        "diffusion": {},
        "train": {},
        "test": {"checkpoint_epoch": 1},
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _write_artifact(dir_: Path, data_res: int) -> None:
    dir_.mkdir(parents=True, exist_ok=True)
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
            "time_values": [0.1, 0.2],
        },
        dir_ / "test_epoch_0001.pt",
    )
    (dir_ / "training_metrics.csv").write_text("epoch,loss\n1,0.1\n", encoding="utf-8")


def test_export_all(tmp_path):
    output_dir = tmp_path / "runs"
    run_dir = output_dir / "dummy"
    _write_artifact(run_dir, data_res=4)
    config_path = tmp_path / "dummy.yaml"
    _write_config(config_path, "dummy", output_dir, data_res=4)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "diffusion_turb.cli.export",
            "--config",
            str(config_path),
            "--epoch",
            "1",
            "--what",
            "all",
        ],
        check=True,
    )

    # predictions for default case index 0
    assert (run_dir / "test_epoch_0001_case0000_predictions.plt").exists()
    assert (run_dir / "test_epoch_0001_avg_corr.plt").exists()
    assert (run_dir / "test_epoch_0001_avg_mse.plt").exists()
    assert (run_dir / "test_epoch_0001_enstrophy_spectrum.plt").exists()
    assert (run_dir / "training_metrics.plt").exists()
```

- [ ] **Step 5.2: Run, see it fail**

```bash
pytest tests/test_cli_export.py -v
```

Expected: `ModuleNotFoundError` from the subprocess.

- [ ] **Step 5.3: Implement the CLI**

Create `src/diffusion_turb/cli/export.py`:

```python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from diffusion_turb.config.experiment import load_experiment_config
from diffusion_turb.export.forecasting import (
    export_metrics_plt,
    export_predictions_plt,
    export_spectrum_plt,
)
from diffusion_turb.export.training import export_training_metrics_plt

LOGGER = logging.getLogger(__name__)

_CHOICES = ("predictions", "metrics", "spectrum", "training", "all")


def _run_dir(cfg) -> Path:
    return Path(cfg.paths.output_dir) / cfg.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert diffusion-turb run artifacts to Tecplot .plt files.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML used for the run.")
    parser.add_argument("--epoch", type=int, required=True, help="Checkpoint epoch whose artifacts to convert.")
    parser.add_argument("--what", choices=_CHOICES, default="all")
    parser.add_argument("--case-index", type=int, default=0, help="Test case index for predictions export.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s: %(message)s",
        level=getattr(logging, args.log_level.upper()),
    )
    cfg = load_experiment_config(args.config)
    run_dir = _run_dir(cfg)
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory does not exist: {run_dir}")

    artifact_path = run_dir / f"test_epoch_{args.epoch:04d}.pt"
    csv_path = run_dir / "training_metrics.csv"

    steps = (args.what,) if args.what != "all" else ("predictions", "metrics", "spectrum", "training")

    for step in steps:
        if step == "predictions":
            out = export_predictions_plt(
                artifact_path=artifact_path,
                out_dir=run_dir,
                data_res=cfg.data.data_res,
                case_index=args.case_index,
            )
            LOGGER.info("wrote %s", out)
        elif step == "metrics":
            corr_path, mse_path = export_metrics_plt(artifact_path=artifact_path, out_dir=run_dir)
            LOGGER.info("wrote %s and %s", corr_path, mse_path)
        elif step == "spectrum":
            out = export_spectrum_plt(artifact_path=artifact_path, out_dir=run_dir)
            LOGGER.info("wrote %s", out)
        elif step == "training":
            out = export_training_metrics_plt(csv_path=csv_path, out_dir=run_dir)
            LOGGER.info("wrote %s", out)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5.4: Run CLI test, see it pass**

```bash
pytest tests/test_cli_export.py -v
```

Expected: 1 passed.

- [ ] **Step 5.5: Commit**

```bash
git add src/diffusion_turb/cli/export.py tests/test_cli_export.py
git commit -m "Add cli.export entrypoint that writes .plt artifacts on demand"
```

---

## Task 6: Tidy `test_baseline` error message

The spec permits either relaxing or keeping fatal the `test.batch_size == test_count` constraint. This plan keeps it fatal (safer) but rewords the error to point at the spec's artifact-contract reason.

**Files:**
- Modify: `src/diffusion_turb/tasks/baseline_forecasting.py`

- [ ] **Step 6.1: Replace the existing check**

In `src/diffusion_turb/tasks/baseline_forecasting.py`, find:

```python
    if batch_size != cfg.data.test_count:
        raise ValueError("Baseline test path expects test.batch_size to equal data.test_count for timestep-aligned reconstruction.")
```

Replace with:

```python
    if batch_size != cfg.data.test_count:
        raise ValueError(
            "test.batch_size must equal data.test_count: the reconstruction "
            "loop uses the batch index as the timestep index, and a different "
            "batch size would break the artifact contract pinned by "
            "tests/test_artifact_contract.py."
        )
```

- [ ] **Step 6.2: Run tests**

```bash
pytest -v
```

Expected: all pass.

- [ ] **Step 6.3: Commit**

```bash
git add src/diffusion_turb/tasks/baseline_forecasting.py
git commit -m "Expand test.batch_size mismatch error to cite the artifact contract"
```

---

## Task 7: Update `CLAUDE.md` to document the export workflow

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 7.1: Append an export command to the Commands section**

In `CLAUDE.md`, under `## Commands`, after the "Test an experiment" bullet, add:

```markdown
- Export `.plt` artifacts from a completed run: `python -m diffusion_turb.cli.export --config configs/<family>/<name>.yaml --epoch <N> --what predictions|metrics|spectrum|training|all [--case-index <i>]`.
```

Also add a short paragraph under `## Architecture` mentioning that the new subpackage `src/diffusion_turb/export/` is consumer-only and never modifies model or data state.

- [ ] **Step 7.2: Commit**

```bash
git add CLAUDE.md
git commit -m "Document cli.export usage and the export subpackage in CLAUDE.md"
```

---

## Task 8: Open PR

- [ ] **Step 8.1: Push branch**

```bash
git push -u origin phase/3-export-and-cleanup
```

- [ ] **Step 8.2: Open PR**

```bash
gh pr create --title "Phase 3: on-demand export subpackage and dead-config cleanup" --body "$(cat <<'EOF'
## Summary
- Removes dead config fields (`TrainConfig.summary`, `TestConfig.export_predictions`, `TestConfig.export_first_n_cases`).
- Pins the `test_epoch_*.pt` schema as a contract test.
- Introduces `src/diffusion_turb/export/` (`forecasting.py`, `training.py`) and the `python -m diffusion_turb.cli.export` CLI.
- Rewords the `test.batch_size == test_count` error to cite the artifact contract.
- Updates `CLAUDE.md` with the export command.

Implements decision **D4** and the "Phase 3 (completion)" section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

## Test plan
- [ ] `pytest -v` green, including new `tests/test_export_forecasting.py`, `tests/test_export_training.py`, `tests/test_cli_export.py`, `tests/test_artifact_contract.py`.
- [ ] (GPU box) Run baseline smoke end-to-end, then export with `python -m diffusion_turb.cli.export --config configs/smoke/baseline_nt10.yaml --epoch 1 --what all` and sanity-check one `.plt` file by opening in Tecplot or diffing against a legacy run.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Acceptance criteria (summary)

- Dead config fields removed.
- `src/diffusion_turb/export/` subpackage + `cli.export` exists and is covered by unit tests.
- Artifact contract is pinned by `tests/test_artifact_contract.py`.
- `CLAUDE.md` documents the new CLI.
- `pytest` green.
- PR opened against `main`.
