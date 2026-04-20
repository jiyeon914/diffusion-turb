# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

This directory is the active refactor of `~/research/legacy/diffusion-turb-raw`, which is a
date-folder legacy tree of 2D HIT turbulence DDPM experiments. The refactor collapses those
folders into a single `diffusion_turb` package driven by YAML configs. Treat the legacy tree
as a read-only historical reference; do all refactor work here.

Strategy, legacy-family mapping, and migration status live in `docs/diffusion-turb-refactoring-plan.md`
and `docs/setup-status.md`. Config family layout and migration status is in `configs/README.md`.

## Environment

- Local refactor env: conda env `rs-diffusion-turb-py311` from `environment.dev.yml` (Python 3.11).
- `./.envrc` auto-activates that env via `direnv`.
- `environment.yml` is the study-environment snapshot and is not used for local dev.
- `torch`/`torchvision`/`torchaudio` are installed from the CUDA 12.9 PyTorch wheel index.
  GPU is optional: `tasks.baseline_forecasting.resolve_device` falls back to CPU with a warning.

## Commands

- Run tests: `pytest` (discovery is pinned to `tests/` via `pyproject.toml`).
- Run one test: `pytest tests/test_config_loading.py::test_load_t500_config`.
- Train an experiment: `python -m diffusion_turb.cli.train --config configs/<family>/<name>.yaml [--device cuda|cpu]`.
- Test an experiment: `python -m diffusion_turb.cli.test --config configs/<family>/<name>.yaml [--device cuda|cpu]`.
- Smoke-sized real-data runs: use `configs/smoke/*.yaml` (small `train_count`/`test_count`).

## Architecture

The package is `src/diffusion_turb` and is layered so a CLI call wires a config into a task,
which composes the model + diffusion + data stack:

- `config/experiment.py` — `ExperimentConfig` and sub-dataclasses (`PathsConfig`, `DataConfig`,
  `ModelConfig`, `DiffusionConfig`, `TrainConfig`, `TestConfig`) plus `load_experiment_config`.
  This schema is the contract for every YAML in `configs/`. Do not add a config that does not
  round-trip through this loader; legacy placeholder YAMLs were deliberately removed for this
  reason.
- `cli/train.py`, `cli/test.py` — thin `argparse` wrappers that load a config and dispatch to
  `tasks.baseline_forecasting.{train_baseline, test_baseline}`.
- `tasks/baseline_forecasting.py` — the only task currently migrated. Owns run directory layout
  (`<output_dir>/<cfg.name>/{checkpoints,training_metrics.csv,run_metadata.txt,preview_epoch_*.pt,
  test_epoch_*.pt,test_summary_epoch_*.txt}`), the training loop (AdamW + HuberLoss over predicted
  noise, per-epoch CSV metrics, periodic checkpointing with a preview sample), and the
  reconstruction/test pipeline.
- `data/hit.py` — loads 2D HIT HDF5 series (`<root>/<split> data/<split><i> 2D HIT n=... data.h5`),
  normalises by training RMS, and builds the forecasting `(cond_input, target)` loader by pairing
  each frame at `t` with the frame at `t + lead_time`. Module constants `DT=2.5e-3` and `K=20`
  encode the legacy sampling cadence used for `time_values` in test output.
- `diffusion/ddpm.py` — `BetaSchedule` (cosine schedule; the configured `beta_start`/`beta_end`
  act only as the lower/upper clip on the cosine betas, not as linear endpoints) + `Diffusion`
  (forward `q_sample`) + `ConditionalDiffusion` (reverse loop with three sampling parameterizations:
  `xt_eps` (default), `x0_eps`, `xt_x0`; `p_sample_loop` returns the full trajectory concatenated
  along the channel axis).
- `models/unet.py` — self-conditioned U-Net noise predictor.
- `eval/forecasting.py` — correlation/MSE and enstrophy spectrum metrics consumed by `test_baseline`.
- `utils/io.py` — `ensure_dir` and append-mode CSV helper used by the task layer.

### Config families (`configs/`)

Grouped by concept, not by legacy date. Active: `baseline/` (T=1000), `t500/` (T=500 variants,
including `nt40_scale_shift.yaml` as the current migration reference), `smoke/`. Reserved but
not yet runnable: `fdns/`, `superres/`. Each new config should list the legacy folder it replaces
in `legacy_sources`.

### Baseline test-path constraint

`test_baseline` requires `test.batch_size == data.test_count`. This preserves the legacy
timestep-major batching used to reconstruct the per-timestep prediction tensor; it raises
`ValueError` otherwise. Do not "fix" this by relaxing the check without also reworking the
batching + allocation in the test loop.

### Legacy snapshot directory

`baseline_nt40_scale_shift_t500/` is a verbatim copy of `20250402 nt40 scale shift T500` kept as a
migration reference. It is not the canonical baseline — the canonical baseline family maps to
`configs/baseline/`. The `*.pt`/`*.h5` patterns in `.gitignore` mean run artifacts under configured
`output_dir`s are not meant to be committed.

## Git workflow

- `main` is the default branch; do not push to it directly.
- Every change goes on its own work branch pushed with `git push -u origin <branch>` and merged via
  a GitHub pull request into `main`.
- Delete merged branches from both local and remote after merge (see `docs/git-workflow.md` for the
  remote-adoption and archive flow that was used when this tree was merged into an existing repo).
