# Phase 3~7 Refactor — Design Spec

Date: 2026-04-19
Branch: `plan/phase3-7-design`
Successor to: `docs/diffusion-turb-refactoring-plan.md` (original Phases 3–7)

## Goal

Redefine Phases 3–7 of the diffusion-turb refactor with explicit module/config changes, acceptance criteria, and inter-phase dependencies. Resolve the architecture mismatch identified on 2026-04-18 (current UNet is FiLM scale-shift; `configs/baseline/` and most of `configs/t500/` declare `legacy_sources` that used shift-only conditioning).

Scope: design only. This doc does not modify code or the legacy tree, and does not rewrite `docs/diffusion-turb-refactoring-plan.md` — the plan becomes a historical document; this spec supersedes its Phase 3–7 sections.

## Decisions locked in (2026-04-19)

| ID | Decision | Consequence |
|----|----------|-------------|
| D1 | `ModelConfig.time_conditioning: "shift" \| "scale_shift"` variant. Both modes coexist. | `configs/baseline/*` and `configs/t500/nt{10,20,40,80,120,160}` use `"shift"` (matches legacy `20240912` / `20250110`). `configs/t500/nt40_scale_shift` uses `"scale_shift"`. Default = `"scale_shift"` to preserve current code behavior. |
| D2 | DDIM sampler = deferred port. Config-selectable later. | Keep `DiffusionConfig.sampling_timesteps` / `ddim_eta` fields. Do not remove. |
| D3 | Analysis scripts default-kept; triage only at end of refactor. | Phase 7 ports legacy `remove_one` / `reverse` / `sparse` / PDF / phase-error / two-point correlation into the package. Drop-decision pass is the last step before shipping. |
| D4 | Export is an on-demand subpackage. Training never writes `.plt`. | New `diffusion_turb/export/` + `cli/export.py`. Reads `.pt`/CSV artifacts after the fact; produces `.plt` Tecplot files on flag. |
| D5 | Regression guardrail, two tiers. | Tier 1 (now) = smoke config end-to-end pass. Tier 2 (once a full-resolution full-epoch case runs successfully) = frozen-seed numeric parity vs small legacy reference output. Tier 2 becomes acceptance bar retroactively for Phase 2 and Phase 5 under `"shift"` mode. |
| D6 | Phase 4 data-mode = separate loader modules + small shared ops module. | `data/hit.py` stays raw. New `data/hit_filtered.py` for fDNS and scale-decomposition. New `data/spectral_ops.py` for pure-function primitives shared with superres. |
| D7 | Phase 6 superres = shallow task split + primitive extraction. | New `tasks/superres_forecasting.py` imports helpers from `baseline_forecasting.py`. Promote to `tasks/_common.py` later when a third task arrives. |

## Module-level changes

### Config (`src/diffusion_turb/config/experiment.py`)

Additions:

- `ModelConfig.time_conditioning: str = "scale_shift"` — values `"shift"` | `"scale_shift"`.
- `DataConfig.data_mode: str = "raw"` — forecasting-task data variant. Values `"raw"` | `"spectral_cutoff"` | `"scale_decomposition"`. Read by `baseline_forecasting`.
- `DataConfig.superres_mode: str | None = None` — superres-task conditioning. Values `"coarse"` | `"upsample"` | `"spectral_cutoff"`. Read by `superres_forecasting` only; ignored by baseline.
- `DataConfig.cutoff_k: int | None = None` — required when `data_mode == "spectral_cutoff"` or `superres_mode == "spectral_cutoff"`.
- `DataConfig.band: str | None = None` — values `"large"` | `"intermed"` | `"small"`, required when `data_mode == "scale_decomposition"`.
- `DataConfig.scale: int | None = None` — coarsening factor, required when `superres_mode ∈ {"coarse", "upsample"}`.
- `TestConfig.inference_mode: str = "default"` — values `"default"` (baseline timestep-aligned reconstruction) | `"recursive"` | `"one_step"`.

Removals (dead fields, D2 note applies only to DDIM fields):

- `TrainConfig.summary`
- `TestConfig.export_predictions`
- `TestConfig.export_first_n_cases`

Validation: `load_experiment_config` raises `ValueError` when mode-specific params are missing for their mode (e.g., `data_mode == "spectral_cutoff"` without `cutoff_k`).

### Models (`src/diffusion_turb/models/unet.py`)

Add `time_conditioning` parameter to `UNet.__init__`, thread into `ResnetBlock`. `ResnetBlock` grows one branch:

- `"scale_shift"` (current behavior, default): `Linear(time_emb_dim, out_channels * 2)`, FiLM `x * (scale + 1) + shift`.
- `"shift"` (legacy): `Linear(time_emb_dim, out_channels)`, additive `h = block1(x) + time_emb`.

The two branches differ only in two lines of `ResnetBlock`. No new class. Unit test: `tests/test_unet_time_conditioning.py` constructs both variants and asserts parameter count and one forward pass shape.

### Diffusion (`src/diffusion_turb/diffusion/ddpm.py`)

No structural change in this spec. `ConditionalDiffusion.p_sample_loop` continues to do full-step DDPM. `sampling_timesteps` / `ddim_eta` remain stored but unused until Phase 8 (DDIM port).

### Data

Current: `data/hit.py` (raw HIT + forecasting batcher).

Additions:

- `data/spectral_ops.py` — pure functions. No state, no dependency on `DataConfig`.
  - `spectral_cut_off(data, cutoff_k)`
  - `scale_decomposition(data, band)` — band ∈ {`"large"`, `"intermed"`, `"small"`}
  - `coarse_graining(data, scale)`
  - `upsample_spatial_dims(data, ratio)`
  - Internally computes wavenumber grid from data shape (no module-level globals).
- `data/hit_filtered.py` — fDNS and scale-decomposition loaders.
  - `load_fdns_splits(root, cfg) -> (train, val, test, scaling1, scaling2)` — pipeline: HDF5 read → RMS normalize → `spectral_cut_off(cfg.cutoff_k)` → RMS normalize.
  - `load_scale_decomposition_splits(root, cfg) -> (train, val, test, scaling1, scaling2)` — same but with `scale_decomposition(cfg.band)`.
  - Shares HDF5-read helper with `hit.py` via a small internal helper `_read_raw_split` (factored out of the current `_load_split`) to avoid copy-paste.
- `data/hit_superres.py` — superres conditioning loaders.
  - `load_superres_splits(root, cfg)` — branches on `cfg.data.superres_mode`. Uses primitives from `spectral_ops`.
  - Returns a `(cond_field, target_field)` pairing where `cond_field` is the coarse/upsampled/filtered version of `target_field`.

Loader selection is **per-task**, not global:

- `baseline_forecasting` reads `cfg.data.data_mode`. When `"raw"` it calls `hit.load_forecasting_splits`; when `"spectral_cutoff"` or `"scale_decomposition"` it calls the corresponding function in `hit_filtered.py`.
- `superres_forecasting` reads `cfg.data.superres_mode` and calls `hit_superres.load_superres_splits`.

Rationale: return signatures differ between tasks (baseline returns one scaling; fDNS two; superres returns paired cond/target). A single global dispatcher would have to unify those, which adds more shape handling than it removes.

### Tasks

Current: `tasks/baseline_forecasting.py`.

Additions (Phase 6):

- `tasks/superres_forecasting.py` — imports `resolve_device`, `build_model`, `build_diffusion`, `_experiment_dir`, `_checkpoint_path`, `_checkpoint_dir` from `baseline_forecasting`. Defines `train_superres` and `test_superres`. `test_superres` dispatches on `cfg.test.inference_mode` between `_test_recursive` and `_test_one_step`.
- If/when a third task lands, move the shared helpers into `tasks/_common.py` (deferred per D7).

`test_baseline` changes (Phase 3 completion): strip any file I/O unrelated to `torch.save` of the result dict. Remove the hard `test.batch_size == test_count` check once the reconstruction loop is rewritten to be batch-agnostic. (Not critical — the timestep-major reconstruction can stay; but the check should move from fatal to a warning if batch_size differs, as long as the indexing is parameterized.) Decide in implementation; spec permits either option.

### Export (Phase 3 core)

New subpackage `src/diffusion_turb/export/`:

- `export/forecasting.py` — `export_predictions_plt(run_dir, epoch)`, `export_metrics_plt(run_dir, epoch)`, `export_spectrum_plt(run_dir, epoch)`. Each reads `test_epoch_{epoch:04d}.pt` (and/or `training_metrics.csv`) and writes Tecplot `.plt` files next to them. Format matches legacy `.plt` output exactly — regression test compares byte-for-byte or line-for-line against a frozen reference.
- `export/__init__.py` — re-exports the public functions.
- `cli/export.py` — `python -m diffusion_turb.cli.export --config <yaml> --epoch <N> --what predictions|metrics|spectrum|all`. Resolves `run_dir` from the config (`<output_dir>/<name>`). Never runs forecasting; pure artifact transformation.

### Artifact contract

The file `<run_dir>/test_epoch_{epoch:04d}.pt` is the data contract between `test_*` tasks and `export/*`. Current keys (pinned):

- `prediction` — `(num_test, seq_length+1, H, W)` float64
- `target` — same shape
- `corr_coeff`, `mse` — `(num_test, seq_length+1)`
- `corr_avg`, `mse_avg` — `(seq_length+1,)`
- `target_enstrophy_spectrum_avg`, `pred_enstrophy_spectrum_avg` — `(seq_length+1, K+1)`
- `time_values` — list of length `seq_length+1`

Adding keys is backward-compatible. Renaming or removing requires spec update + coordinated export update.

### Analysis (Phase 7)

New package `src/diffusion_turb/analysis/`:

- `analysis/remove_one.py` — ported from legacy `20240912/remove_one.py`
- `analysis/reverse.py` — ported from `reverse.py`
- `analysis/sparse.py` — ported from `sparse.py`
- `analysis/pdf.py` — extract `probability_density` (currently duplicated across multiple legacy `test.py` files)
- `analysis/phase_error.py` — extract the wavenumber phase-diff analysis
- `analysis/two_point.py` — wrap the already-ported `eval.forecasting.two_point_corr`

Each analysis exposes a CLI subcommand via `cli/analyze.py --analysis <name> --config <yaml> --epoch <N>`. Each consumes `test_epoch_*.pt`; none retrains.

Triage pass at end: in a follow-up commit, delete analyses that have no ongoing scientific use. Decision criteria recorded in the spec follow-up, not pre-committed here.

## Phase re-definition

Original Phases 0–6 in `docs/diffusion-turb-refactoring-plan.md` remain as written for history; 3–7 are replaced as follows, and a new Phase 8 is appended.

### Phase 2-revisit (precedes new Phase 3)

- Add `time_conditioning` variant to `UNet` and `ModelConfig`.
- Set `model.time_conditioning: shift` on `configs/baseline/*.yaml` and `configs/t500/nt{10,20,40,80,120,160}.yaml`.
- Leave `configs/t500/nt40_scale_shift.yaml` on the `"scale_shift"` default.
- Update `docs/setup-status.md` to record the modules.py discrepancy and its resolution.

Acceptance: smoke configs pass with both modes exercised; `tests/test_unet_time_conditioning.py` passes; schema round-trip test extended to cover `time_conditioning` presence.

### Phase 3 (completion)

- Dead field cleanup (remove `TrainConfig.summary`, `TestConfig.export_predictions`, `TestConfig.export_first_n_cases`).
- New `src/diffusion_turb/export/` subpackage and `cli/export.py`.
- `test_baseline` stops doing file I/O outside of the single `torch.save(...)` call for the result dict (plus the pre-existing summary `.txt`). Tests CSV append stays (trivial text file, already factored into `utils/io.py`).

Acceptance: Tier 1 smoke pass + `cli/export` produces a `.plt` file for one case that diffs-clean vs legacy format.

### Phase 4 (fDNS + scale decomposition)

- `data/spectral_ops.py` created.
- `data/hit_filtered.py` with `load_fdns_splits` and `load_scale_decomposition_splits`.
- `DataConfig` gains `data_mode`, `cutoff_k`, `band`.
- New config family `configs/fdns/` (starting with `fdns/nt10.yaml`, `fdns/nt20.yaml` matching legacy `20250110 nt10/20 fDNS`). Scale-decomposition configs under `configs/scale_decomp/` (or reused `configs/fdns/` with a subfolder — implementation choice).
- `baseline_forecasting` learns to route `data_mode != "raw"` to the fDNS loader.

Acceptance: fDNS smoke config end-to-end passes; schema round-trip + loader unit test (small synthetic HDF5 fixture) cover both modes.

### Phase 5-revisit

- Once Phase 2-revisit + Phase 3 land, re-verify Phase 5 (T500) configs under shift mode against legacy.
- If Tier 2 guardrail is active (see D5), include a frozen-seed parity test for one t500 case under `"shift"` mode.

Acceptance: Tier 1 smoke pass; Tier 2 parity (if active) within a documented tolerance against a frozen legacy output.

### Phase 6 (superres)

- `data/hit_superres.py` created.
- `tasks/superres_forecasting.py` with `train_superres` + `test_superres` (dispatches on `inference_mode`).
- New config family `configs/superres/` covering at least one recursive config and one one-step config (mapping to `20250306 superres` and `20250321 ... one-step`).
- New CLI entrypoints `cli/train_superres.py` and `cli/test_superres.py` (thin argparse wrappers, same shape as baseline CLI).

Acceptance: superres smoke configs pass both inference modes. Existing baseline configs still pass (no regression).

### Phase 7 (analysis port)

- `src/diffusion_turb/analysis/` populated with modules listed above.
- `cli/analyze.py` dispatches analyses by name.
- Each analysis has at least one unit test or smoke invocation asserting it runs to completion on a small fixture.

Acceptance: all ported analyses execute without error on a fixture; triage pass recorded in a follow-up commit.

### Phase 8 (DDIM sampler, new)

- `ConditionalDiffusion` gains `p_sample_ddim` and `p_sample_loop_ddim` (ported from legacy).
- `DiffusionConfig.sampler: str = "ddpm"` with values `"ddpm"` | `"ddim"`. `sampling_timesteps` / `ddim_eta` become live.
- Smoke: one DDIM run converges and produces plausible output.

Acceptance: DDIM smoke run passes; parity within tolerance vs DDPM full-step at `sampling_timesteps == time_steps`, `ddim_eta == 1.0` (configuration where DDIM reduces to DDPM-like behavior).

## Dependency graph

```
D1 (time_conditioning)
   └── Phase 2-revisit ──┐
                         ▼
                    Phase 3 (export + dead field cleanup)
                         │
          ┌──────────────┼────────────────┐
          ▼              ▼                ▼
     Phase 4        Phase 5-revisit   Phase 6
     (fDNS,         (T500 in          (superres)
      scale decomp) shift mode)
          │                             ▲
          └── data/spectral_ops.py ─────┘
                         │
                         ▼
               ┌─────────┴─────────┐
               ▼                   ▼
          Phase 7            Phase 8
          (analysis port)    (DDIM sampler)
```

Notes:

- Phase 3 is a hard prerequisite for Phases 4/5-revisit/6. All three depend on `time_conditioning` + stable artifact contract.
- `data/spectral_ops.py` is born in Phase 4 and re-used in Phase 6.
- Phases 4, 5-revisit, and 6 can run in parallel after Phase 3 lands (independent config families, independent loader modules).
- Phase 7 depends on test-path outputs from Phases 4/6 to have analyses worth running.
- Phase 8 (DDIM) is independent of Phase 7 and can run in parallel with it, or earlier if desired.

## Out-of-scope for this spec

- Adding new scientific features beyond what legacy already contains.
- Rewriting the original `docs/diffusion-turb-refactoring-plan.md` narrative.
- `AGENTS.md` / `CLAUDE.md` updates — handled separately after implementation.
- `.envrc` / environment changes.

## Open decisions deferred to implementation

- Whether the `test.batch_size == test_count` check becomes a warning or stays fatal once reconstruction is parameterized (implementation choice during Phase 3).
- Whether scale-decomposition configs live under `configs/fdns/` or a new `configs/scale_decomp/` (naming only).
- Exact tolerance for Tier 2 parity — captured when a first frozen reference is cut.

These are small enough that the implementation plan (next step, via writing-plans skill) can settle them per-phase without re-opening this spec.
