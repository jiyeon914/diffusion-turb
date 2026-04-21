# setup status

## Current workspace

- active refactor workspace:
  `~/research/refactor/diffusion-turb`
- historical source of truth:
  `~/research/legacy/diffusion-turb-raw`

## Local environment

- environment file:
  `./environment.dev.yml`
- conda env name:
  `rs-diffusion-turb-py311`
- python target:
  `3.11`

## Confirmed local imports

- scientific stack:
  `numpy`, `scipy`, `matplotlib`, `pandas`, `tqdm`, `pyyaml`
- model/runtime stack:
  `torch 2.8.0+cu129`, `torchvision 0.23.0+cu129`, `torchaudio 2.8.0+cu129`,
  `einops`
- baseline snapshot support:
  `h5py`, `torchinfo`

## Prompt and shell quality-of-life

- Powerlevel10k prompt shows:
  first line `path + git branch`
  second line `active conda env + prompt`
- `direnv` is installed in Miniforge base
- `./.envrc` auto-activates `rs-diffusion-turb-py311`

## Notes

- original setup continuation note remains at:
  `~/research/SETUP_NEXT_STEPS.md`
- keep using the legacy tree as read-only historical reference
- `~/research/legacy/diffusion-turb-raw/environment.yml` is retained as a
  historical record only; the actual study environment snapshot is kept in
  `./environment.yml`
- Codex sandbox sessions may not see the GPU; verify CUDA availability from a
  normal user shell in WSL

## Refactor progress

- package baseline train/test entrypoints now exist under:
  `src/diffusion_turb/cli`
- migrated baseline implementation modules now exist under:
  `src/diffusion_turb/{config,data,diffusion,models,tasks,eval,utils}`
- baseline `20240912 ddpm nt10/20/40/80` family was diff-checked against the
  legacy tree and confirmed to differ only in config-level fields for the core
  `train.py` and `test.py` paths
- baseline config family now exists under:
  `configs/baseline/{nt10,nt20,nt40,nt80}.yaml`
- full-resolution `T=500` family now exists under:
  `configs/t500/{nt10,nt20,nt40,nt80,nt120,nt160}.yaml`
- first config-backed experiment added:
  `configs/t500/nt40_scale_shift.yaml`
- `baseline_nt40_scale_shift_t500/` is currently a migration reference copied
  from `20250402 nt40 scale shift T500`; it is not the canonical baseline
  family for the refactor
- old placeholder YAML files for `fdns`, `superres`, and `t500/nt10` were
  removed because they did not match the current structured config schema and
  implied runnable support that has not been migrated yet
- smoke configs were added under `configs/smoke/` so real-data end-to-end
  checks can run on a very small subset before larger migrations
- current test path preserves the legacy timestep-major batching assumption, so
  `test.batch_size` must match `data.test_count`
- legacy snapshot copy in `baseline_nt40_scale_shift_t500/` is still retained as
  a reference during migration

## Resolution notes (Phase 2-revisit, 2026-04-20)

An audit on 2026-04-18 found that `src/diffusion_turb/models/unet.py` used FiLM
scale-shift time conditioning, while the legacy folders named in
`legacy_sources` for `configs/baseline/*` and most of `configs/t500/*` used
shift-only conditioning (`20240912 ddpm nt{10,20,40,80}` and `20250110 nt{10,20,40,80,120,160} full res T500`).
The earlier statement in this file that the baseline family was "diff-checked
against the legacy tree and confirmed to differ only in config-level fields for
the core `train.py` and `test.py` paths" was correct for those two files but
did not cover `modules.py`.

Phase 2-revisit resolved the gap by adding `ModelConfig.time_conditioning` with
values `"shift"` and `"scale_shift"`, and setting `model.time_conditioning: shift`
on every config whose `legacy_sources` point to the shift-only legacy families.
`configs/t500/nt40_scale_shift.yaml` (legacy source `20250402 nt40 scale shift T500`)
continues to use the default `"scale_shift"` mode.
