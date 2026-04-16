# config layout

Experiment configs are grouped by conceptual family rather than by legacy date.

## Families

- `baseline/`
  baseline DDPM forecasting configs replacing the 20240912 `nt10/20/40/80`
  folder family
- `fdns/`
  fDNS data-mode variants replacing the 20250110 `nt10/20 fDNS` family
- `t500/`
  reduced diffusion timestep variants replacing the 20250110 `full res T500`
  family
- `superres/`
  super-resolution task configs replacing the 20250306 to 20250321 superres
  family
- `smoke/`
  intentionally small real-data configs for end-to-end migration checks

## Current migration status

- `baseline/`
  active and aligned with the current package config schema
- `t500/`
  partially active; `nt40_scale_shift.yaml` is the current migration reference
  path
- `smoke/`
  active and intended for quick real-data smoke tests and parity checks during
  refactoring
- `fdns/` and `superres/`
  reserved for later phases in the refactoring plan; no runnable configs are
  kept here until their task/data APIs are migrated

## Naming convention

Use config filenames that describe the experiment concept directly, for example:

- `baseline/nt10.yaml`
- `fdns/nt20.yaml`
- `t500/nt40.yaml`
- `superres/nt20_one_step.yaml`
- `smoke/baseline_nt10.yaml`

Each config should document which legacy folder it replaces.

Configs should only be added when they match the current structured schema in
`src/diffusion_turb/config/experiment.py`. Legacy placeholder YAML files that do
not satisfy that schema should not remain in these directories.
