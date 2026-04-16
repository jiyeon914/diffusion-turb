# diffusion-turb refactoring plan

## Goal

Turn the legacy date-folder codebase into a concept-based package with:

- one shared implementation for common DDPM forecasting logic
- config-driven experiment variation instead of folder duplication
- clear separation between training, testing, evaluation, export, and analysis
- preserved mapping from meaningful legacy folders to new configs

## Legacy families to preserve

The refactor should treat the following legacy folders as the meaningful
experiment families to carry forward.

### 1. Baseline DDPM forecasting

Canonical baseline family:

- `20240912 ddpm nt10`
- `20240912 ddpm nt20`
- `20240912 ddpm nt40`
- `20240912 ddpm nt80`

Interpretation:

- baseline conditional DDPM predictor
- default diffusion timestep count is effectively the T1000 family
- the four `nt` folders should collapse into one implementation plus config

### 2. fDNS forecasting variants

Preserve:

- `20250110 nt10 fDNS`
- `20250110 nt20 fDNS`

Interpretation:

- same broad forecasting pipeline as baseline
- meaningful change is data preprocessing / data mode
- should become a data-mode or task-mode variant, not a copied code tree

### 3. T500 forecasting variants

Preserve:

- `20250110 nt10 full res T500`
- `20250110 nt20 full res T500`
- `20250110 nt40 full res T500`
- `20250110 nt80 full res T500`
- `20250110 nt120 full res T500`
- `20250110 nt160 full res T500`

Interpretation:

- same broad forecasting family with reduced diffusion timestep count
- key difference is `time_steps=500`
- should become config-only variation wherever possible

### 4. Super-resolution family

Preserve:

- `20250306 superres`
- `20250321 nt20 superres pred one-step`
- `20250321 nt40 superres pred one-step`
- `20250321 nt80 superres pred one-step`

Interpretation:

- separate task family from plain forecasting
- key differences likely live in conditioning data generation and sampling mode
- should be represented as a dedicated task with explicit superres modes

## Refactoring principles

### Principle 1. Dates are metadata, not architecture

Date-stamped folders should remain in `legacy/` only. The refactored package
must be organized by responsibility and concept.

### Principle 2. One implementation per idea

If the only difference between two folders is `lead_time`, `time_steps`,
preprocessing mode, or a sampling option, that difference belongs in config.

### Principle 3. Core loops stay clean

`train` and `test` should not contain embedded analysis pipelines, custom file
exports, or unrelated exploratory calculations.

### Principle 4. Preserve provenance

Every meaningful refactored config should document which legacy folder(s) it
replaces.

## Target package structure

```text
diffusion-turb/
  docs/
  configs/
    baseline/
    fdns/
    t500/
    superres/
  scripts/
  src/diffusion_turb/
    cli/
    config/
    data/
    diffusion/
    eval/
    models/
    tasks/
    utils/
  tests/
```

### Intended responsibilities

- `src/diffusion_turb/data/`
  HDF5 I/O, scaling, spectral cutoffs, coarse graining, superres batch
  generation, and data split loading.
- `src/diffusion_turb/models/`
  UNet and any future model variants.
- `src/diffusion_turb/diffusion/`
  beta schedules, DDPM sampling, conditional diffusion logic.
- `src/diffusion_turb/tasks/`
  high-level task definitions such as baseline forecasting, fDNS forecasting,
  and superres forecasting.
- `src/diffusion_turb/eval/`
  reverse, sparse, remove-one, gradient, SHAP, physical analysis, and other
  post-training analysis workflows.
- `src/diffusion_turb/cli/`
  entrypoints for train, test, eval, and export.
- `src/diffusion_turb/config/`
  structured config loading and validation helpers.
- `scripts/`
  thin wrappers for local execution during migration.
- `configs/`
  YAML experiment specs.

## Planned migration order

### Phase 0. Freeze and map the legacy tree

- keep the legacy tree untouched
- document which folders are in scope and which are disposable
- record one-to-one mapping from legacy folders to planned config names

### Phase 1. Establish a canonical baseline

Use `20240912 ddpm nt10` as the first clean migration target.

Deliverable:

- one runnable baseline training path in the new package
- one runnable baseline test path in the new package
- no embedded folder-specific naming in implementation code

### Phase 2. Collapse baseline `nt` duplication

Absorb:

- `nt10`
- `nt20`
- `nt40`
- `nt80`

into one baseline implementation plus multiple configs.

Deliverable:

- one baseline task implementation
- baseline config family under `configs/baseline/`

### Phase 3. Separate side effects from core training

Pull these concerns out of the core train/test flow:

- Tecplot or `.plt` export
- periodic visualization file dumping
- exploratory analysis code inside train/test scripts
- ad hoc debug printing unrelated to core execution

Deliverable:

- thin train loop
- thin test loop
- separate eval/export helpers

### Phase 4. Add the fDNS family

Migrate the `20250110 nt10/20 fDNS` family by expressing the difference as
data preprocessing or data mode.

Deliverable:

- reusable data-mode option
- config family under `configs/fdns/`

### Phase 5. Add the T500 family

Migrate the `20250110 ... full res T500` family as a timestep/config variant.

Deliverable:

- config family under `configs/t500/`
- no duplicated implementation just for `T=500`

### Phase 6. Add superres tasks

Compare `20250306 superres` and `20250321 ... superres pred one-step` to derive
the minimum real API needed for:

- recursive superres
- one-step superres
- spectral one-step superres if still meaningful

Deliverable:

- superres task implementation
- config family under `configs/superres/`

### Phase 7. Migrate only analysis worth keeping

Do not bulk-port every analysis script. Bring over only analysis paths that are
still scientifically useful.

Deliverable:

- a documented keep/drop decision for analysis scripts

## Immediate next implementation task

The next code migration step should be:

1. scaffold shared config objects and loaders
2. migrate the 20240912 baseline family first
3. prove that `lead_time` becomes config only
4. leave fDNS, T500, and superres for later phases

## Existing local setup references

- workspace setup note from the interrupted setup session:
  `~/research/SETUP_NEXT_STEPS.md`
- current local development environment file:
  `~/research/refactor/diffusion-turb/environment.dev.yml`
- current copied reference snapshot:
  `~/research/refactor/diffusion-turb/baseline_nt40_scale_shift_t500`

