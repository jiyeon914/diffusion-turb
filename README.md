# diffusion-turb refactor

This directory is the active refactoring workspace for the legacy project in
`~/research/legacy/diffusion-turb-raw`.

Operating rules:

- Treat `legacy/diffusion-turb-raw` as the historical source of truth.
- Do refactoring and cleanup work only in this directory.
- Keep the original server-side environment file in the legacy directory.
- Use a separate Python 3.11 development environment for local cleanup work.

Environment files:

- Legacy environment record:
  `~/research/legacy/diffusion-turb-raw/environment.yml`
  kept as a historical server-side record and not as the final research
  environment reference
- Research environment snapshot used for the actual study:
  `./environment.yml`
- Local refactor environment:
  `./environment.dev.yml`

Refactor scaffold:

- package source:
  `./src/diffusion_turb`
- experiment configs:
  `./configs`
- planning and status docs:
  `./docs`
- migration scripts:
  `./scripts`
- tests:
  `./tests`

Selected baseline snapshot:

- `~/research/legacy/diffusion-turb-raw/20250402 nt40 scale shift T500`
- copied into `./baseline_nt40_scale_shift_t500`

Migration note:

- the copied `nt40 scale shift T500` snapshot is a migration reference used to
  scaffold the first config-backed package path
- the canonical baseline family for the refactor remains the legacy
  `20240912 ddpm nt10/20/40/80` folders, which have now been collapsed into
  `configs/baseline/`

Current local import audit:

- core scientific stack: OK
- `torch`, `torchvision`, `torchaudio`, `einops`: OK
- additional packages required by baseline snapshot:
  `h5py`, `torchinfo`

Primary docs:

- refactoring plan:
  `./docs/diffusion-turb-refactoring-plan.md`
- setup status:
  `./docs/setup-status.md`
- git workflow:
  `./docs/git-workflow.md`
- agent rules:
  `./AGENTS.md`

Git workflow rules:

- use `main` as the default branch name on GitHub
- do not push directly to `main`
- push work branches with `git push -u origin <branch-name>`
- open GitHub pull requests from work branches into `main`
- delete merged work branches from both local and remote after the PR is merged
- when adopting an existing remote, archive old top-level contents before
  merging this refactor tree into the repository
