# Phase 3~7 Implementation Plans — Index

Implementation plans derived from `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`. Each plan is independently executable by an engineer who has read the spec once; no plan depends on "what I did in the previous plan" being in the same head.

## Plan files

| Phase | File | Branch name (suggested) | Depends on |
|-------|------|-------------------------|------------|
| 2-revisit | [2026-04-20-phase2-revisit-time-conditioning.md](2026-04-20-phase2-revisit-time-conditioning.md) | `phase/2-revisit-time-conditioning` | spec merged to `main` |
| 3 | [2026-04-20-phase3-export-and-cleanup.md](2026-04-20-phase3-export-and-cleanup.md) | `phase/3-export-and-cleanup` | Phase 2-revisit merged |
| 4 | [2026-04-20-phase4-fdns-data-layer.md](2026-04-20-phase4-fdns-data-layer.md) | `phase/4-fdns-data-layer` | Phase 3 merged |
| 5-revisit | [2026-04-20-phase5-revisit-t500-shift.md](2026-04-20-phase5-revisit-t500-shift.md) | `phase/5-revisit-t500-shift` | Phase 3 merged (data-access box recommended) |
| 6 | [2026-04-20-phase6-superres-task.md](2026-04-20-phase6-superres-task.md) | `phase/6-superres-task` | Phase 3 merged; Phase 4 recommended (shares `data/spectral_ops.py`) |
| 7 | [2026-04-20-phase7-analysis-port.md](2026-04-20-phase7-analysis-port.md) | `phase/7-analysis-port` | Phase 6 merged (wants superres outputs for coverage) |
| 8 | [2026-04-20-phase8-ddim-sampler.md](2026-04-20-phase8-ddim-sampler.md) | `phase/8-ddim-sampler` | Phase 3 merged (can run in parallel with 7) |

## Execution order

```
Phase 2-revisit → Phase 3 ──┬── Phase 4 ──┐
                            ├── Phase 5-revisit
                            └── Phase 6 ──┴── Phase 7
                                              Phase 8 (parallel with 7)
```

Phases 4, 5-revisit, and 6 can land in any order after Phase 3 merges. Phase 7 wants Phase 6 outputs to run its superres-facing analyses; Phase 8 is orthogonal and can go anytime after Phase 3.

## Conventions assumed by every plan

- Every plan starts by branching from the current `main` tip (`git switch main && git pull --ff-only && git switch -c <branch>`).
- `main` is protected: no direct push. Merge via GitHub PR. Delete the work branch from local and remote after merge.
- Commit messages follow the repo style seen in `git log`: a short imperative title line, optional body, and `Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>` when Claude produced the change.
- Tests run via `pytest` (discovery pinned to `tests/` in `pyproject.toml`).
- Smoke-config end-to-end runs require `/data/jykim3994/00_Data/2D DHIT/resolution 128` to exist (GPU box). On a machine without that data, smoke is documented as "deferred to data-access box" and the phase relies on unit tests.
- Python 3.11 env `rs-diffusion-turb-py311` (activated by `direnv` via `.envrc`).

## Acceptance bars at a glance

- **Tier 1 (every phase)**: `pytest` green; relevant smoke config end-to-end runs to completion on the data-access box.
- **Tier 2 (activates once one full-resolution full-epoch case runs)**: frozen-seed numeric parity vs a small legacy reference output, captured under `tests/fixtures/`. Tier 2 becomes the retroactive bar for Phase 2-revisit and Phase 5-revisit under `"shift"` mode.

The spec's decisions D1–D7 are what gate each plan. Plans reference decisions by ID; if in doubt, re-read the spec.
