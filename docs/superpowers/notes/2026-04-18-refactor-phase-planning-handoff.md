# Refactor Phase 3~7 Planning — Handoff Note

Working note for an in-flight brainstorming session (superpowers:brainstorming skill) that was paused mid-question. Not a spec, not a plan — just enough state to resume without re-deriving.

Date: 2026-04-18

## Session goal

Re-design Phases 3~7 of `docs/diffusion-turb-refactoring-plan.md` so each phase has explicit acceptance criteria and dependencies. Output: a spec at `docs/superpowers/specs/YYYY-MM-DD-refactor-phase3-7-design.md`, then an implementation plan via the writing-plans skill.

## Status as of 2026-04-19 (spec written, user review pending)

All clarifying questions answered (D1–D7 in the spec). Design spec written and committed to branch `plan/phase3-7-design`:

`docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`

Next step in the brainstorming skill flow: user reviews the spec; on approval, invoke `superpowers:writing-plans` to produce per-phase implementation plans. Do not invoke writing-plans before user approval.

Remainder of this note is the historical audit trail from the brainstorming session (preserved for context; superseded by the spec).

## Where the session stood mid-way (2026-04-19)

Brainstorming skill flow: explore → ask questions one at a time → propose approaches → present design sections → write spec → user review → writing-plans.

Five of seven clarifying questions are now answered. Still at the clarifying-questions stage; no spec written yet.

### Decisions locked in (2026-04-19)

**D1 — Parity philosophy / UNet time conditioning.**
Add `ModelConfig.time_conditioning: "shift" | "scale_shift"` so `configs/baseline/*` and `configs/t500/nt{10,20,40,80,120,160}.yaml` can use `"shift"` mode to reproduce their legacy sources, while `configs/t500/nt40_scale_shift.yaml` and future experiments continue with `"scale_shift"`. Both modes coexist.

**D2 — DDIM sampler.**
Deferred port, not a drop. Will become config-selectable later via the existing `DiffusionConfig.sampling_timesteps` / `ddim_eta` fields plus a sampler selector. Do **not** remove those fields. Sampler selection is orthogonal to the core refactor skeleton, so DDIM lands after Phases 3–6 (grouped with or after Phase 7).

**D3 — Analysis triage.**
Default-keep everything from legacy (`remove_one`, `reverse`, `sparse`, PDF, two-point correlation, phase error, etc.). Port all of them into the package during Phase 7. The drop-decision pass happens at the *end* of the refactor, not before.

**D4 — Export layer.**
New on-demand module. Train/test loops only emit `.pt` + CSV. A separate `diffusion_turb/export/` subpackage (with its own CLI entrypoint or flag) reads those artifacts and produces `.plt` Tecplot files. Never runs automatically during training.

**D5 — Regression guardrail, two-tier.**
Tier 1 (now): smoke config end-to-end run is sufficient for Phase completion.
Tier 2 (once a single full case — full resolution, full epochs, full prediction path — is runnable in the package): add frozen-seed numeric parity vs a small frozen legacy output. Tier 2 becomes the acceptance bar for re-running Phases 2/5 against their legacy sources in "shift" mode.

### Questions still open

**Q_fDNS — Phase 4 data-mode organization.** *(asked next)*
Legacy fDNS applies `spectral_cut_off(data, k_cut)` (FFT → zero wavenumbers > k_cut → IFFT) after the first RMS normalization, then re-normalizes by post-filter RMS. Two scaling factors are returned. A related `read_data_scaled` variant in the same legacy file does 3-band `scale_decomposition` (large/intermed/small) instead. Question shape: how to organize fDNS + scale-decomposition variants relative to the existing `data/hit.py` (in-place branch vs separate module vs composable preprocessing transforms).

**Q_superres — Phase 6 task scope.**
Superres legacy uses coarse→fine spatial conditioning (different from temporal lead-time conditioning) and has recursive vs one-step vs spectral-one-step variants. Question shape: how much of model/diffusion/data/task API is shared with `baseline_forecasting` vs task-specific.

## Findings from pre-brainstorming analysis (load-bearing)

These came from cross-referencing `src/diffusion_turb/` with `~/research/legacy/diffusion-turb-raw/` and the `baseline_nt40_scale_shift_t500/` reference copy.

### 1. UNet architecture mismatch vs declared legacy_sources

Current `src/diffusion_turb/models/unet.py` uses **FiLM scale-shift** time conditioning: `nn.Linear(time_emb_dim, out_channels * 2)` → `x * (scale + 1) + shift`.

Legacy families that the refactor configs claim to replace:

- `20240912 ddpm nt{10,20,40,80}` → `nn.Linear(time_emb_dim, out_channels)` + `h = block1(x) + time_emb` (scale-shift code commented out) → **shift-only**.
- `20250110 nt{10,20,40,80,120,160} full res T500` → also **shift-only** (same pattern).
- `20250402 nt40 scale shift T500` (= `baseline_nt40_scale_shift_t500/`) → **scale-shift**. Only this snapshot matches the current UNet.

Consequence: `configs/baseline/*.yaml` and `configs/t500/nt{10,20,40,80,120,160}.yaml` cannot bit-reproduce their declared `legacy_sources` with the current implementation. Only `configs/t500/nt40_scale_shift.yaml` is architecturally consistent.

`docs/setup-status.md` states "baseline family was diff-checked against the legacy tree and confirmed to differ only in config-level fields for the core `train.py` and `test.py` paths" — this is true for those two files only, but does not cover `modules.py`. This gap is not currently documented.

### 2. Dead config fields and ported-but-unused code

- `TrainConfig.summary` — not referenced anywhere in `train_baseline`.
- `TestConfig.export_predictions`, `TestConfig.export_first_n_cases` — not referenced.
- `DiffusionConfig.sampling_timesteps`, `DiffusionConfig.ddim_eta` — stored on `ConditionalDiffusion` but `p_sample_loop` only runs full-step DDPM. Legacy `p_sample_ddim` / `p_sample_loop_ddim` were not ported.
- `eval/forecasting.py::two_point_corr` — ported but no caller in the package.

### 3. Phase progress assessment

- Phase 0–2 (baseline + collapse nt duplication): done as intended.
- Phase 3 (separate side effects): partial. `.plt` dumps replaced by CSV + `torch.save`, metrics moved to `eval/`. But `test_baseline` still owns data load + model build + sampling + metrics + file I/O in one function. No `export/` seam.
- Phase 4 (fDNS): not started.
- Phase 5 (T500): configs present but share the same architecture-mismatch issue as Phase 2.
- Phase 6 (superres): not started.
- Phase 7 (analysis triage): not started.

### 4. Phase deliverables lack acceptance criteria

Plan lists per-phase deliverables ("one runnable baseline path", "reusable data-mode option") but no explicit completion checks (e.g., "smoke config end-to-end passes on CPU in <N minutes", "schema round-trip test covers all configs", "numeric parity with legacy within tolerance X"). This makes phase-completion judgments subjective.

### 5. Minor: tight coupling in test_baseline

`test_baseline` hard-requires `cfg.test.batch_size == cfg.data.test_count` because the reconstruction loop uses the batch index as the timestep index. Reasonable for migration parity; fragile once the export seam is introduced in Phase 3.

## How to resume next session

1. Read this file first.
2. Also read `CLAUDE.md` and the three files in `docs/` (plan, setup-status, git-workflow) for broader context. They have not changed since this note was written.
3. D1–D5 are locked; do not re-ask them.
4. Continue the brainstorming skill by asking Q_fDNS (then Q_superres). The detailed context for Q_fDNS is in the "Questions still open" section above.
5. After all questions: propose 2–3 approaches, present design in sections, get approval, write spec to `docs/superpowers/specs/...`.

## What was NOT changed in this session

No code changes. No changes to `docs/diffusion-turb-refactoring-plan.md`. `CLAUDE.md` was created earlier this session as part of `/init` (separate from this brainstorming).
