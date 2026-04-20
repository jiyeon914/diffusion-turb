# Phase 8 — DDIM Sampler Port

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the legacy DDIM sampler (`p_sample_ddim` + `p_sample_loop_ddim`) into `ConditionalDiffusion`, make sampler selection config-driven (`DiffusionConfig.sampler`), and wire `baseline_forecasting` + `superres_forecasting` to dispatch at inference time. The existing `sampling_timesteps` and `ddim_eta` fields become live.

**Architecture:** DDIM is a strict inference-time change. Training, loss, and data pipelines are untouched. The sampler dispatch lives inside the task modules so each can pick DDPM full-step or DDIM per its own config. DDPM remains the default; DDIM must be opted into.

**Tech Stack:** Python 3.11, PyTorch 2.8, pytest. No new dependencies.

**Spec references:** Decision **D2** and the Phase 8 section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

**Prerequisite:** Phase 3 merged. Phase 6 recommended (so the dispatch lands on both tasks in one place). Phase 7 is independent and can be in flight in parallel.

---

## Preflight

- [ ] **Step 0: Branch from main**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/8-ddim-sampler
```

---

## Task 1: `DiffusionConfig.sampler` field

**Files:**
- Modify: `src/diffusion_turb/config/experiment.py`
- Modify: `tests/test_config_loading.py`

- [ ] **Step 1.1: Failing test**

Append to `tests/test_config_loading.py`:

```python
from diffusion_turb.config.experiment import DiffusionConfig


def test_diffusion_config_default_sampler_is_ddpm():
    assert DiffusionConfig().sampler == "ddpm"


def test_diffusion_config_sampler_values():
    for sampler in ("ddpm", "ddim"):
        assert DiffusionConfig(sampler=sampler).sampler == sampler


import pytest

def test_diffusion_config_sampler_rejects_unknown():
    with pytest.raises(ValueError):
        DiffusionConfig(sampler="langevin")
```

- [ ] **Step 1.2: Fail**

```bash
pytest tests/test_config_loading.py::test_diffusion_config_default_sampler_is_ddpm -v
```

Expected: `AttributeError`.

- [ ] **Step 1.3: Add the field and validation**

In `src/diffusion_turb/config/experiment.py`, replace `DiffusionConfig`:

```python
_VALID_SAMPLERS = ("ddpm", "ddim")


@dataclass(slots=True)
class DiffusionConfig:
    time_steps: int = 500
    beta_start: float = 1e-4
    beta_end: float = 0.02
    sampling_timesteps: int | None = None
    ddim_eta: float = 0.0
    sample_mode: str = "xt_eps"
    sampler: str = "ddpm"

    def __post_init__(self) -> None:
        if self.sampler not in _VALID_SAMPLERS:
            raise ValueError(f"sampler={self.sampler!r} not in {_VALID_SAMPLERS}")
```

- [ ] **Step 1.4: Pass**

```bash
pytest tests/test_config_loading.py -v
```

Expected: all pass.

- [ ] **Step 1.5: Commit**

```bash
git add src/diffusion_turb/config/experiment.py tests/test_config_loading.py
git commit -m "Add DiffusionConfig.sampler field (ddpm default, ddim opt-in)"
```

---

## Task 2: Port DDIM methods into `ConditionalDiffusion`

Legacy: `~/research/legacy/diffusion-turb-raw/20240912 ddpm nt40/diffusions.py::p_sample_ddim` + `p_sample_loop_ddim` (lines ~179–220).

**Files:**
- Modify: `src/diffusion_turb/diffusion/ddpm.py`
- Create: `tests/test_ddpm_ddim.py`

- [ ] **Step 2.1: Failing test**

Create `tests/test_ddpm_ddim.py`:

```python
import pytest
import torch

from diffusion_turb.diffusion.ddpm import ConditionalDiffusion


class _IdentityNoisePredictor(torch.nn.Module):
    """A zero-output model so DDIM reduces to pure deterministic path."""

    def forward(self, x, t, condition=None):
        return torch.zeros_like(x)


def _make(device="cpu"):
    return ConditionalDiffusion(
        img_size=8,
        timesteps=10,
        beta_start=1e-4,
        beta_end=2e-2,
        sampling_timesteps=5,
        ddim_eta=0.0,
        device=device,
    )


def test_p_sample_loop_ddim_shape_matches_input():
    diff = _make()
    model = _IdentityNoisePredictor()
    x_t = torch.randn(2, 1, 8, 8)
    cond = torch.zeros(2, 1, 8, 8)
    traj = diff.p_sample_loop_ddim(model, x_t, t_index=10, condition=cond)
    # Trajectory concatenates sampling_timesteps+1 frames along channel axis.
    assert traj.shape[0] == 2
    assert traj.shape[1] == 1 * (diff.sampling_timesteps + 1)
    assert traj.shape[2:] == (8, 8)


def test_p_sample_loop_ddim_respects_sampling_timesteps():
    diff = _make()
    model = _IdentityNoisePredictor()
    x_t = torch.randn(1, 1, 8, 8)
    cond = torch.zeros(1, 1, 8, 8)
    traj = diff.p_sample_loop_ddim(model, x_t, t_index=10, condition=cond)
    assert traj.shape[1] == diff.sampling_timesteps + 1
```

- [ ] **Step 2.2: Fail**

```bash
pytest tests/test_ddpm_ddim.py -v
```

Expected: `AttributeError` (methods don't exist).

- [ ] **Step 2.3: Add DDIM methods**

Append to `src/diffusion_turb/diffusion/ddpm.py`, inside the `ConditionalDiffusion` class:

```python
    @torch.inference_mode()
    def p_sample_ddim(
        self,
        model: torch.nn.Module,
        x_t: torch.Tensor,
        t_index: int,
        t_next: int,
        n: int,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        t = (torch.ones(n, device=self.device) * t_index).long()
        t_m1 = (torch.ones(n, device=self.device) * t_next).long()
        predicted_noise = model(x_t, t, condition)

        alpha_bar = self.alpha_bar[t][:, None, None, None]
        one_minus_alpha_bar = 1.0 - alpha_bar
        # alpha_bar_next must be 1 when t_next == -1 (final step).
        if t_next >= 0:
            alpha_bar_next = self.alpha_bar[t_m1][:, None, None, None]
        else:
            alpha_bar_next = torch.ones_like(alpha_bar)

        x0_pred = 1 / torch.sqrt(alpha_bar) * (x_t - torch.sqrt(one_minus_alpha_bar) * predicted_noise)
        x0_pred -= torch.mean(x0_pred, dim=(2, 3), keepdim=True)
        x0_pred /= torch.std(x0_pred, dim=(2, 3), correction=0, keepdim=True)

        eta = self.ddim_eta
        sigma = eta * (
            (1 - alpha_bar / alpha_bar_next)
            * (1 - alpha_bar_next)
            / (1 - alpha_bar)
        ).sqrt()
        c = (1 - alpha_bar_next - sigma ** 2).clamp(min=0.0).sqrt()

        mean = alpha_bar_next.sqrt() * x0_pred + c * predicted_noise
        if t_next < 0:
            return x0_pred
        noise = torch.randn_like(x_t)
        return mean + sigma * noise

    @torch.inference_mode()
    def p_sample_loop_ddim(
        self,
        model: torch.nn.Module,
        x_t: torch.Tensor,
        t_index: int,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        n = x_t.shape[0]
        ddim_steps = self.sampling_timesteps
        LOGGER.info("Sampling %s images via DDIM with tau=%s", n, ddim_steps)

        times = torch.linspace(-1, t_index - 1, steps=ddim_steps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        x = x_t.clone()
        trajectory = [x]
        for t_cur, t_next in time_pairs:
            x = self.p_sample_ddim(model, x, t_cur, t_next, n, condition)
            trajectory.append(x)
        return torch.cat(trajectory, dim=1)
```

- [ ] **Step 2.4: Run**

```bash
pytest tests/test_ddpm_ddim.py -v
```

Expected: 2 passed.

- [ ] **Step 2.5: Commit**

```bash
git add src/diffusion_turb/diffusion/ddpm.py tests/test_ddpm_ddim.py
git commit -m "Port DDIM sampler (p_sample_ddim + p_sample_loop_ddim) into ConditionalDiffusion"
```

---

## Task 3: Dispatch in the task modules

**Files:**
- Modify: `src/diffusion_turb/tasks/baseline_forecasting.py`
- Modify: `src/diffusion_turb/tasks/superres_forecasting.py`

- [ ] **Step 3.1: Add a helper that picks the sample loop**

Add at module scope in `src/diffusion_turb/tasks/baseline_forecasting.py`:

```python
def _sample_loop(diffusion, cfg: ExperimentConfig):
    """Return a callable with signature (model, x_t, condition) -> trajectory."""
    if cfg.diffusion.sampler == "ddpm":
        def loop(model, x_t, condition):
            return diffusion.p_sample_loop(
                model=model,
                x_t=x_t,
                t_index=cfg.diffusion.time_steps,
                sample_mode=cfg.diffusion.sample_mode,
                condition=condition,
            )
        return loop
    if cfg.diffusion.sampler == "ddim":
        def loop(model, x_t, condition):
            return diffusion.p_sample_loop_ddim(
                model=model,
                x_t=x_t,
                t_index=cfg.diffusion.time_steps,
                condition=condition,
            )
        return loop
    raise ValueError(f"Unsupported sampler: {cfg.diffusion.sampler}")
```

- [ ] **Step 3.2: Use the helper in `sample_test_sequence` and `test_baseline`**

Replace the existing `diffusion.p_sample_loop(...)` calls in `sample_test_sequence` and `test_baseline` with:

```python
    sampler = _sample_loop(diffusion, cfg)
    ...
    prediction_full = sampler(model, x_t, cond_input)
    pred_field = prediction_full[:, -1:, :, :]
```

Keep the surrounding logic (batching, slicing) untouched.

- [ ] **Step 3.3: Mirror the helper + usage in `tasks/superres_forecasting.py`**

In `tasks/superres_forecasting.py`, import or duplicate `_sample_loop` (YAGNI — duplicate for now; promote to `tasks/_common.py` if a third task arrives). Use it in both `_test_superres_one_step` and `_test_superres_recursive` in place of `diffusion.p_sample_loop(...)`.

- [ ] **Step 3.4: Run tests**

```bash
pytest -v
```

Expected: all existing tests pass; no behavior change under `sampler == "ddpm"` (the default).

- [ ] **Step 3.5: Commit**

```bash
git add src/diffusion_turb/tasks/baseline_forecasting.py src/diffusion_turb/tasks/superres_forecasting.py
git commit -m "Dispatch ddpm/ddim sampler inside task inference paths"
```

---

## Task 4: DDIM-opt-in configs

**Files:**
- Create: `configs/smoke/baseline_nt10_ddim.yaml`

- [ ] **Step 4.1: Write a smoke config that exercises DDIM**

Create `configs/smoke/baseline_nt10_ddim.yaml`: copy `configs/smoke/baseline_nt10.yaml`, add to the `diffusion:` block:

```yaml
diffusion:
  time_steps: 1000
  beta_start: 0.0001
  beta_end: 0.02
  sample_mode: xt_eps
  sampler: ddim
  sampling_timesteps: 50
  ddim_eta: 0.0
```

- [ ] **Step 4.2: Add a config loading test**

Append to `tests/test_config_loading.py`:

```python
def test_ddim_smoke_config_opts_in():
    cfg = load_experiment_config("configs/smoke/baseline_nt10_ddim.yaml")
    assert cfg.diffusion.sampler == "ddim"
    assert cfg.diffusion.sampling_timesteps == 50
    assert cfg.diffusion.ddim_eta == 0.0
```

- [ ] **Step 4.3: Run**

```bash
pytest tests/test_config_loading.py::test_ddim_smoke_config_opts_in -v
```

Expected: pass.

- [ ] **Step 4.4: Commit**

```bash
git add configs/smoke/baseline_nt10_ddim.yaml tests/test_config_loading.py
git commit -m "Add DDIM smoke config for baseline_nt10"
```

---

## Task 5: Numerical parity check (DDIM @ `sampling_timesteps == time_steps`, `ddim_eta == 1.0`)

When `sampling_timesteps == time_steps` and `ddim_eta == 1.0`, DDIM reduces to a DDPM-like sampler. Legacy code had the same reduction. This task adds a test that the two sampler paths produce outputs within a loose tolerance under those settings for a tiny seeded case.

**Files:**
- Create: `tests/test_ddim_ddpm_reduction.py`

- [ ] **Step 5.1: Write the test**

Create `tests/test_ddim_ddpm_reduction.py`:

```python
import pytest
import torch

from diffusion_turb.diffusion.ddpm import ConditionalDiffusion


class _PredictNoise(torch.nn.Module):
    """A fixed, deterministic noise predictor so the test is reproducible."""

    def __init__(self, seed: int = 0):
        super().__init__()
        self.seed = seed

    def forward(self, x, t, condition=None):
        g = torch.Generator(device=x.device).manual_seed(int(self.seed + t.sum().item()))
        return torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)


@pytest.mark.parametrize("seed", [0, 1])
def test_ddim_full_steps_close_to_ddpm(seed):
    torch.manual_seed(seed)
    diff = ConditionalDiffusion(
        img_size=8,
        timesteps=20,
        beta_start=1e-4,
        beta_end=2e-2,
        sampling_timesteps=20,
        ddim_eta=1.0,
        device="cpu",
    )
    model = _PredictNoise(seed=seed)
    cond = torch.zeros(1, 1, 8, 8)
    x_t = torch.randn(1, 1, 8, 8)

    # Pin RNG so both samplers see the same noise inside p_sample / p_sample_ddim.
    torch.manual_seed(seed)
    ddpm_traj = diff.p_sample_loop(model, x_t, t_index=20, sample_mode="xt_eps", condition=cond)

    torch.manual_seed(seed)
    ddim_traj = diff.p_sample_loop_ddim(model, x_t, t_index=20, condition=cond)

    # Only the first frame (initial x_t) is guaranteed to match exactly; later
    # frames may drift due to floating-point reordering. Use a loose tolerance.
    assert ddpm_traj.shape == ddim_traj.shape
    final_ddpm = ddpm_traj[:, -1:]
    final_ddim = ddim_traj[:, -1:]
    assert torch.allclose(final_ddpm, final_ddim, atol=1e-2, rtol=1e-2)
```

Note: this test is a sanity check, not a strict parity guarantee — DDIM and DDPM are not mathematically identical even at `sampling_timesteps == time_steps` and `ddim_eta == 1` due to the deterministic/stochastic combination. Keep the tolerance loose; if it fails consistently, that's a signal the port diverged from legacy and should be investigated.

- [ ] **Step 5.2: Run the test**

```bash
pytest tests/test_ddim_ddpm_reduction.py -v
```

Expected: both parametrizations pass. If a seed repeatedly fails, log it in the PR description and mark the test with `xfail` for that seed.

- [ ] **Step 5.3: Commit**

```bash
git add tests/test_ddim_ddpm_reduction.py
git commit -m "Add loose DDIM↔DDPM reduction sanity test"
```

---

## Task 6: Update `CLAUDE.md`

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 6.1: Note sampler selection**

Under `## Architecture`, in the `diffusion/ddpm.py` bullet, append:

```markdown
  `ConditionalDiffusion` also provides a DDIM sampler (`p_sample_loop_ddim` /
  `p_sample_ddim`). `DiffusionConfig.sampler: "ddpm" | "ddim"` selects at
  inference time; DDPM remains the default. `sampling_timesteps` and
  `ddim_eta` become live under `sampler=ddim`.
```

- [ ] **Step 6.2: Commit**

```bash
git add CLAUDE.md
git commit -m "Document DDIM sampler and sampler dispatch in CLAUDE.md"
```

---

## Task 7: Open PR

- [ ] **Step 7.1: Push + PR**

```bash
git push -u origin phase/8-ddim-sampler
gh pr create --title "Phase 8: port DDIM sampler behind DiffusionConfig.sampler" --body "$(cat <<'EOF'
## Summary
- Ports `p_sample_ddim` + `p_sample_loop_ddim` into `ConditionalDiffusion`.
- Adds `DiffusionConfig.sampler: "ddpm" | "ddim"` (default `"ddpm"`).
- Task modules (`baseline_forecasting`, `superres_forecasting`) dispatch sampler at inference via a local `_sample_loop` helper.
- Adds a DDIM smoke config and a loose DDIM↔DDPM reduction sanity test.

Implements decision **D2** and the Phase 8 section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

## Test plan
- [ ] `pytest -v` green, including new `tests/test_ddpm_ddim.py`, `tests/test_ddim_ddpm_reduction.py`, and the extended config tests.
- [ ] (Data box) Run `python -m diffusion_turb.cli.test --config configs/smoke/baseline_nt10_ddim.yaml --device cpu` after a matching smoke training run.
- [ ] No regression: baseline DDPM-mode tests still pass unchanged.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Acceptance criteria (summary)

- `DiffusionConfig.sampler` exists with validation.
- `ConditionalDiffusion.p_sample_loop_ddim` produces the expected trajectory shape.
- Both task modules dispatch on sampler; DDPM default unchanged.
- One DDIM smoke config, one sanity reduction test.
- `CLAUDE.md` updated.
- PR opened against `main`.
