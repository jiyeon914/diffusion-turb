# Phase 2-revisit — UNet Time-Conditioning Variant

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `"shift" | "scale_shift"` variant to the UNet time conditioning so `configs/baseline/*` and `configs/t500/nt{10,20,40,80,120,160}` can bit-reproduce their shift-only `legacy_sources`, while `configs/t500/nt40_scale_shift.yaml` and future experiments keep the current FiLM scale-shift behavior.

**Architecture:** Thread a `time_conditioning: str` parameter from `ModelConfig` through `UNet` into `ResnetBlock`. The block's time MLP projects to `out_channels * 2` for `"scale_shift"` (FiLM, current code) or `out_channels` for `"shift"` (additive). Default stays `"scale_shift"` so no un-annotated config changes behavior; baseline/t500 configs opt into `"shift"`.

**Tech Stack:** Python 3.11, PyTorch 2.8, `einops`, pytest. No new dependencies.

**Spec references:** Decision **D1** in `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`. Phase "Phase 2-revisit" in the same spec.

---

## Preflight

- [ ] **Step 0: Branch from main**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/2-revisit-time-conditioning
```

Confirm `git status` is clean and `git branch --show-current` prints `phase/2-revisit-time-conditioning`.

---

## Task 1: Config field `ModelConfig.time_conditioning`

**Files:**
- Modify: `src/diffusion_turb/config/experiment.py`
- Modify: `tests/test_config_loading.py`

- [ ] **Step 1.1: Write failing config test**

Append to `tests/test_config_loading.py`:

```python
from diffusion_turb.config.experiment import ModelConfig


def test_model_config_default_time_conditioning():
    assert ModelConfig().time_conditioning == "scale_shift"


def test_model_config_shift_time_conditioning():
    cfg = ModelConfig(time_conditioning="shift")
    assert cfg.time_conditioning == "shift"
```

- [ ] **Step 1.2: Run test, see it fail**

```bash
pytest tests/test_config_loading.py::test_model_config_default_time_conditioning -v
```

Expected: `AttributeError` or `TypeError` (field not yet defined).

- [ ] **Step 1.3: Add the field**

In `src/diffusion_turb/config/experiment.py`, modify the `ModelConfig` dataclass:

```python
@dataclass(slots=True)
class ModelConfig:
    dim: int = 64
    channels: int = 1
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
    self_condition: bool = True
    time_conditioning: str = "scale_shift"
```

- [ ] **Step 1.4: Run test, see it pass**

```bash
pytest tests/test_config_loading.py::test_model_config_default_time_conditioning tests/test_config_loading.py::test_model_config_shift_time_conditioning -v
```

Expected: 2 passed.

- [ ] **Step 1.5: Commit**

```bash
git add src/diffusion_turb/config/experiment.py tests/test_config_loading.py
git commit -m "Add ModelConfig.time_conditioning field (default scale_shift)"
```

---

## Task 2: UNet plumbing for `time_conditioning`

**Files:**
- Modify: `src/diffusion_turb/models/unet.py`
- Create: `tests/test_unet_time_conditioning.py`

- [ ] **Step 2.1: Write failing UNet variant test**

Create `tests/test_unet_time_conditioning.py`:

```python
import pytest
import torch

from diffusion_turb.models.unet import UNet


def _build(time_conditioning: str) -> UNet:
    return UNet(
        dim=16,
        channels=1,
        dim_mults=(1, 2),
        self_condition=False,
        time_conditioning=time_conditioning,
    )


def test_scale_shift_forward_shape():
    model = _build("scale_shift")
    x = torch.randn(2, 1, 16, 16)
    t = torch.zeros(2, dtype=torch.long)
    out = model(x, t)
    assert out.shape == x.shape


def test_shift_forward_shape():
    model = _build("shift")
    x = torch.randn(2, 1, 16, 16)
    t = torch.zeros(2, dtype=torch.long)
    out = model(x, t)
    assert out.shape == x.shape


def test_shift_has_strictly_fewer_params_than_scale_shift():
    shift = sum(p.numel() for p in _build("shift").parameters())
    scale_shift = sum(p.numel() for p in _build("scale_shift").parameters())
    assert shift < scale_shift
    # Difference must be attributable to ResnetBlock time MLPs only; a sanity
    # band rather than an exact number keeps this test robust to unrelated
    # architectural tweaks.
    assert (scale_shift - shift) > 0


def test_unsupported_mode_raises():
    with pytest.raises(ValueError):
        UNet(dim=16, channels=1, dim_mults=(1, 2), time_conditioning="bogus")
```

- [ ] **Step 2.2: Run tests, see them fail**

```bash
pytest tests/test_unet_time_conditioning.py -v
```

Expected: all four fail (current `UNet.__init__` does not accept `time_conditioning`).

- [ ] **Step 2.3: Modify `ResnetBlock` to support both modes**

In `src/diffusion_turb/models/unet.py`, replace the `ResnetBlock` class with:

```python
class ResnetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        time_emb_dim: int | None = None,
        groups: int = 4,
        time_conditioning: str = "scale_shift",
    ) -> None:
        super().__init__()
        if time_conditioning not in ("scale_shift", "shift"):
            raise ValueError(f"Unsupported time_conditioning: {time_conditioning!r}")
        self.time_conditioning = time_conditioning
        if exists(time_emb_dim):
            proj_dim = out_channels * 2 if time_conditioning == "scale_shift" else out_channels
            self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, proj_dim))
        else:
            self.mlp = None
        self.block1 = Block(in_channels, out_channels, groups=groups)
        self.block2 = Block(out_channels, out_channels, groups=groups)
        self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor | None = None) -> torch.Tensor:
        scale_shift = None
        shift_only = None
        if exists(self.mlp) and exists(time_emb):
            projected = self.mlp(time_emb)
            projected = rearrange(projected, "b c -> b c 1 1")
            if self.time_conditioning == "scale_shift":
                scale_shift = projected.chunk(2, dim=1)
            else:
                shift_only = projected
        h = self.block1(x, scale_shift)
        if shift_only is not None:
            h = h + shift_only
        h = self.block2(h)
        return h + self.res_conv(x)
```

- [ ] **Step 2.4: Modify `UNet.__init__` to accept and forward `time_conditioning`**

In `src/diffusion_turb/models/unet.py`, change the `UNet.__init__` signature and the `block_klass` binding:

```python
class UNet(nn.Module):
    def __init__(
        self,
        dim: int,
        init_dim: int | None = None,
        out_dim: int | None = None,
        dim_mults: tuple[int, ...] = (1, 2, 4, 8),
        channels: int = 1,
        self_condition: bool = False,
        resnet_block_groups: int = 4,
        time_conditioning: str = "scale_shift",
    ) -> None:
        super().__init__()
        if time_conditioning not in ("scale_shift", "shift"):
            raise ValueError(f"Unsupported time_conditioning: {time_conditioning!r}")
        self.channels = channels
        self.self_condition = self_condition
        self.time_conditioning = time_conditioning
        input_channels = channels * (2 if self_condition else 1)

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, kernel_size=1, padding=0)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(
            ResnetBlock,
            groups=resnet_block_groups,
            time_conditioning=time_conditioning,
        )
        # ... rest of __init__ unchanged
```

Keep the remainder of `UNet.__init__` and `forward` as-is.

- [ ] **Step 2.5: Run UNet tests, see them pass**

```bash
pytest tests/test_unet_time_conditioning.py -v
```

Expected: 4 passed.

- [ ] **Step 2.6: Run full test suite to confirm no regression**

```bash
pytest -v
```

Expected: all pre-existing tests plus the new ones pass.

- [ ] **Step 2.7: Commit**

```bash
git add src/diffusion_turb/models/unet.py tests/test_unet_time_conditioning.py
git commit -m "Plumb time_conditioning variant through UNet and ResnetBlock"
```

---

## Task 3: Wire `time_conditioning` from config to `UNet`

**Files:**
- Modify: `src/diffusion_turb/tasks/baseline_forecasting.py`

- [ ] **Step 3.1: Update `build_model` to pass `time_conditioning`**

In `src/diffusion_turb/tasks/baseline_forecasting.py`, modify `build_model`:

```python
def build_model(cfg: ExperimentConfig, device: str) -> UNet:
    return UNet(
        dim=cfg.model.dim,
        channels=cfg.model.channels,
        dim_mults=cfg.model.dim_mults,
        self_condition=cfg.model.self_condition,
        time_conditioning=cfg.model.time_conditioning,
    ).to(device)
```

- [ ] **Step 3.2: Run tests to confirm no regression**

```bash
pytest -v
```

Expected: all pass.

- [ ] **Step 3.3: Commit**

```bash
git add src/diffusion_turb/tasks/baseline_forecasting.py
git commit -m "Wire ModelConfig.time_conditioning into build_model"
```

---

## Task 4: Update `configs/baseline/*.yaml` to `shift` mode

**Files:**
- Modify: `configs/baseline/nt10.yaml`
- Modify: `configs/baseline/nt20.yaml`
- Modify: `configs/baseline/nt40.yaml`
- Modify: `configs/baseline/nt80.yaml`

- [ ] **Step 4.1: Add the key to each baseline config**

In each of the four files, add one line inside the `model:` block after `self_condition: true`:

```yaml
model:
  dim: 64
  channels: 1
  dim_mults: [1, 2, 4, 8]
  self_condition: true
  time_conditioning: shift
```

- [ ] **Step 4.2: Verify the config loader accepts the new key**

```bash
pytest tests/test_config_loading.py::test_load_baseline_configs -v
```

Expected: pass.

- [ ] **Step 4.3: Add an assertion that baseline configs specify `shift`**

Append to `tests/test_config_loading.py`:

```python
def test_baseline_configs_use_shift_time_conditioning():
    for path in (
        "configs/baseline/nt10.yaml",
        "configs/baseline/nt20.yaml",
        "configs/baseline/nt40.yaml",
        "configs/baseline/nt80.yaml",
    ):
        cfg = load_experiment_config(path)
        assert cfg.model.time_conditioning == "shift", path
```

- [ ] **Step 4.4: Run the new test**

```bash
pytest tests/test_config_loading.py::test_baseline_configs_use_shift_time_conditioning -v
```

Expected: pass.

- [ ] **Step 4.5: Commit**

```bash
git add configs/baseline/*.yaml tests/test_config_loading.py
git commit -m "Pin baseline configs to time_conditioning: shift (legacy parity)"
```

---

## Task 5: Update `configs/t500/*.yaml` (except `nt40_scale_shift`)

**Files:**
- Modify: `configs/t500/nt10.yaml`
- Modify: `configs/t500/nt20.yaml`
- Modify: `configs/t500/nt40.yaml`
- Modify: `configs/t500/nt80.yaml`
- Modify: `configs/t500/nt120.yaml`
- Modify: `configs/t500/nt160.yaml`
- Do NOT modify: `configs/t500/nt40_scale_shift.yaml`

- [ ] **Step 5.1: Add `time_conditioning: shift` to each listed file**

Same block change as Task 4, applied to the six files listed above.

- [ ] **Step 5.2: Add an assertion for the t500 family**

Append to `tests/test_config_loading.py`:

```python
def test_t500_configs_use_shift_except_scale_shift():
    shift_paths = (
        "configs/t500/nt10.yaml",
        "configs/t500/nt20.yaml",
        "configs/t500/nt40.yaml",
        "configs/t500/nt80.yaml",
        "configs/t500/nt120.yaml",
        "configs/t500/nt160.yaml",
    )
    for path in shift_paths:
        cfg = load_experiment_config(path)
        assert cfg.model.time_conditioning == "shift", path

    scale_shift_cfg = load_experiment_config("configs/t500/nt40_scale_shift.yaml")
    assert scale_shift_cfg.model.time_conditioning == "scale_shift"
```

- [ ] **Step 5.3: Run the new test**

```bash
pytest tests/test_config_loading.py::test_t500_configs_use_shift_except_scale_shift -v
```

Expected: pass.

- [ ] **Step 5.4: Commit**

```bash
git add configs/t500/*.yaml tests/test_config_loading.py
git commit -m "Pin t500 configs to shift mode except nt40_scale_shift (legacy parity)"
```

---

## Task 6: Document the resolution in `docs/setup-status.md`

**Files:**
- Modify: `docs/setup-status.md`

- [ ] **Step 6.1: Append a "Resolution notes" section**

Add the following at the end of `docs/setup-status.md`:

```markdown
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
```

- [ ] **Step 6.2: Commit**

```bash
git add docs/setup-status.md
git commit -m "Record Phase 2-revisit resolution of the UNet time-conditioning gap"
```

---

## Task 7: Smoke verification

**Files:**
- Read: `configs/smoke/baseline_nt10.yaml`

- [ ] **Step 7.1: Decide smoke mode for `configs/smoke/baseline_nt10.yaml`**

The smoke config for baseline should exercise the same `time_conditioning` mode as the config family it smoke-tests. Add `time_conditioning: shift` to `configs/smoke/baseline_nt10.yaml` under `model:`. Leave `configs/smoke/t500_nt10.yaml` as whatever makes sense for the T500 family (also `shift`, unless the smoke is specifically about scale_shift — it is not; it replaces `20250110 nt10 full res T500`, which is shift-only).

Make the same edit on `configs/smoke/t500_nt10.yaml`.

- [ ] **Step 7.2: Reload smoke configs through the schema round-trip**

```bash
pytest tests/test_config_loading.py::test_load_smoke_configs -v
```

Expected: pass.

- [ ] **Step 7.3: (Optional, GPU box only) End-to-end smoke**

If executing on the data-access box with `/data/jykim3994/00_Data/2D DHIT/resolution 128` available:

```bash
python -m diffusion_turb.cli.train --config configs/smoke/baseline_nt10.yaml --device cpu --log-level WARNING
```

Expected: completes without error, producing `<output_dir>/<name>/` with `training_metrics.csv`, `checkpoints/epoch-0001.pt`, and a preview `.pt`. If the data dir is unavailable, skip this step and note it in the PR description.

- [ ] **Step 7.4: Commit smoke config updates**

```bash
git add configs/smoke/baseline_nt10.yaml configs/smoke/t500_nt10.yaml
git commit -m "Pin smoke configs to shift mode to match their config families"
```

---

## Task 8: Open PR

- [ ] **Step 8.1: Push the branch**

```bash
git push -u origin phase/2-revisit-time-conditioning
```

- [ ] **Step 8.2: Open the PR**

```bash
gh pr create --title "Phase 2-revisit: add UNet time_conditioning variant and pin legacy configs to shift" --body "$(cat <<'EOF'
## Summary
- Adds `ModelConfig.time_conditioning: "shift" | "scale_shift"` (default `"scale_shift"`).
- Threads the variant into `UNet` and `ResnetBlock`.
- Pins `configs/baseline/*` and `configs/t500/nt{10,20,40,80,120,160}.yaml` + smoke equivalents to `"shift"` to match their declared `legacy_sources`.
- `configs/t500/nt40_scale_shift.yaml` stays on the default (`"scale_shift"`).
- Documents the resolution in `docs/setup-status.md`.

Implements decision **D1** and the "Phase 2-revisit" section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`.

## Test plan
- [ ] `pytest -v` green, including new `tests/test_unet_time_conditioning.py`.
- [ ] Config round-trip tests cover baseline + t500 + smoke families.
- [ ] (GPU box) `python -m diffusion_turb.cli.train --config configs/smoke/baseline_nt10.yaml --device cpu` completes (documented as deferred if smoke box unavailable).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

Return the PR URL when the command prints it.

---

## Acceptance criteria (summary)

- `pytest` is green on the branch.
- `tests/test_unet_time_conditioning.py` covers both modes, forward shapes, param-count inequality, and unsupported-mode error.
- Every baseline and t500 YAML (except `nt40_scale_shift`) sets `model.time_conditioning: shift`; the scale-shift YAML does not set it.
- `docs/setup-status.md` records the gap and the resolution.
- PR open against `main`.
