# Phase 5-revisit — T500 Family Verification Under Shift Mode

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-verify the `configs/t500/*` family (now pinned to `time_conditioning: shift` in Phase 2-revisit) by running end-to-end on the data-access box, and — if Tier 2 guardrail is active — capture a frozen-seed numeric parity reference against legacy T500 output.

**Architecture:** This phase is verification-heavy, not code-heavy. The only code change is capturing a parity-test fixture and test harness (Tier 2 activation). If the data-access box is unavailable for full runs, Phase 5-revisit can still produce Tier 1 smoke evidence and defer Tier 2.

**Tech Stack:** pytest; no new dependencies. Requires access to legacy reference outputs under `~/research/legacy/diffusion-turb-raw/20250110 nt* full res T500/` if any post-training artifacts were preserved there (e.g., a saved checkpoint to re-run the test path against).

**Spec references:** "Phase 5-revisit" section of `docs/superpowers/specs/2026-04-19-refactor-phase3-7-design.md`. Decision **D5** defines Tier 2.

**Prerequisite:** Phase 3 merged to `main`. Phase 2-revisit implicitly merged (configs already at `shift`).

---

## Preflight

- [ ] **Step 0: Branch from main**

```bash
git switch main
git pull --ff-only origin main
git switch -c phase/5-revisit-t500-shift
```

- [ ] **Step 1: Confirm access to the data-access box**

This phase requires `/data/jykim3994/00_Data/2D DHIT/resolution 128`. If executing somewhere without that mount:

1. Skip Tasks 1–3 locally; instead, push the branch and re-run those tasks from a shell that has the mount.
2. Tasks 4–5 (Tier 2 fixture + test harness) still need access to one legacy reference run — if that also is unavailable, defer Tier 2 and mark Task 4–5 as `[skip]` in the PR.

Record the chosen path in the PR description.

---

## Task 1: Tier 1 smoke sweep on t500 configs

**Files:**
- No code changes.

- [ ] **Step 1.1: Pick the configs to sweep**

Candidates: `configs/t500/nt{10,20,40,80,120,160}.yaml`. For Tier 1 we only need representative coverage: run `nt10` and `nt40` at a reduced epoch count (e.g., override `train.epochs: 1` inline by creating a temporary copy).

Create a temp copy:

```bash
cp configs/t500/nt10.yaml /tmp/t500_nt10_smoke.yaml
sed -i 's/epochs: 100/epochs: 1/' /tmp/t500_nt10_smoke.yaml
sed -i 's/checkpoint_every: 25/checkpoint_every: 1/' /tmp/t500_nt10_smoke.yaml
sed -i 's/train_count: 500/train_count: 8/' /tmp/t500_nt10_smoke.yaml
sed -i 's/test_count: 50/test_count: 4/' /tmp/t500_nt10_smoke.yaml
sed -i 's/batch_size: 50/batch_size: 4/' /tmp/t500_nt10_smoke.yaml
```

(Equivalent hand edits are fine; keep `train_count >= test_count` to avoid surprising loaders.)

- [ ] **Step 1.2: Run reduced-epoch train + test**

```bash
python -m diffusion_turb.cli.train --config /tmp/t500_nt10_smoke.yaml --device cpu --log-level WARNING
python -m diffusion_turb.cli.test --config /tmp/t500_nt10_smoke.yaml --device cpu --log-level WARNING
```

Expected: both commands complete, `<output_dir>/nt10_t500/checkpoints/epoch-0001.pt` and `test_epoch_0001.pt` exist.

- [ ] **Step 1.3: Repeat for nt40**

Same procedure with `configs/t500/nt40.yaml`.

- [ ] **Step 1.4: Record results**

Write the run log and resulting metrics into `docs/superpowers/notes/2026-04-XX-phase5-revisit-tier1.md` (replace XX with today's date). Include:

- Which configs ran (nt10, nt40, any others).
- Final training loss per config.
- `corr_mean`, `mse_mean` from `cli/test` stdout (or copy from the generated `test_summary_epoch_0001.txt`).
- Any warnings emitted.

- [ ] **Step 1.5: Commit the notes**

```bash
git add docs/superpowers/notes/2026-04-XX-phase5-revisit-tier1.md
git commit -m "Record Phase 5-revisit Tier 1 smoke results"
```

---

## Task 2: Full-case one-config dry run (Tier 2 activation candidate)

If the data-access box has GPU time available, this is the trigger for activating Tier 2.

**Files:**
- No code changes.

- [ ] **Step 2.1: Pick one t500 config for a full run**

Recommended: `configs/t500/nt40.yaml` (balanced lead-time, standard batch).

- [ ] **Step 2.2: Run full train + test**

```bash
python -m diffusion_turb.cli.train --config configs/t500/nt40.yaml --device cuda
python -m diffusion_turb.cli.test  --config configs/t500/nt40.yaml --device cuda
```

Expected: completes without error. Final `corr_avg`, `mse_avg` within the neighborhood of the legacy `20250110 nt40 full res T500` run (if that reference is accessible).

- [ ] **Step 2.3: Record completion in the notes file**

Append to the Tier 1 notes file from Task 1, or split into a Tier 2 candidate notes file. Include resource usage (`torch.cuda.max_memory_allocated`), wall time, and summary metrics.

- [ ] **Step 2.4: Commit**

```bash
git add docs/superpowers/notes/2026-04-XX-phase5-revisit-tier1.md
git commit -m "Record full nt40 t500 run as Tier 2 activation evidence"
```

---

## Task 3: Tier 2 frozen-seed fixture

If Task 2 produced a plausible run and a legacy reference is available, capture a tiny deterministic fixture to pin parity.

**Files:**
- Create: `tests/fixtures/t500_shift_reference.pt` (small binary fixture; ~few hundred KB)
- Create: `tests/test_tier2_parity.py`
- Create: `scripts/capture_tier2_reference.py` (driver used to regenerate the fixture)

The fixture is a deterministic, short output of a seeded run (e.g., 1 epoch, tiny counts) under `"shift"` mode. It is compared to a legacy reference produced under equivalent config.

- [ ] **Step 3.1: Write the capture script**

Create `scripts/capture_tier2_reference.py`:

```python
"""Capture a tiny, seeded shift-mode output as the Tier 2 parity reference.

Usage:
    python scripts/capture_tier2_reference.py \
        --config /tmp/t500_nt10_tier2.yaml \
        --seed 0 \
        --out tests/fixtures/t500_shift_reference.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from diffusion_turb.config.experiment import load_experiment_config
from diffusion_turb.tasks.baseline_forecasting import test_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = load_experiment_config(args.config)
    summary = test_baseline(cfg, device=args.device)

    run_dir = Path(cfg.paths.output_dir) / cfg.name
    artifact_path = run_dir / f"test_epoch_{cfg.test.checkpoint_epoch:04d}.pt"
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)

    reference = {
        "summary": summary,
        "corr_avg": artifact["corr_avg"].to(torch.float64),
        "mse_avg": artifact["mse_avg"].to(torch.float64),
        "time_values": artifact["time_values"],
        "seed": args.seed,
        "config_name": cfg.name,
        "time_conditioning": cfg.model.time_conditioning,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(reference, args.out)
    print(f"Wrote reference to {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3.2: Run it to produce the fixture**

Prepare a tiny seeded config (e.g., 1 epoch, train_count=4, test_count=2, same shift-mode settings) and capture:

```bash
python scripts/capture_tier2_reference.py \
    --config /tmp/t500_tier2_seeded.yaml \
    --seed 0 \
    --out tests/fixtures/t500_shift_reference.pt
```

- [ ] **Step 3.3: Write the parity test**

Create `tests/test_tier2_parity.py`:

```python
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REFERENCE_PATH = Path(__file__).parent / "fixtures" / "t500_shift_reference.pt"
# Tolerance: legacy used float64 throughout; matmul on GPU can drift, CPU should be tight.
ABS_TOL = 1e-6
REL_TOL = 1e-4


pytestmark = pytest.mark.skipif(
    not REFERENCE_PATH.exists(),
    reason="Tier 2 reference fixture not present. Regenerate with scripts/capture_tier2_reference.py.",
)


def test_t500_shift_parity(tmp_path):
    ref = torch.load(REFERENCE_PATH, map_location="cpu", weights_only=False)
    # The test regenerates using the same seed + same tiny config it was captured against.
    # The captured reference records `config_name`; we expect a matching yaml to live
    # under configs/fixtures/ (add in Step 3.4 below) or be synthesized here.
    config_path = Path(__file__).parent / "fixtures" / "t500_shift_tier2_seeded.yaml"
    assert config_path.exists(), "Tier 2 config fixture missing"

    subprocess.run(
        [sys.executable, "-m", "diffusion_turb.cli.test", "--config", str(config_path), "--device", "cpu"],
        check=True,
    )
    # Load the just-written artifact.
    import yaml
    payload = yaml.safe_load(config_path.read_text())
    run_dir = Path(payload["paths"]["output_dir"]) / payload["name"]
    epoch = payload["test"]["checkpoint_epoch"]
    artifact = torch.load(run_dir / f"test_epoch_{epoch:04d}.pt", map_location="cpu", weights_only=False)

    assert torch.allclose(artifact["corr_avg"], ref["corr_avg"], atol=ABS_TOL, rtol=REL_TOL)
    assert torch.allclose(artifact["mse_avg"], ref["mse_avg"], atol=ABS_TOL, rtol=REL_TOL)
```

- [ ] **Step 3.4: Commit the reference fixture**

```bash
git add tests/fixtures/t500_shift_reference.pt scripts/capture_tier2_reference.py tests/test_tier2_parity.py tests/fixtures/t500_shift_tier2_seeded.yaml
git commit -m "Tier 2: freeze t500 shift-mode parity reference and harness"
```

Note: if the fixture is larger than a few hundred KB, consider `git lfs` or a smaller seeded case.

---

## Task 4: Update `docs/setup-status.md`

**Files:**
- Modify: `docs/setup-status.md`

- [ ] **Step 4.1: Append "Tier 2 activation" note**

Add under `## Resolution notes (Phase 2-revisit, ...)`:

```markdown
## Tier 2 activation (Phase 5-revisit, 2026-04-XX)

A seeded t500 shift-mode reference was captured at `tests/fixtures/t500_shift_reference.pt`
and is compared by `tests/test_tier2_parity.py`. Tier 2 parity is now the
acceptance bar for any subsequent refactor that touches training or inference
on the `shift` mode. Regenerate the fixture with
`scripts/capture_tier2_reference.py` only when an intentional behavioral change
is merged.
```

If Tier 2 is **not** activated in this phase (fixture cannot be produced), add an alternative note:

```markdown
## Tier 2 activation deferred

Phase 5-revisit ran Tier 1 smoke but did not activate Tier 2 because <reason>.
Tier 2 remains pending until a future phase produces the reference fixture.
```

- [ ] **Step 4.2: Commit**

```bash
git add docs/setup-status.md
git commit -m "Record Tier 2 activation status from Phase 5-revisit"
```

---

## Task 5: Open PR

- [ ] **Step 5.1: Push + PR**

```bash
git push -u origin phase/5-revisit-t500-shift
gh pr create --title "Phase 5-revisit: t500 shift-mode verification (+ Tier 2 if activated)" --body "$(cat <<'EOF'
## Summary
- Documents Tier 1 smoke runs on `configs/t500/nt10` and `configs/t500/nt40`.
- (If activated) Captures a Tier 2 parity reference and test harness under `tests/fixtures/` and `tests/test_tier2_parity.py`.
- Updates `docs/setup-status.md` with the activation status.

Implements the Phase 5-revisit acceptance criteria and, when the GPU box is available, activates decision **D5**'s Tier 2.

## Test plan
- [ ] `pytest -v` green (Tier 2 test skipped if fixture absent).
- [ ] Tier 1 smoke log attached to the PR.
- [ ] (If Tier 2) Documented in `docs/setup-status.md` under "Tier 2 activation".

🤖 Generated with [Claude Code](https://claude.com/claude-code)
EOF
)"
```

---

## Acceptance criteria (summary)

- Tier 1 smoke evidence recorded in `docs/superpowers/notes/` for at least `configs/t500/nt10` and `configs/t500/nt40`.
- (Tier 2 activation) parity reference + test harness committed and passing.
- `docs/setup-status.md` updated.
- PR opened against `main`.
- If Tier 2 is deferred, the PR description explicitly says so, and the decision (which data wasn't available) is captured in the notes file.
