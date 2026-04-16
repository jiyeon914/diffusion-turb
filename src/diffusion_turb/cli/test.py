from __future__ import annotations

import argparse
import logging

from diffusion_turb.config.experiment import load_experiment_config
from diffusion_turb.tasks.baseline_forecasting import test_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a diffusion-turb experiment.")
    parser.add_argument("--config", required=True, help="Path to the experiment YAML config.")
    parser.add_argument("--device", default="cuda", help="Torch device string.")
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    args = parser.parse_args()

    logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", level=getattr(logging, args.log_level.upper()))
    cfg = load_experiment_config(args.config)
    summary = test_baseline(cfg, device=args.device)
    for key, value in summary.items():
        print(f"{key}={value:.10f}")


if __name__ == "__main__":
    main()
