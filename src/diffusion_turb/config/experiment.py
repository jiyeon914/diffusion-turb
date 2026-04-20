from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class PathsConfig:
    data_dir: str
    output_dir: str


@dataclass(slots=True)
class DataConfig:
    data_res: int = 128
    seq_length: int = 100
    lead_time: int = 40
    start: int = 150
    train_count: int = 500
    val_count: int = 100
    test_count: int = 50
    channels: int = 1
    num_workers: int = 4

    @property
    def use_data(self) -> int:
        return self.seq_length + self.lead_time + 1


@dataclass(slots=True)
class ModelConfig:
    dim: int = 64
    channels: int = 1
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
    self_condition: bool = True
    time_conditioning: str = "scale_shift"


@dataclass(slots=True)
class DiffusionConfig:
    time_steps: int = 500
    beta_start: float = 1e-4
    beta_end: float = 0.02
    sampling_timesteps: int | None = None
    ddim_eta: float = 0.0
    sample_mode: str = "xt_eps"


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    lr: float = 9e-5
    checkpoint_every: int = 25
    summary: bool = True


@dataclass(slots=True)
class TestConfig:
    checkpoint_epoch: int = 100
    batch_size: int | None = None
    export_predictions: bool = False
    export_first_n_cases: int = 2


@dataclass(slots=True)
class ExperimentConfig:
    name: str
    legacy_sources: list[str]
    paths: PathsConfig
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    test: TestConfig = field(default_factory=TestConfig)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config at {path} must be a mapping.")
    return payload


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _load_yaml(path)
    try:
        return ExperimentConfig(
            name=raw["name"],
            legacy_sources=list(raw.get("legacy_sources", [])),
            paths=PathsConfig(**raw["paths"]),
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            diffusion=DiffusionConfig(**raw.get("diffusion", {})),
            train=TrainConfig(**raw.get("train", {})),
            test=TestConfig(**raw.get("test", {})),
        )
    except KeyError as exc:
        raise ValueError(f"Missing required config section: {exc.args[0]}") from exc
