"""Typed configuration loader for MetroSense."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class SensorSpec(BaseModel):
    name: str
    unit: str
    min_bound: float
    max_bound: float
    description: str = ""


class SensorsConfig(BaseModel):
    analog: list[SensorSpec]
    digital: list[SensorSpec]

    @property
    def all_names(self) -> list[str]:
        return [s.name for s in self.analog] + [s.name for s in self.digital]

    @property
    def all_specs(self) -> dict[str, SensorSpec]:
        return {s.name: s for s in (self.analog + self.digital)}


class FailureEpisode(BaseModel):
    episode_id: str
    start_time: str
    end_time: str
    failure_type: str
    severity: str
    maintenance_note: str = ""


class SplitsConfig(BaseModel):
    train_start: str
    train_end: str
    calibration_start: str
    calibration_end: str
    test_start: str
    test_end: str


class WindowingConfig(BaseModel):
    window_size: int = 60
    stride: int = 12
    max_gap_seconds: float = 120.0
    sampling_nominal_seconds: float = 10.0


class DecisionConfig(BaseModel):
    calibration_quantile: float = 0.998
    hysteresis_trigger_k: int = 3
    hysteresis_clear_m: int = 5
    dedup_cooldown_minutes: int = 180
    near_failure_precursor_hours: int = 48


class DatasetConfig(BaseModel):
    name: str
    url: str
    download_url: str
    doi: str
    license: str


class MetroSenseConfig(BaseModel):
    seed: int = 42
    asset_id: str = "APU-METRO-PT3-01"
    asset_name: str = "Metro Train Air Production Unit (Compressor)"
    dataset: DatasetConfig
    splits: SplitsConfig
    windowing: WindowingConfig
    decision: DecisionConfig
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    sensors: SensorsConfig
    failure_episodes: list[FailureEpisode]


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> MetroSenseConfig:
    root = get_project_root()
    path = Path(config_path or os.getenv("METROSENSE_CONFIG_PATH") or (root / "config" / "default.yaml"))
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return MetroSenseConfig.model_validate(raw)
