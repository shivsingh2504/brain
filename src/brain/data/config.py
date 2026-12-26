"""Configuration for the local PRM800K data preparation pipeline."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DataConfig:
    prm800k_data_dir: Path
    math_splits_dir: Path
    output_dir: Path
    split_salt: str = "brain-phase0-v1"
    val_salt: str = "brain-phase0-val-v1"
    val_percent: int = 10
    near_duplicate_threshold: float = 0.9
    shingle_size: int = 5
    compress_steps: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.val_percent <= 99:
            raise ConfigError("split.val_percent must be an integer from 1 to 99")
        if not 0 < self.near_duplicate_threshold <= 1:
            raise ConfigError("split.near_duplicate_threshold must be in (0, 1]")
        if self.shingle_size < 1:
            raise ConfigError("split.shingle_size must be positive")


def load_config(path: Path, **overrides: Path | None) -> DataConfig:
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Cannot read config {path}: {exc}") from exc
    allowed = {
        "paths": {"prm800k_data_dir", "math_splits_dir", "output_dir"},
        "split": {"split_salt", "val_salt", "val_percent", "near_duplicate_threshold", "shingle_size"},
        "output": {"compress_steps"},
    }
    values: dict[str, object] = {}
    for table, entries in raw.items():
        if table not in allowed or not isinstance(entries, dict):
            raise ConfigError(f"Unknown or invalid config table [{table}]")
        unknown = set(entries) - allowed[table]
        if unknown:
            raise ConfigError(f"Unknown keys in [{table}]: {', '.join(sorted(unknown))}")
        values.update(entries)
    values.update({key: value for key, value in overrides.items() if value is not None})
    missing = allowed["paths"] - values.keys()
    if missing:
        raise ConfigError(f"Missing path settings: {', '.join(sorted(missing))}")
    for key in allowed["paths"]:
        values[key] = Path(values[key])
    return DataConfig(**values)
