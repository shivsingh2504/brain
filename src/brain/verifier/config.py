from __future__ import annotations
import tomllib
from dataclasses import dataclass
from pathlib import Path

_TABLES = {
    "paths": {"steps_path", "manifest_path", "output_dir"},
    "features": {"num_buckets", "max_features"},
    "model": {"embed_dim", "hidden_dim", "dropout"},
    "train": {"epochs", "patience", "batch_size", "learning_rate", "weight_decay", "aux_weight", "seed", "threads"},
    "eval": {"ece_bins", "bootstrap_resamples"},
}

class VerifierConfigError(ValueError):
    pass
  
@dataclass(frozen=True)
class VerifierConfig:
    steps_path: Path
    manifest_path: Path
    output_dir: Path
    num_buckets: int = 262_144
    max_features: int = 512
    embed_dim: int = 64
    hidden_dim: int = 128
    dropout: float = 0.2
    epochs: int = 6
    patience: int = 2
    batch_size: int = 512
    learning_rate: float = 0.002
    weight_decay: float = 0.0
    aux_weight: float = 0.5
    seed: int = 1234
    threads: int = 0
    ece_bins: int = 15
    bootstrap_resamples: int = 1000
    
    def __post_init__(self) -> None:
        checks = [
            (self.num_buckets >= 2, "features.num_buckets must be at least 2"),
            (self.max_features >= 1, "features.max_features must be positive"),
            (self.embed_dim >= 1 and self.hidden_dim >= 1, "model dimensions must be positive"),
            (0 <= self.dropout < 1, "model.dropout must be in [0, 1)"),
            (self.epochs >= 1 and self.patience >= 1, "train.epochs and train.patience must be positive"),
            (self.batch_size >= 1, "train.batch_size must be positive"),
            (self.learning_rate > 0, "train.learning_rate must be positive"),
            (self.weight_decay >= 0 and self.aux_weight >= 0, "train.weight_decay and train.aux_weight must be non-negative"),
            (self.threads >= 0, "train.threads must be 0 (PyTorch default) or positive"),
            (self.ece_bins >= 1, "eval.ece_bins must be positive"),
            (self.bootstrap_resamples >= 0, "eval.bootstrap_resamples must be 0 (off) or positive"),
        ]
        for ok, message in checks:
            if not ok:
                raise VerifierConfigError(message)
  
def load_config(path: Path) -> VerifierConfig:
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise VerifierConfigError(f"Cannot read config {path}: {exc}") from exc
    values: dict[str, object] = {}
    for table, entries in raw.items():
        if table not in _TABLES or not isinstance(entries, dict):
            raise VerifierConfigError(f"{path}: unknown or invalid table [{table}]")
        unknown = set(entries) - _TABLES[table]
        if unknown:
            raise VerifierConfigError(f"{path}: unknown keys in [{table}]: {', '.join(sorted(unknown))}")
        values.update(entries)
    missing = _TABLES["paths"] - values.keys()
    if missing:
        raise VerifierConfigError(f"{path}: missing path settings: {', '.join(sorted(missing))}")
    for key in _TABLES["paths"]:
        values[key] = Path(values[key])
    return VerifierConfig(**values)