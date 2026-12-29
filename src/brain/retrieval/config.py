"""Configuration for Phase 3 reference-step retrieval and the 2D map."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

_TABLES = {
    "paths": {"steps_path", "manifest_path", "checkpoint_path", "index_dir", "report_dir"},
    "index": {"n_lists", "kmeans_sample", "kmeans_iters", "encode_batch_size", "seed", "threads"},
    "eval": {"query_split", "n_queries", "k", "n_probe", "n_probe_sweep"},
    "map": {"points_per_label", "neighbors_shown"},
}
QUERY_SPLITS = ("val_select", "val_calibrate")


class RetrievalConfigError(ValueError):
    """The retrieval config is missing, malformed, or points at a frozen split."""


@dataclass(frozen=True)
class RetrievalConfig:
    steps_path: Path
    manifest_path: Path
    checkpoint_path: Path
    index_dir: Path
    report_dir: Path
    n_lists: int = 1024
    kmeans_sample: int = 200_000
    kmeans_iters: int = 15
    encode_batch_size: int = 4096
    seed: int = 1234
    threads: int = 0
    query_split: str = "val_select"
    n_queries: int = 1000
    k: int = 10
    n_probe: int = 64
    n_probe_sweep: tuple[int, ...] = (4, 8, 16, 32, 64)
    points_per_label: int = 8000
    neighbors_shown: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(self, "n_probe_sweep", tuple(self.n_probe_sweep))
        checks = [
            (self.n_lists >= 1, "index.n_lists must be positive"),
            (self.kmeans_sample >= self.n_lists, "index.kmeans_sample must be at least index.n_lists"),
            (self.kmeans_iters >= 1, "index.kmeans_iters must be positive"),
            (self.encode_batch_size >= 1, "index.encode_batch_size must be positive"),
            (self.threads >= 0, "index.threads must be 0 (PyTorch default) or positive"),
            (self.query_split in QUERY_SPLITS,
             f"eval.query_split must be one of {', '.join(QUERY_SPLITS)}; test stays frozen after Phase 2"),
            (self.n_queries >= 1 and self.k >= 1, "eval.n_queries and eval.k must be positive"),
            (1 <= self.n_probe <= self.n_lists, "eval.n_probe must be in [1, index.n_lists]"),
            (all(1 <= p <= self.n_lists for p in self.n_probe_sweep), "eval.n_probe_sweep values must be in [1, index.n_lists]"),
            (self.points_per_label >= 1 and self.neighbors_shown >= 1, "map settings must be positive"),
        ]
        for ok, message in checks:
            if not ok:
                raise RetrievalConfigError(message)


def load_config(path: Path) -> RetrievalConfig:
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RetrievalConfigError(f"Cannot read config {path}: {exc}") from exc
    values: dict[str, object] = {}
    for table, entries in raw.items():
        if table not in _TABLES or not isinstance(entries, dict):
            raise RetrievalConfigError(f"{path}: unknown or invalid table [{table}]")
        unknown = set(entries) - _TABLES[table]
        if unknown:
            raise RetrievalConfigError(f"{path}: unknown keys in [{table}]: {', '.join(sorted(unknown))}")
        values.update(entries)
    missing = _TABLES["paths"] - values.keys()
    if missing:
        raise RetrievalConfigError(f"{path}: missing path settings: {', '.join(sorted(missing))}")
    for key in _TABLES["paths"]:
        values[key] = Path(values[key])
    return RetrievalConfig(**values)
