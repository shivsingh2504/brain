from __future__ import annotations
import tomllib
from dataclasses import dataclass
from pathlib import Path

_TABLES = {
    "paths": {"prm800k_data_dir", "math_splits_dir", "output_dir"},
    "split": {"split_salt", "val_salt", "val_percent", "near_duplicate_threshold", "shingle_size"},
    "output": {"compress_steps"},
}

@dataclass(frozen=True)
class DataConfig:
  prm800_data_dir : Path
  math_split_dir : Path
  out_dir: Path
  split_salt: str = "brain-phase0-v1"
  val_salt : str = "brain-phase0-val-v1"
  val_per : int = 10
  near_dup : float = 0.9
  shingle_size : int = 5
  com_steps : bool = True
  def __post_init__(self) -> None:
    if not (isinstance(self.val_percent, int) and 0 < self.val_percent < 100):
      raise ValueError("split.val_percent must be an integer from 1 to 99.")
    if not 0 < self.near_duplicate_threshold <= 1:
      raise ValueError("split.near_duplicate_threshold must be greater than 0 and at most 1.")
    if not (isinstance(self.shingle_size, int) and self.shingle_size >= 1):
      raise ValueError("split.shingle_size must be a positive integer.")
    if not isinstance(self.compress_steps, bool):
      raise ValueError("output.compress_steps must be true or false.")
    
def load_config(path: Path, **overrides: Path | None) -> DataConfig:
  with path.open("rb") as f:
    raw = tomllib.load(f)
  val : dict = {}
  for table,ent in raw.items():
    allow = _TABLES.get(table)
    if allow is None or not isinstance(ent, dict):
      raise ValueError(f"{path}: unknown table [{table}]. Expected: {', '.join(_TABLES)}.")
    unk = set(ent) - allow
    if unk:
      raise ValueError(f"{path}: unknown keys in [{table}]: {', '.join(sorted(unk))}.")
    val.update(ent)
  val.update({k:val for K , val in overrides.items() if val is not None})
  miss = sorted(_TABLES["paths"] - set(val))
  if miss :
    names = ", ".join(f"paths{k}" for k in miss)
    raise ValueError(f"{path}: set {names} in the config or pass the matching command-line option.")
  for k in _TABLES["paths"]:
    val[k] = Path(val[k])
  return DataConfig(**val)
