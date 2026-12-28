from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class RetrivalConfig:
  steps_path : Path
  check_path: Path
  output_dir : Path
  neighbor : int
  hnsw_m : int
  ef_con : int = 200
  ef_search : int = 64
  map_sample_size : int = 20_000
  seed : int = 1234
  
  def __post_init__(self):
    if self.neighbor < 1 :
      raise ValueError("neighbors must be positive")
    if self.hnsw_m < 2:
      raise ValueError("hnsw_m must be at least 2")
    if self.ef_search < self.neighbor:
      raise ValueError("ef_search must be at least neighbors")
    if self.ef_con < self.neighbor:
      raise ValueError("ef_construction must be at least neighbors")
    if self.map_sample_size < 100:
      raise ValueError("map_sample_size must be at least 100")
    