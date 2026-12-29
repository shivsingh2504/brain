from pathlib import Path
import joblib
import numpy as np
import umap

class StepMap:
  def __init__(self,mapper:umap.UMAP):
    self.mapper = mapper
    
  @classmethod
  def fit(
    cls,
    train_vec : np.ndarray,
    *,
    sample_size : int = 20_000,
    n_neighbors: int =15,
    min_dist : float = 0.1,
    seed : int = 1234
  )->tuple["StepMap",np.ndarray]:
    vectors = np.asarray(train_vec,dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) < 3:
      raise ValueError("UMAP needs a 2D vector matrix with at least 3 rows")
    rng = np.random.default_rng(seed)
    count = min(sample_size,len(vectors))
    chosen = np.sort(rng.choice(len(vectors),size = count,replace = False))
    sample = vectors[chosen]
    mapper = umap.UMAP(
      n_components=2,
      n_neighbors=min(n_neighbors, len(sample) - 1),
      min_dist=min_dist,
      metric="cosine",
      random_state=seed,
      transform_seed=seed,
      n_jobs=1,
    )
    coordinates = mapper.fit_transform(sample).astype(np.float32)
    return cls(mapper), coordinates
  
  def transform(self, vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2:
      raise ValueError("vectors must be a 2D matrix")
    return self.mapper.transform(values).astype(np.float32)

  def save(self, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(self.mapper, path)

  @classmethod
  def load(cls, path: Path) -> "StepMap":
    return cls(joblib.load(path))
    