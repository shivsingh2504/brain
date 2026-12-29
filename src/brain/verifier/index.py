from pathlib import Path
import json
import numpy as np
import hnswlib
from brain.data.ids import normal_text

class StepIndex:
  def __init__(self,index:hnswlib.Index,metadata:list[dict]):
    self.index = index
    self.metadata = metadata
    
  @classmethod
  def build(
    cls,
    vectors:np.ndarray,
    rows: list[dict],
    *,
    neighbors: int = 10,
    hnsw_m : int  = 16,
    ef_con : int = 200,
    ef_search : int = 64,
    seed : int = 1234,
  ) -> "StepIndex":
    if len(vectors)!= len(rows):
      raise ValueError("vectors and rows must have the same length")
    if not rows:
      raise ValueError("cannot build an index with no rows")
    if any(row.get("split")!= "train" for row in rows):
      raise ValueError("the HNSW index may contain train rows only")
    unique : dict[str,tuple[np.ndarray,dict]] = {}
    for v,r in zip(vectors,rows):
      text_key = normal_text(r["text"])
      unique.setdefault(text_key, (v,r))
    metadata = {}
    kept = []
    for v , r in unique.values():
      kept.append(v)
      metadata.append({
        "step_id": r.get("step_id"),
        "problem_id": r.get("problem_id"),
        "text": r["text"],
        "label3": r.get("label3"),
        "prefix_hash": r.get("prefix_hash"),
      })
    matrix = np.asarray(kept,dtype = np.float32)
    if matrix.ndim != 2:
      raise ValueError("vectors must be a 2D matrix")
    index  = hnswlib.Index(space = "cosine",dim = matrix.shape[1])
    index.init_index(
      max_elements = len(metadata),
      ef_construction = ef_con,
      M = hnsw_m,
      random_seed = seed
    )
    index.add_items(matrix,np.arange(len(metadata),dtype=np.int32))
    index.set_ef(max(ef_search,neighbors))
    return cls(index,metadata)
  
  def save(self, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    self.index.save_index(str(directory / "steps.hnsw"))
    (directory / "metadata.json").write_text(
      json.dumps(self.metadata, ensure_ascii=False),
      encoding="utf-8",
  )
  def query(self, vector: np.ndarray, k: int = 10) -> list[dict]:
        if k < 1:
            raise ValueError("k must be positive")
        query_vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        labels, distances = self.index.knn_query(
            query_vector,
            k=min(k, len(self.metadata)),
        )
        return [
            {**self.metadata[int(label)], "distance": float(distance)}
            for label, distance in zip(labels[0], distances[0])] 
    