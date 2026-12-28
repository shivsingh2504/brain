from pathlib import Path
from collections.abc import Sequence
import numpy as np
import torch

from brain.verifier.model import StepRiskModel, encode
def load_step_model(check_path:Path)->tuple[StepRiskModel,int,int]:
  check = torch.load(check_path,map_location="cpu",weights_only=True)
  model = StepRiskModel(**check["architecture"])
  model.load_state_dict(check["state_dict"])
  model.eval()
  num_buc = int(check["features"]["num_buckets"])
  max_features = int(check["features"]["max_features"])
  return model,num_buc,max_features

@torch.no_grad()
def embed_steps(
    model: StepRiskModel,
    texts: Sequence[str],
    num_buc: int,
    max_features: int,
) -> np.ndarray:
    if not texts:
        return np.empty((0, model.arch["embed_dim"]), dtype=np.float32)

    ids, off = encode(texts, num_buc, max_features)
    vectors = model.embedding(ids, off)
    return vectors.cpu().numpy().astype(np.float32)