from __future__ import anntations
import torch
import torch.nn as nn
from pathlib import Path
from typing import Any
from collections.abc import Sequence
from brain.verifier.features import hash_features


FEATURE_VERSION = "tokens-1to3gram-crc32-v1"

class StepRiskModel(nn.Module):
  def __init__(self,num_buc:int,embed_dim:int,hidden_dim:int,dropout:float)->None:
    super().__init__()
    self.arch = {"num_buckets": num_buc, "embed_dim": embed_dim, "hidden_dim": hidden_dim, "dropout": dropout}
    self.embedd = nn.EmbeddingBag(num_buc,embed_dim,mode ="mean")
    self.body = nn.Sequential(nn.Linear(embed_dim,hidden_dim),nn.ReLU(),nn.Dropout(dropout))
    self.risk_head = nn.Linear(hidden_dim,1)
    self.class_head = nn.Linear(hidden_dim,3)
  
  def forward(self,ids:torch.Tensor,off:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    hidden = self.body(self.embedding(ids,off))
    return self.risk_head(hidden).squeeze(-1),self.class_head(hidden)

def encode(texts: Sequence[str],num_buc:int,max_features:int)->tuple[torch.Tensor,torch.Tensor]:
  pieces = [hash_features(text,num_buc,max_features) for text in texts]
  flat = torch.tensor([i for p in pieces for i in p],dtype = torch.long)
  off = torch.tensor([0] + [len(p) for p in pieces[:1]],dtype = torch.long).cumsum(0)
  return flat,off


def save_check(path: Path, model: StepRiskModel, *, max_features: int, temperature: float, threshold: float) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": model.arch,
            "features": {"version": FEATURE_VERSION, "num_buckets": model.arch["num_buckets"], "max_features": max_features},
            "calibration": {"temperature": temperature, "threshold": threshold},
            "input": "step_text_only",
        },
        path,
    )

class StepRiskScorer:
   

    def __init__(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        features = checkpoint["features"]
        if features.get("version") != FEATURE_VERSION:
            raise ValueError(f"{path} uses features {features.get('version')!r}; this code expects {FEATURE_VERSION!r}.")
        self.model = StepRiskModel(**checkpoint["architecture"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.num_buckets = int(features["num_buc"])
        self.max_features = int(features["max_features"])
        self.temperature = float(checkpoint["calibration"]["temperature"])
        self.threshold = float(checkpoint["calibration"]["threshold"])

    @torch.no_grad()
    def score(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        risk_logits, class_logits = self.model(*encode(texts, self.num_buckets, self.max_features))
        risks = torch.sigmoid(risk_logits / self.temperature).tolist()
        probs = torch.softmax(class_logits, dim=-1).tolist()
        return [
            {"risk": r, "p_minus1": p[0], "p_zero": p[1], "p_plus1": p[2], "high_risk": r >= self.threshold}
            for r, p in zip(risks, probs)
        ]