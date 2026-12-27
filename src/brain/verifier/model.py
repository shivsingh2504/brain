"""PyTorch model and inference wrapper for step-risk scoring."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from brain.verifier.features import hash_features

FEATURE_VERSION = "tokens-1to3gram-crc32-v1"


class StepRiskModel(nn.Module):
    """Mean pooled hashed n-gram embeddings with binary and three-class heads."""

    def __init__(self, num_buckets: int, embed_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.arch = {"num_buckets": num_buckets, "embed_dim": embed_dim, "hidden_dim": hidden_dim, "dropout": dropout}
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        self.body = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.risk_head = nn.Linear(hidden_dim, 1)
        self.class_head = nn.Linear(hidden_dim, 3)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(self.embedding(ids, offsets))
        return self.risk_head(hidden).squeeze(-1), self.class_head(hidden)


def encode(texts: Sequence[str], num_buckets: int, max_features: int) -> tuple[torch.Tensor, torch.Tensor]:
    pieces = [hash_features(text, num_buckets, max_features) for text in texts]
    lengths = [len(piece) for piece in pieces]
    flat = torch.tensor([index for piece in pieces for index in piece], dtype=torch.long)
    offsets = torch.zeros(len(lengths), dtype=torch.long)
    if len(lengths) > 1:
        offsets[1:] = torch.tensor(lengths[:-1], dtype=torch.long).cumsum(0)
    return flat, offsets


def save_checkpoint(
    path: Path, model: StepRiskModel, *, max_features: int, temperature: float, threshold: float
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "architecture": model.arch,
        "features": {"version": FEATURE_VERSION, "num_buckets": model.arch["num_buckets"], "max_features": max_features},
        "calibration": {"temperature": temperature, "threshold": threshold},
        "input": "step_text_only",
    }, path)


class StepRiskScorer:
    def __init__(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        features = checkpoint["features"]
        if features.get("version") != FEATURE_VERSION:
            raise ValueError(f"{path} has unsupported feature version {features.get('version')!r}")
        self.model = StepRiskModel(**checkpoint["architecture"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.num_buckets = int(features["num_buckets"])
        self.max_features = int(features["max_features"])
        self.temperature = float(checkpoint["calibration"]["temperature"])
        self.threshold = float(checkpoint["calibration"]["threshold"])

    @torch.no_grad()
    def score(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        if not texts:
            return []
        risk_logits, class_logits = self.model(*encode(texts, self.num_buckets, self.max_features))
        risks = torch.sigmoid(risk_logits / self.temperature).tolist()
        class_probs = torch.softmax(class_logits, dim=-1).tolist()
        return [
            {"risk": risk, "p_minus1": probs[0], "p_zero": probs[1], "p_plus1": probs[2], "high_risk": risk >= self.threshold}
            for risk, probs in zip(risks, class_probs)
        ]
