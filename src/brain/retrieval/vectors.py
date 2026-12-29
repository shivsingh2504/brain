"""Step vectors for retrieval and the map, read from the frozen Phase 2 checkpoint."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from brain.verifier.model import StepRiskScorer, encode

REPRESENTATION = "verifier-hidden-relu-l2-v1"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class StepEncoder:
    """Unit-length vectors from the verifier's hidden layer (EmbeddingBag, Linear, ReLU), the layer its heads read.

    This loads its own copy of the checkpoint and only runs the layers below the heads, in eval mode and without
    gradients. It never writes the checkpoint and never sees the scorer that produces risk scores.
    """

    def __init__(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing verifier checkpoint {checkpoint_path}. Phase 3 reads the Phase 2 checkpoint.")
        loaded = StepRiskScorer(checkpoint_path)
        self.model = loaded.model
        self.num_buckets = loaded.num_buckets
        self.max_features = loaded.max_features
        self.dim = int(self.model.arch["hidden_dim"])
        self.checkpoint_sha256 = file_sha256(checkpoint_path)

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 4096) -> torch.Tensor:
        out = torch.empty(len(texts), self.dim)
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            hidden = self.model.body(self.model.embedding(*encode(chunk, self.num_buckets, self.max_features)))
            out[start:start + len(chunk)] = F.normalize(hidden, dim=1)
        return out
