"""Live map telemetry for reasoning steps. It reads verifier risk scores but never feeds anything back into them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brain.retrieval.index import PROJECTION_FILE, ReferenceIndex
from brain.retrieval.projection import Projection2D
from brain.retrieval.vectors import StepEncoder
from brain.verifier.model import StepRiskScorer


@dataclass(frozen=True)
class StepTelemetry:
    x: float
    y: float
    neighbors: list[dict[str, Any]]

    @property
    def text_in_train(self) -> bool:
        return any(n["same_text"] for n in self.neighbors)


class MapTelemetry:
    """Places steps on the train map and lists their nearest train references. Input is step text, output is display data."""

    def __init__(self, index_dir: Path, checkpoint_path: Path, k: int = 5, n_probe: int | None = None,
                 projection: Projection2D | None = None) -> None:
        self.index = ReferenceIndex.load(index_dir)
        self.encoder = StepEncoder(checkpoint_path)
        built_with = self.index.provenance["checkpoint_sha256"]
        if self.encoder.checkpoint_sha256 != built_with:
            raise ValueError(
                f"{checkpoint_path} (sha256 {self.encoder.checkpoint_sha256[:12]}) is not the checkpoint the index was "
                f"built from ({built_with[:12]}). Rebuild the index; vectors from two checkpoints are not comparable."
            )
        self.projection = projection or Projection2D.load(index_dir / PROJECTION_FILE)
        self.k, self.n_probe = k, n_probe

    def describe(self, texts: Sequence[str]) -> list[StepTelemetry]:
        if not texts:
            return []
        vectors = self.encoder.encode(list(texts))
        xy = self.projection.transform(vectors).tolist()
        neighbors = self.index.neighbors(vectors, list(texts), self.k, self.n_probe)
        return [StepTelemetry(x, y, rows) for (x, y), rows in zip(xy, neighbors)]


def annotate_steps(texts: Sequence[str], scorer: StepRiskScorer, telemetry: MapTelemetry | None) -> list[dict[str, Any]]:
    """Verifier output first, from step text alone; map telemetry second, as a separate field that nothing reads back."""
    verifier = scorer.score(list(texts))
    placed = telemetry.describe(texts) if telemetry is not None else [None] * len(texts)
    return [{"step": i, "text": text, "verifier": v, "map": m} for i, (text, v, m) in enumerate(zip(texts, verifier, placed))]
