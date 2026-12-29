"""Two-dimensional PCA map fitted on train reference vectors only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class Projection2D:
    """x -> (x - mean) @ components. Deterministic and exact for any new step, so live points land on the same map."""

    mean: torch.Tensor        # (dim,)
    components: torch.Tensor  # (dim, 2)
    explained_variance_ratio: list[float]
    n_fit: int
    fit_on: str = "train"

    @classmethod
    def fit(cls, vectors: torch.Tensor, chunk: int = 65_536) -> Projection2D:
        """Top two eigenvectors of the train covariance, accumulated in float64 so the result does not depend on chunking."""
        n = len(vectors)
        if n < 3:
            raise ValueError("The projection needs at least 3 train vectors.")
        mean = vectors.double().mean(0)
        cov = torch.zeros(vectors.shape[1], vectors.shape[1], dtype=torch.float64)
        for s in range(0, n, chunk):
            centered = vectors[s:s + chunk].double() - mean
            cov += centered.T @ centered
        cov /= n - 1
        values, vecs = torch.linalg.eigh(cov)  # ascending
        top = vecs[:, [-1, -2]]
        # Fix each axis's sign so the largest loading is positive; refits on the same data then give the same map.
        signs = torch.sign(top.gather(0, top.abs().argmax(0, keepdim=True))).squeeze(0)
        top = top * signs
        total = float(values.clamp_min(0).sum()) or 1.0
        ratio = [float(values[-1]) / total, float(values[-2]) / total]
        return cls(mean.float(), top.float(), ratio, n)

    def transform(self, vectors: torch.Tensor) -> torch.Tensor:
        return (vectors - self.mean) @ self.components

    def save(self, path: Path, provenance: dict[str, Any]) -> None:
        torch.save({
            "mean": self.mean, "components": self.components,
            "explained_variance_ratio": self.explained_variance_ratio, "n_fit": self.n_fit, "fit_on": self.fit_on,
            "provenance": provenance,
        }, path)

    @classmethod
    def load(cls, path: Path) -> Projection2D:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["fit_on"] != "train":
            raise ValueError(f"{path} was fitted on {saved['fit_on']!r}; the map transform must be fitted on train only.")
        return cls(saved["mean"], saved["components"], list(saved["explained_variance_ratio"]), int(saved["n_fit"]))
