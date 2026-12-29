"""Exact and IVF (inverted-file) cosine search over train reference vectors, in plain PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from brain.data.ids import normal_text
from brain.retrieval.references import References

INDEX_FILE = "index.pt"
REFERENCES_FILE = "references.jsonl.gz"
PROJECTION_FILE = "projection.pt"


def _assign(x: torch.Tensor, centroids: torch.Tensor, chunk: int = 65_536) -> torch.Tensor:
    return torch.cat([(x[s:s + chunk] @ centroids.T).argmax(1) for s in range(0, len(x), chunk)])


def spherical_kmeans(x: torch.Tensor, k: int, iters: int, generator: torch.Generator) -> torch.Tensor:
    centroids = x[torch.randperm(len(x), generator=generator)[:k]].clone()
    for _ in range(iters):
        assign = _assign(x, centroids)
        sums = torch.zeros_like(centroids).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k)
        empty = counts == 0
        centroids = torch.nn.functional.normalize(sums, dim=1)
        if empty.any():  # reseed empty lists from random points so every list stays usable
            centroids[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=generator)]
    return centroids


@dataclass
class IVF:
    centroids: torch.Tensor  # (n_lists, dim)
    order: torch.Tensor      # index IDs grouped by list
    offsets: torch.Tensor    # list l holds order[offsets[l]:offsets[l + 1]]

    @classmethod
    def build(cls, vectors: torch.Tensor, n_lists: int, sample: int, iters: int, seed: int) -> IVF:
        generator = torch.Generator().manual_seed(seed)
        n_lists = min(n_lists, len(vectors))
        fit = vectors[torch.randperm(len(vectors), generator=generator)[:sample]]
        centroids = spherical_kmeans(fit, n_lists, iters, generator)
        assign = _assign(vectors, centroids)
        offsets = torch.zeros(n_lists + 1, dtype=torch.long)
        offsets[1:] = torch.bincount(assign, minlength=n_lists).cumsum(0)
        return cls(centroids, torch.argsort(assign, stable=True), offsets)

    def nbytes(self) -> int:
        return sum(t.element_size() * t.nelement() for t in (self.centroids, self.order, self.offsets))


def exact_search(vectors: torch.Tensor, queries: torch.Tensor, k: int, chunk: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine distance (1 - cosine similarity) to the k nearest references, by brute force."""
    k = min(k, len(vectors))
    dist, ids = [], []
    for s in range(0, len(queries), chunk):
        sims, top = (queries[s:s + chunk] @ vectors.T).topk(k, dim=1)
        dist.append(1 - sims)
        ids.append(top)
    return torch.cat(dist), torch.cat(ids)


def ivf_search(
    vectors: torch.Tensor, ivf: IVF, queries: torch.Tensor, k: int, n_probe: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate search: scan only the n_probe lists whose centroids are closest to each query.

    Rows are padded with distance inf and ID -1 when the probed lists hold fewer than k references.
    """
    n_probe = min(n_probe, len(ivf.centroids))
    lists = (queries @ ivf.centroids.T).topk(n_probe, dim=1).indices.tolist()
    dist = torch.full((len(queries), k), float("inf"))
    ids = torch.full((len(queries), k), -1, dtype=torch.long)
    for q, probe in enumerate(lists):
        cand = torch.cat([ivf.order[ivf.offsets[l]:ivf.offsets[l + 1]] for l in probe])
        if not len(cand):
            continue
        sims, top = (vectors[cand] @ queries[q]).topk(min(k, len(cand)))
        dist[q, :len(top)] = 1 - sims
        ids[q, :len(top)] = cand[top]
    return dist, ids


def recall_at_k(exact_dist: torch.Tensor, approx_dist: torch.Tensor, tol: float = 1e-6) -> float:
    """Share of approximate results at least as close as the exact k-th neighbor.

    Distinct texts can share a vector (for example, case variants), so counting by distance instead of by ID keeps
    tied neighbors from being scored as misses.
    """
    kth = exact_dist[:, -1:]
    return float((approx_dist <= kth + tol).float().mean())


class ReferenceIndex:
    """Saved train index: vectors in index-ID order, IVF lists, train map coordinates, and reference metadata."""

    def __init__(self, vectors: torch.Tensor, ivf: IVF, train_xy: torch.Tensor, refs: References,
                 provenance: dict[str, Any]) -> None:
        if not (len(vectors) == len(train_xy) == refs.n):
            raise ValueError("vectors, map coordinates, and references disagree on the number of index entries")
        self.vectors, self.ivf, self.train_xy, self.refs, self.provenance = vectors, ivf, train_xy, refs, provenance

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "vectors": self.vectors, "train_xy": self.train_xy,
            "ivf": {"centroids": self.ivf.centroids, "order": self.ivf.order, "offsets": self.ivf.offsets},
            "provenance": self.provenance,
        }, index_dir / INDEX_FILE)
        self.refs.save(index_dir / REFERENCES_FILE)

    @classmethod
    def load(cls, index_dir: Path) -> ReferenceIndex:
        path = index_dir / INDEX_FILE
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m brain.retrieval.build first.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        return cls(saved["vectors"], IVF(**saved["ivf"]), saved["train_xy"],
                   References.load(index_dir / REFERENCES_FILE), saved["provenance"])

    def search(self, queries: torch.Tensor, k: int, n_probe: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact search when n_probe is None, IVF otherwise."""
        if n_probe is None:
            return exact_search(self.vectors, queries, k)
        return ivf_search(self.vectors, self.ivf, queries, k, n_probe)

    def neighbors(self, queries: torch.Tensor, query_texts: list[str], k: int,
                  n_probe: int | None = None) -> list[list[dict[str, Any]]]:
        """Nearest train references per query, with distance, human label, label counts, and text.

        same_text marks a reference whose normalized text equals the query's: the verifier saw that exact text
        in training, so the neighbor repeats the query rather than offering independent evidence.
        """
        dist, ids = self.search(queries, k, n_probe)
        out = []
        for q, text in enumerate(query_texts):
            norm = normal_text(text)
            rows = []
            for d, i in zip(dist[q].tolist(), ids[q].tolist()):
                if i < 0:
                    continue
                row = self.refs.row(i)
                row["distance"] = d
                row["same_text"] = row["text"] == norm
                rows.append(row)
            out.append(rows)
        return out
