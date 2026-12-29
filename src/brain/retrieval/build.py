"""Phase 3 entry point: build the train-only reference index and the 2D map, then evaluate retrieval on validation."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from brain.retrieval.config import RetrievalConfig, RetrievalConfigError, load_config
from brain.retrieval.index import IVF, PROJECTION_FILE, REFERENCES_FILE, ReferenceIndex, exact_search, ivf_search, recall_at_k
from brain.retrieval.projection import Projection2D
from brain.retrieval.references import collect
from brain.retrieval.report import render_report
from brain.retrieval.vectors import REPRESENTATION, StepEncoder, file_sha256
from brain.verifier.data import DataError
from brain.verifier.metrics import quantile

QUERIES_FILE = "eval_queries.jsonl.gz"


def _log(message: str) -> None:
    print(message, flush=True)


def _latency_ms(fn: Callable[[int], Any], n: int) -> dict[str, float | None]:
    times = []
    for i in range(n):
        started = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - started) * 1000)
    return {"p50": quantile(times, 0.5), "p95": quantile(times, 0.95), "mean": sum(times) / len(times)}


def _nbytes(*tensors: torch.Tensor) -> int:
    return sum(t.element_size() * t.nelement() for t in tensors)


def _rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 2**20


def run(cfg: RetrievalConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)

    _log(f"Loading train references from {cfg.steps_path}")
    started = time.perf_counter()
    refs, query_texts, data_stats = collect(cfg.steps_path, cfg.manifest_path, cfg.query_split, cfg.n_queries, cfg.seed)
    load_seconds = time.perf_counter() - started
    _log(f"{refs.n} train index entries; {len(query_texts)} {cfg.query_split} queries")

    encoder = StepEncoder(cfg.checkpoint_path)
    sha_before = encoder.checkpoint_sha256
    started = time.perf_counter()
    vectors = encoder.encode(refs.texts, cfg.encode_batch_size)
    encode_seconds = time.perf_counter() - started
    started = time.perf_counter()
    ivf = IVF.build(vectors, cfg.n_lists, cfg.kmeans_sample, cfg.kmeans_iters, cfg.seed)
    ivf_seconds = time.perf_counter() - started
    started = time.perf_counter()
    projection = Projection2D.fit(vectors)
    train_xy = projection.transform(vectors)
    projection_seconds = time.perf_counter() - started
    _log(f"Encoded in {encode_seconds:.1f}s, IVF in {ivf_seconds:.1f}s, projection in {projection_seconds:.1f}s")

    provenance = {
        "phase": "3-retrieval",
        "representation": REPRESENTATION,
        "checkpoint_path": str(cfg.checkpoint_path),
        "checkpoint_sha256": sha_before,
        "steps_sha256": file_sha256(cfg.steps_path),
        "manifest_sha256": file_sha256(cfg.manifest_path),
        "index_split": "train",
        "index_unit": "distinct normalized step text; majority label of its eligible train rows; ties dropped",
        "projection_fit_on": "train",
    }
    index = ReferenceIndex(vectors, ivf, train_xy, refs, provenance)
    index.save(cfg.index_dir)
    projection.save(cfg.index_dir / PROJECTION_FILE, provenance)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(cfg.report_dir / QUERIES_FILE, "wt", encoding="utf-8", newline="\n") as stream:
        for text in query_texts:
            stream.write(json.dumps({"split": cfg.query_split, "text": text}, ensure_ascii=False) + "\n")

    # Retrieval evaluation on validation queries only. Test rows are never queried.
    queries = encoder.encode(query_texts, cfg.encode_batch_size)
    k = min(cfg.k, refs.n)
    exact_dist, _ = exact_search(vectors, queries, k)
    n = len(query_texts)
    sweep = []
    for n_probe in sorted(set(cfg.n_probe_sweep) | {cfg.n_probe}):
        approx_dist, _ = ivf_search(vectors, ivf, queries, k, n_probe)
        sweep.append({
            "n_probe": n_probe,
            "recall_at_k": recall_at_k(exact_dist, approx_dist),
            "latency_ms": _latency_ms(lambda i: ivf_search(vectors, ivf, queries[i:i + 1], k, n_probe), n),
        })
    exact_latency = _latency_ms(lambda i: exact_search(vectors, queries[i:i + 1], k), n)
    encode_latency = _latency_ms(lambda i: encoder.encode(query_texts[i:i + 1]), n)
    sizes = torch.tensor([len(ivf.order[ivf.offsets[l]:ivf.offsets[l + 1]]) for l in range(len(ivf.centroids))]).float()

    sha_after = file_sha256(cfg.checkpoint_path)
    result = {
        "phase": "3-retrieval",
        "config": {k_: str(v) if isinstance(v, Path) else v for k_, v in asdict(cfg).items()},
        "provenance": provenance,
        "data": data_stats,
        "index": {
            "entries": refs.n,
            "dim": vectors.shape[1],
            "n_lists": len(ivf.centroids),
            "list_size": {"min": int(sizes.min()), "median": float(sizes.median()), "max": int(sizes.max())},
            "zero_vectors": int((vectors.norm(dim=1) == 0).sum()),
        },
        "build_seconds": {
            "load_rows": load_seconds, "encode_train": encode_seconds, "ivf_kmeans_and_assign": ivf_seconds,
            "projection_fit": projection_seconds,
            "exact_index_total": encode_seconds, "ivf_index_total": encode_seconds + ivf_seconds,
        },
        "memory_bytes": {
            "exact_index": _nbytes(vectors),
            "ivf_index": _nbytes(vectors) + ivf.nbytes(),
            "ivf_overhead": ivf.nbytes(),
            "train_xy": _nbytes(train_xy),
            "references_file": (cfg.index_dir / REFERENCES_FILE).stat().st_size,
            "process_rss_mb": _rss_mb(),
        },
        "eval": {
            "query_split": cfg.query_split, "queries": n, "k": k, "default_n_probe": cfg.n_probe,
            "exact": {"recall_at_k": 1.0, "latency_ms": exact_latency},
            "ivf_sweep": sweep,
            "encode_latency_ms": encode_latency,
            "queries_with_same_text_in_index": round(float((exact_dist[:, 0] <= 1e-6).float().mean()), 4),
        },
        "projection": {"explained_variance_ratio": projection.explained_variance_ratio, "n_fit": projection.n_fit,
                       "fit_on": projection.fit_on},
        "checkpoint_unchanged": sha_before == sha_after,
    }
    (cfg.report_dir / "retrieval_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (cfg.report_dir / "retrieval_report.md").write_text(render_report(result), encoding="utf-8")
    if not result["checkpoint_unchanged"]:
        raise RuntimeError(f"{cfg.checkpoint_path} changed during the build; Phase 3 must never write it.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Phase 3 train-only reference index and 2D map.")
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.toml"))
    args = parser.parse_args(argv)
    try:
        result = run(load_config(args.config))
    except (RetrievalConfigError, DataError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    best = next(s for s in result["eval"]["ivf_sweep"] if s["n_probe"] == result["eval"]["default_n_probe"])
    print(f"{result['index']['entries']} train references. IVF Recall@{result['eval']['k']} {best['recall_at_k']:.4f} "
          f"at n_probe {best['n_probe']}. Report: {Path(result['config']['report_dir']) / 'retrieval_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
