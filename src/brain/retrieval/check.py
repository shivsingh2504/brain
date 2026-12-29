"""Check that enabling, changing, or disabling the map leaves verifier risk scores bit-for-bit unchanged."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from brain.retrieval.build import QUERIES_FILE
from brain.retrieval.config import RetrievalConfig, RetrievalConfigError, load_config
from brain.retrieval.projection import Projection2D
from brain.retrieval.telemetry import MapTelemetry, annotate_steps
from brain.retrieval.vectors import file_sha256
from brain.verifier.model import StepRiskScorer

FIELDS = ("risk", "p_minus1", "p_zero", "p_plus1", "high_risk")


def _scores(rows: list[dict[str, Any]]) -> list[tuple]:
    return [tuple(row[f] for f in FIELDS) for row in rows]


def run(cfg: RetrievalConfig, probe_limit: int = 2000) -> dict[str, Any]:
    with gzip.open(cfg.report_dir / QUERIES_FILE, "rt", encoding="utf-8") as stream:
        texts = [json.loads(line)["text"] for line in stream][:probe_limit]
    sha_before = file_sha256(cfg.checkpoint_path)
    scorer = StepRiskScorer(cfg.checkpoint_path)
    baseline = _scores(scorer.score(texts))

    def changed_map() -> MapTelemetry:
        telemetry = MapTelemetry(cfg.index_dir, cfg.checkpoint_path, k=1, n_probe=1)
        half = torch.randperm(len(telemetry.index.vectors), generator=torch.Generator().manual_seed(cfg.seed + 1))
        telemetry.projection = Projection2D.fit(telemetry.index.vectors[half[: max(3, len(half) // 2)]])
        return telemetry

    variants: list[tuple[str, Callable[[], MapTelemetry | None]]] = [
        ("map disabled", lambda: None),
        ("map enabled (saved index, saved projection, default n_probe)",
         lambda: MapTelemetry(cfg.index_dir, cfg.checkpoint_path, k=cfg.neighbors_shown, n_probe=cfg.n_probe)),
        ("map enabled, exact search", lambda: MapTelemetry(cfg.index_dir, cfg.checkpoint_path, k=cfg.k, n_probe=None)),
        ("map changed (projection refitted on half of train, k=1, n_probe=1)", changed_map),
    ]
    checks = []
    for name, make in variants:
        rows = annotate_steps(texts, scorer, make())
        got = _scores([row["verifier"] for row in rows])
        diff = max((abs(a[0] - b[0]) for a, b in zip(got, baseline)), default=0.0)
        checks.append({"variant": name, "identical": got == baseline, "max_abs_risk_diff": diff,
                       "map_attached": rows[0]["map"] is not None if rows else False})
    fresh = _scores(StepRiskScorer(cfg.checkpoint_path).score(texts))
    checks.append({"variant": "fresh scorer loaded after all map work", "identical": fresh == baseline,
                   "max_abs_risk_diff": max((abs(a[0] - b[0]) for a, b in zip(fresh, baseline)), default=0.0),
                   "map_attached": False})
    sha_after = file_sha256(cfg.checkpoint_path)
    result = {
        "probes": len(texts), "probe_split": cfg.query_split, "fields_compared": list(FIELDS),
        "checks": checks, "checkpoint_sha256_before": sha_before, "checkpoint_sha256_after": sha_after,
        "passed": all(c["identical"] for c in checks) and sha_before == sha_after,
    }
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    (cfg.report_dir / "isolation_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (cfg.report_dir / "isolation_check.md").write_text(render(result), encoding="utf-8")
    return result


def render(r: dict[str, Any]) -> str:
    out = [
        "# Map isolation check", "",
        f"**{'PASS' if r['passed'] else 'FAIL'}: verifier outputs are {'identical' if r['passed'] else 'NOT identical'} with "
        "the map enabled, changed, and disabled.**", "",
        "## Why the map cannot change a risk score", "",
        "- Risk comes from `StepRiskScorer.score(texts)`, which reads only the checkpoint and the step text.",
        "- The map (`MapTelemetry`) loads its own copy of the checkpoint, runs only the layers below the heads in eval "
        "mode without gradients, and receives step text, never the scorer or its outputs.",
        "- `annotate_steps` computes verifier output before map telemetry and stores the two in separate fields; no code "
        "reads the map field to set a score, threshold, or intervention.",
        "- Phase 3 never writes the checkpoint; its sha256 is compared before and after.", "",
        "## Evidence", "",
        f"Probes: {r['probes']} {r['probe_split']} step texts. Compared fields, exact float equality: {', '.join(r['fields_compared'])}.", "",
        "| Variant | Map attached | Identical to baseline | Max abs risk diff |", "|---|---|---|---:|",
    ]
    for c in r["checks"]:
        out.append(f"| {c['variant']} | {'yes' if c['map_attached'] else 'no'} | {'yes' if c['identical'] else 'NO'} "
                   f"| {c['max_abs_risk_diff']:.3g} |")
    out += ["", f"Checkpoint sha256 before {r['checkpoint_sha256_before'][:16]}, after {r['checkpoint_sha256_after'][:16]}."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that the map leaves verifier risk scores unchanged.")
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.toml"))
    parser.add_argument("--probes", type=int, default=2000, help="Validation step texts to score in each variant.")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        result = run(cfg, args.probes)
    except (RetrievalConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{'PASS' if result['passed'] else 'FAIL'}: {cfg.report_dir / 'isolation_check.md'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
