"""Command-line entry point for preparing PRM800K reference steps."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from brain.data.config import DataConfig, load_config
from brain.data.ids import prob_id
from brain.data.report import write_report
from brain.data.source import iter_prm800k, load_math_splits, index_prm800k
from brain.data.steps import solution_records


def run(cfg: DataConfig) -> dict[str, Any]:
    prm = index_prm800k(cfg.prm800k_data_dir)
    math, math_counts, math_files = load_math_splits(cfg.math_splits_dir)
    test_ids = prm.in_test_file | {pid for pid, item in math.items() if item.split == "test"}
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, str] = {}
    all_ids = set(prm.problem_text) | set(math)
    for pid in sorted(all_ids):
        if pid in test_ids:
            split = "test"
        elif pid in prm.in_train_file or pid in math:
            from brain.data.ids import bucket
            if bucket(cfg.split_salt, pid, 100) < cfg.val_percent:
                split = "val_select" if bucket(cfg.val_salt, pid, 2) == 0 else "val_calibrate"
            else:
                split = "train"
        else:
            split = "train"
        manifest[pid] = split
    manifest_path = cfg.output_dir / "split_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        for pid, split in sorted(manifest.items()):
            f.write(json.dumps({"problem_id": pid, "split": split}, sort_keys=True) + "\n")
    step_path = cfg.output_dir / ("reference_steps.jsonl.gz" if cfg.compress_steps else "reference_steps.jsonl")
    opener = gzip.open if cfg.compress_steps else open
    counts: dict[str, int] = {"problems": len(manifest), "solutions": 0, "steps": 0}
    with opener(step_path, "wt", encoding="utf-8", newline="\n") as f:
        for src in iter_prm800k(cfg.prm800k_data_dir):
            pid = prob_id(src.record["question"]["problem"])
            rows, _ = solution_records(src, manifest[pid])
            counts["solutions"] += 1
            for row in rows:
                counts["steps"] += 1
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {"counts": {**counts, **dict(math_counts)}, "checks": [{"name": "manifest_written", "passed": True, "detail": str(manifest_path)}, {"name": "source_hashes_recorded", "passed": bool(prm.files and math_files), "detail": f"{len(prm.files)} PRM files; {len(math_files)} MATH files"}]}
    write_report(report, cfg.output_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.toml"))
    args = parser.parse_args(argv)
    report = run(load_config(args.config))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
