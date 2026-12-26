"""Problem-level split assignment and leakage checks."""

from __future__ import annotations

from collections.abc import Iterable

from brain.data.config import DataConfig
from brain.data.ids import bucket
from brain.data.source import MathProblem


def assign_split(pid: str, prm_train: set[str], prm_test: set[str], math: dict[str, MathProblem], cfg: DataConfig) -> str:
    if pid in prm_test or (pid in math and math[pid].split == "test"):
        return "test"
    if pid in prm_train or (pid in math and math[pid].split == "train"):
        return "val_select" if bucket(cfg.split_salt, pid, 100) < cfg.val_percent and bucket(cfg.val_salt, pid, 2) == 0 else (
            "val_calibrate" if bucket(cfg.split_salt, pid, 100) < cfg.val_percent else "train"
        )
    return "val_select" if bucket(cfg.split_salt, pid, 100) < cfg.val_percent and bucket(cfg.val_salt, pid, 2) == 0 else (
        "val_calibrate" if bucket(cfg.split_salt, pid, 100) < cfg.val_percent else "train"
    )


def shingles(text: str, size: int) -> set[str]:
    value = " ".join(text.lower().split())
    return {value[i:i + size] for i in range(max(1, len(value) - size + 1))} if value else set()


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def near_duplicate_ids(candidates: dict[str, str], references: dict[str, str], cfg: DataConfig) -> set[str]:
    ref_sets = [(pid, shingles(text, cfg.shingle_size)) for pid, text in references.items()]
    excluded: set[str] = set()
    for pid, text in candidates.items():
        current = shingles(text, cfg.shingle_size)
        if any(pid != other and jaccard(current, ref) >= cfg.near_duplicate_threshold for other, ref in ref_sets):
            excluded.add(pid)
    return excluded


def assert_disjoint(splits: Iterable[tuple[str, set[str]]]) -> None:
    seen: dict[str, str] = {}
    for name, ids in splits:
        for pid in ids:
            if pid in seen and seen[pid] != name:
                raise ValueError(f"Problem {pid} occurs in both {seen[pid]} and {name}.")
            seen[pid] = name
