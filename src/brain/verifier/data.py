from __future__ import annotations
import gzip
import json
import math
from collections import Counter
from collections.abc import Iterator
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from brain.data.ids import normal_text
from brain.verifier.features import count_num, hash_features


class DataError(ValueError):
    """Prepared training data is missing or inconsistent."""


SPLITS = ("train", "val_select", "val_calibrate", "test")
LABELS = (-1, 0, 1)
REQUIRED_FIELDS = (
    "problem_id", "split", "text", "label3", "risk_target", "exclusion_reason", "prefix_hash", "phase", "step_index",
)


@dataclass
class SplitData:
    ids: torch.Tensor         
    starts: torch.Tensor      
    y_bin: torch.Tensor       
    y3: torch.Tensor          
    heu: torch.Tensor 
    phase: torch.Tensor       
    n_votes: torch.Tensor     
    problems: list[str]

    @property
    def n(self) -> int:
        return len(self.problems)

    def batch(self, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.starts[index].tolist()
        ends = self.starts[index + 1].tolist()
        flat = torch.cat([self.ids[s:e] for s, e in zip(starts, ends)]).long()
        lengths = torch.tensor([e - s for s, e in zip(starts, ends)], dtype=torch.long)
        offsets = torch.zeros(len(starts), dtype=torch.long)
        offsets[1:] = torch.cumsum(lengths, 0)[:-1]
        return flat, offsets

def _tensor(values: array, dtype: torch.dtype) -> torch.Tensor:
    if values.itemsize != torch.empty(0, dtype=dtype).element_size():
        raise DataError(f"array type {values.typecode} does not match {dtype} on this platform")
    return torch.frombuffer(values, dtype=dtype).clone()


def _nest(counter: Counter) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for (outer, inner), n in sorted(counter.items()):
        out.setdefault(outer, {})[inner] = n
    return out
  
def iter_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise DataError(f"Missing prepared steps file: {path}. Run brain-prepare-data first or fix paths.steps_path.")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{line_no}: not valid JSON ({exc.msg}).") from None
            if not isinstance(row, dict):
                raise DataError(f"{path}:{line_no}: expected a JSON object.")
            missing = [key for key in REQUIRED_FIELDS if key not in row]
            if missing:
                raise DataError(
                    f"{path}:{line_no}: missing field(s) {', '.join(missing)}. "
                    f"Phase 2 reads these Phase 1 fields: {', '.join(REQUIRED_FIELDS)}."
                )
            yield line_no, row


def read_manifest(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise DataError(f"Missing split manifest: {path}. Fix paths.manifest_path.")
    splits: dict[str, str] = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            pid, split = row.get("problem_id"), row.get("split")
            if not isinstance(pid, str) or not isinstance(split, str):
                raise DataError(f"{path}:{line_no}: expected string problem_id and split.")
            if splits.setdefault(pid, split) != split:
                raise DataError(f"{path}:{line_no}: problem {pid} is listed in two splits.")
    return splits

def load_splits(
    steps_path: Path, manifest_path: Path, num_buckets: int, max_features: int
) -> tuple[dict[str, SplitData], dict[str, Any]]:
    """Stream the gzip JSONL once; hold only one entry per labeled unit, then featurize split by split."""
    manifest = read_manifest(manifest_path)
    units: dict[str, dict[tuple[str, str], list]] = {split: {} for split in SPLITS}
    rows: Counter = Counter()
    excluded: Counter = Counter()
    eligible: Counter = Counter()
    problem_split: dict[str, str] = {}
    split_conflicts = manifest_mismatches = inconsistent = 0
    for _, row in iter_rows(steps_path):
        split, pid = row["split"], row["problem_id"]
        rows[split] += 1
        if problem_split.setdefault(pid, split) != split:
            split_conflicts += 1
        if manifest.get(pid) != split:
            manifest_mismatches += 1
        if row["exclusion_reason"] is not None:
            excluded[(split, str(row["exclusion_reason"]))] += 1
            continue
        target, label = row["risk_target"], row["label3"]
        if target is None or label is None:
            excluded[(split, "null_target")] += 1
            continue
        if label not in LABELS or target not in (0, 1) or target != int(label == -1):
            inconsistent += 1
            continue
        if split not in units:
            excluded[(split, "unknown_split")] += 1
            continue
        eligible[(split, str(label))] += 1
        key = (row["prefix_hash"], normal_text(row["text"]))
        unit = units[split].get(key)
        if unit is None:
            unit = units[split][key] = [0, 0, 0, pid, int(row["phase"]), int(row["step_index"])]
        unit[label + 1] += 1

    if split_conflicts or manifest_mismatches:
        raise DataError(
            f"Leakage guard failed: {split_conflicts} rows put a problem in a second split and "
            f"{manifest_mismatches} rows disagree with {manifest_path}. Re-run Phase 1 before training."
        )
    if inconsistent:
        raise DataError(f"{inconsistent} eligible rows have risk_target that contradicts label3. Fix Phase 1 before training.")
    empty = [split for split in SPLITS if not units[split]]
    if empty:
        raise DataError(f"No eligible rows in split(s): {', '.join(empty)}.")

    train_texts = {text for _, text in units["train"]}
    test_overlap = sum(text in train_texts for _, text in units["test"]) / len(units["test"])
    del train_texts

    data: dict[str, SplitData] = {}
    unit_stats: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        ids, starts = array("i"), array("q", [0])
        y_bin, y3, heuristics = array("f"), array("q"), array("f")
        phase, votes, problems = array("q"), array("q"), []
        label_counts: Counter = Counter()
        multi = disagree = ties = 0
        for (_, text), (neg, zero, pos, pid, unit_phase, step_index) in units[split].items():
            counts = (neg, zero, pos)
            n, top = neg + zero + pos, max(counts)
            multi += n > 1
            disagree += top < n
            if counts.count(top) > 1:
                ties += 1
                continue
            label = LABELS[counts.index(top)]
            label_counts[str(label)] += 1
            ids.extend(hash_features(text, num_buckets, max_features))
            starts.append(len(ids))
            y_bin.append(float(label == -1))
            y3.append(label + 1)
            heuristics.extend((math.log1p(len(text)), float(step_index), float(count_num(text))))
            phase.append(unit_phase)
            votes.append(n)
            problems.append(pid)
        units[split] = {}  # free this split's text before featurizing the next
        if not problems:
            raise DataError(f"Every labeled unit in {split} is a tie; nothing to train or evaluate on.")
        data[split] = SplitData(
            ids=_tensor(ids, torch.int32),
            starts=_tensor(starts, torch.int64),
            y_bin=_tensor(y_bin, torch.float32),
            y3=_tensor(y3, torch.int64),
            heuristics=_tensor(heuristics, torch.float32).reshape(-1, 3),
            phase=_tensor(phase, torch.int64),
            n_votes=_tensor(votes, torch.int64),
            problems=problems,
        )
        positives = int(data[split].y_bin.sum())
        if positives in (0, data[split].n):
            raise DataError(f"Split {split} has only one class after filtering; AUROC and calibration need both.")
        unit_stats[split] = {
            "units": len(problems) + ties,
            "kept": len(problems),
            "multi_vote": multi,
            "non_unanimous": disagree,
            "ties_dropped": ties,
            "labels": dict(sorted(label_counts.items())),
        }

    summary = {
        "rows_by_split": dict(sorted(rows.items())),
        "problems_by_split": dict(sorted(Counter(problem_split.values()).items())),
        "excluded_rows": _nest(excluded),
        "eligible_rows_by_split_label": _nest(eligible),
        "units": unit_stats,
        "test_units_with_text_in_train": round(test_overlap, 4),
        "leakage_guard": {"problem_split_conflicts": 0, "manifest_mismatches": 0, "manifest_problems": len(manifest)},
    }
    return data, summary
