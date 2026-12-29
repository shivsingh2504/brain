"""Train-only reference steps for retrieval, plus cross-split duplicate-text statistics."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from brain.data.ids import normal_text, short_hash
from brain.verifier.data import LABELS, SPLITS, DataError, iter_rows, read_manifest


@dataclass
class References:
    """Index entries in index-ID order. Entry i is index ID i in the vectors, the IVF lists, and the map.

    One entry per distinct normalized train step text: the text-only verifier gives equal texts equal vectors, so
    keeping copies would only fill the top-k with duplicates. Counts keep the label evidence of every copy.
    """

    texts: list[str]
    label3: torch.Tensor      # int8 majority label of the eligible train rows with this text
    counts: torch.Tensor      # int32 (n, 3): eligible train rows rated -1, 0, +1
    n_problems: torch.Tensor  # int32: distinct train problems that contain this text
    step_ids: list[str]       # first eligible train row with this text, in file order
    problem_ids: list[str]

    @property
    def n(self) -> int:
        return len(self.texts)

    def row(self, i: int) -> dict[str, Any]:
        neg, zero, pos = self.counts[i].tolist()
        return {
            "index_id": i, "reference_key": short_hash(self.texts[i]), "text": self.texts[i],
            "label3": int(self.label3[i]), "counts": {"-1": neg, "0": zero, "+1": pos},
            "n_problems": int(self.n_problems[i]), "step_id": self.step_ids[i], "problem_id": self.problem_ids[i],
        }

    def save(self, path: Path) -> None:
        with gzip.open(path, "wt", encoding="utf-8", newline="\n") as stream:
            for i in range(self.n):
                stream.write(json.dumps(self.row(i), ensure_ascii=False, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> References:
        texts, labels, counts, problems, step_ids, problem_ids = [], [], [], [], [], []
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for expected, line in enumerate(stream):
                row = json.loads(line)
                if row["index_id"] != expected:
                    raise DataError(f"{path}: index_id {row['index_id']} on line {expected + 1}; the file is not in index order.")
                texts.append(row["text"])
                labels.append(row["label3"])
                counts.append([row["counts"]["-1"], row["counts"]["0"], row["counts"]["+1"]])
                problems.append(row["n_problems"])
                step_ids.append(row["step_id"])
                problem_ids.append(row["problem_id"])
        return cls(texts, torch.tensor(labels, dtype=torch.int8), torch.tensor(counts, dtype=torch.int32).reshape(-1, 3),
                   torch.tensor(problems, dtype=torch.int32), step_ids, problem_ids)


def collect(
    steps_path: Path, manifest_path: Path, query_split: str, n_queries: int, seed: int
) -> tuple[References, list[str], dict[str, Any]]:
    """Stream Phase 1 rows once. Returns train references, sampled query texts from query_split, and statistics.

    Eligibility matches Phase 2: no exclusion_reason, non-null label3 and risk_target, and risk_target == (label3 == -1).
    Only train rows enter the index. Other splits contribute normalized texts for the overlap statistics only; their
    labels are never read beyond the eligibility check.
    """
    manifest = read_manifest(manifest_path)
    train: dict[str, list] = {}
    unit_keys: dict[str, set[tuple[str, str]]] = {split: set() for split in SPLITS}
    eligible: Counter = Counter()
    problem_split: dict[str, str] = {}
    split_conflicts = manifest_mismatches = inconsistent = 0
    for _, row in iter_rows(steps_path):
        split, pid = row["split"], row["problem_id"]
        if problem_split.setdefault(pid, split) != split:
            split_conflicts += 1
        if manifest.get(pid) != split:
            manifest_mismatches += 1
        label, target = row["label3"], row["risk_target"]
        if row["exclusion_reason"] is not None or label is None or target is None or split not in unit_keys:
            continue
        if label not in LABELS or target not in (0, 1) or target != int(label == -1):
            inconsistent += 1
            continue
        eligible[split] += 1
        text = normal_text(row["text"])
        unit_keys[split].add((row["prefix_hash"], text))
        if split != "train":
            continue
        entry = train.get(text)
        if entry is None:
            entry = train[text] = [0, 0, 0, set(), row.get("step_id", ""), pid]
        entry[label + 1] += 1
        entry[3].add(pid)

    if split_conflicts or manifest_mismatches:
        raise DataError(
            f"Leakage guard failed: {split_conflicts} rows put a problem in a second split and "
            f"{manifest_mismatches} rows disagree with {manifest_path}. Re-run Phase 1 before building the index."
        )
    if inconsistent:
        raise DataError(f"{inconsistent} eligible rows have risk_target that contradicts label3. Fix Phase 1 first.")
    if not train:
        raise DataError("No eligible train rows; the reference index would be empty.")

    all_train_texts = set(train)
    kept, ties, disagree = [], 0, 0
    for text in sorted(train):
        neg, zero, pos, problems, step_id, pid = train[text]
        counts = (neg, zero, pos)
        top = max(counts)
        if counts.count(top) > 1:
            ties += 1
            continue
        disagree += top < sum(counts)
        kept.append((text, LABELS[counts.index(top)], counts, len(problems), step_id, pid))
    del train
    refs = References(
        texts=[k[0] for k in kept],
        label3=torch.tensor([k[1] for k in kept], dtype=torch.int8),
        counts=torch.tensor([k[2] for k in kept], dtype=torch.int32).reshape(-1, 3),
        n_problems=torch.tensor([k[3] for k in kept], dtype=torch.int32),
        step_ids=[k[4] for k in kept],
        problem_ids=[k[5] for k in kept],
    )
    del kept
    index_texts = set(refs.texts)

    overlap: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        if split == "train" or not unit_keys[split]:
            continue
        keys = unit_keys[split]
        texts = {text for _, text in keys}
        overlap[split] = {
            "units": len(keys),
            "units_with_text_in_train": round(sum(t in all_train_texts for _, t in keys) / len(keys), 4),
            "distinct_texts": len(texts),
            "distinct_texts_in_train": round(len(texts & all_train_texts) / len(texts), 4),
            "distinct_texts_in_index": round(len(texts & index_texts) / len(texts), 4),
        }
    query_pool = sorted({text for _, text in unit_keys[query_split]})
    if not query_pool:
        raise DataError(f"No eligible rows in query split {query_split}.")
    queries = random.Random(seed).sample(query_pool, min(n_queries, len(query_pool)))
    labels = Counter(refs.label3.tolist())
    stats = {
        "eligible_rows_by_split": dict(sorted(eligible.items())),
        "train_distinct_texts": len(all_train_texts),
        "index_entries": refs.n,
        "index_ties_dropped": ties,
        "index_entries_with_label_disagreement": disagree,
        "index_entries_from_2plus_rows": int((refs.counts.sum(1) > 1).sum()),
        "index_entries_in_2plus_problems": int((refs.n_problems > 1).sum()),
        "index_labels": {"-1": labels.get(-1, 0), "0": labels.get(0, 0), "+1": labels.get(1, 0)},
        "cross_split_text_overlap": overlap,
        "query_split": query_split,
        "query_pool_distinct_texts": len(query_pool),
        "queries": len(queries),
    }
    return refs, queries, stats
