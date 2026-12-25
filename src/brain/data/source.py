from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brain.data.ids import normal_text, prob_id, sol_id

PRM800K_FILES = (
    ("phase1_train.jsonl", 1, "train"),
    ("phase1_test.jsonl", 1, "test"),
    ("phase2_train.jsonl", 2, "train"),
    ("phase2_test.jsonl", 2, "test"),
)
MATH_SPLIT_FILES = (("train.jsonl", "train"), ("test.jsonl", "test"))
FINISH_REASONS = frozenset({"solution", "found_error", "give_up", "bad_problem"})
RATINGS = frozenset({-1, 0, 1})
MAX_ERRORS_SHOWN = 20
_LEVEL = re.compile(r"Level (\d+)")


@dataclass(frozen=True)
class SourceLine:
    file_name: str
    phase: int
    file_kind: str
    line_no: int
    line_sha256: str
    record: Any


@dataclass(frozen=True)
class MathProblem:
    split: str
    subject: str | None
    level: int | None
    unique_id: str | None
    text: str
@dataclass
class PrmIndex:
    problem_text: dict[str, str] = field(default_factory=dict)
    in_train_file: set[str] = field(default_factory=set)
    in_test_file: set[str] = field(default_factory=set)
    dup_lines: set[tuple[str, int]] = field(default_factory=set)
    files: list[dict[str, Any]] = field(default_factory=list)
    
def check_file(path:Path)->None:
  if not path.is_file():
    raise SourceError(f"Missing input file: {path}. Point [paths] in the config at the folder that holds it.")
  with path.open("rb") as f:
    head = f.read(64)
  if head.startswith(b"version https://git-lfs"):
    raise SourceError(
            f"{path} is a Git LFS pointer, not the data. In your prm800k clone, run `git lfs install` then `git lfs pull`.")
    
def file_sha256(path:Path)->str:
  dig = hashlib.sha256()
  with path.open("rb") as f:
    for ch in iter(lambda : f.read(1 << 20),b""):
      dig.update(ch)
  return dig.hexdigest()
