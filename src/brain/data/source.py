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

def iter_jsonl(path: Path) -> Iterator[tuple[int, str, Any]]:
    check_file(path)
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SourceError(f"{path}:{line_no}: not valid JSON ({exc.msg} at column {exc.colno}).") from None
            yield line_no, text, value


def iter_prm800k(data_dir: Path) -> Iterator[SourceLine]:
    for name, phase, kind in PRM800K_FILES:
        for line_no, text, value in iter_jsonl(data_dir / name):
            yield SourceLine(name, phase, kind, line_no, hashlib.sha256(text.encode("utf-8")).hexdigest(), value)


def raise_if_errors(errors: list[str], what: str) -> None:
    if not errors:
        return
    shown = "\n  ".join(errors[:MAX_ERRORS_SHOWN])
    more = len(errors) - MAX_ERRORS_SHOWN
    tail = f"\n  ... and {more} more" if more > 0 else ""
    raise SourceError(f"{len(errors)} problem(s) in {what}; the input does not match the documented format:\n  {shown}{tail}")

def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check(errors: list[str], obj: dict, key: str, ok, expected: str, where: str = "", required: bool = True) -> bool:
    if key not in obj:
        if required:
            errors.append(f"{where}missing field `{key}`")
        return False
    if not ok(obj[key]):
        errors.append(f"{where}`{key}` must be {expected}, got {obj[key]!r:.60}")
        return False
    return True
  
def _validate_step(step: Any, where: str) -> list[str]:
    if not isinstance(step, dict):
        return [f"{where}step is not an object"]
    errors: list[str] = []
    has_list = _check(errors, step, "completions", lambda v: v is None or isinstance(v, list), "a list or null", where)
    _check(
        errors, step, "human_completion",
        lambda v: v is None or isinstance(v, str) or (isinstance(v, dict) and isinstance(v.get("text"), str)),
        "null, a string, or an object with a string `text`", where,
    )
    comps = (step["completions"] or []) if has_list else []
    n = len(comps)
    _check(errors, step, "chosen_completion", lambda v: v is None or (_is_int(v) and 0 <= v < n), f"null or an index below {n}", where)
    for j, comp in enumerate(comps):
        cw = f"{where}completions[{j}]: "
        if not isinstance(comp, dict):
            errors.append(f"{cw}completion is not an object")
            continue
        _check(errors, comp, "text", lambda v: isinstance(v, str), "a string", cw)
        _check(errors, comp, "rating", lambda v: v is None or (_is_int(v) and v in RATINGS), "-1, 0, 1, or null", cw)
        _check(errors, comp, "flagged", lambda v: v is None or isinstance(v, bool), "true, false, or null", cw, required=False)
    return errors
  
def validate_solution(rec: Any) -> list[str]:
    if not isinstance(rec, dict):
        return ["line is not a JSON object"]
    errors: list[str] = []
    is_str = lambda v: isinstance(v, str)  # noqa: E731
    is_bool = lambda v: isinstance(v, bool)  # noqa: E731
    _check(errors, rec, "labeler", is_str, "a string")
    _check(errors, rec, "timestamp", is_str, "a string")
    _check(errors, rec, "generation", lambda v: v is None or _is_int(v), "an integer or null")
    _check(errors, rec, "is_quality_control_question", is_bool, "true or false")
    _check(errors, rec, "is_initial_screening_question", is_bool, "true or false")
    if _check(errors, rec, "question", lambda v: isinstance(v, dict), "an object"):
        q = rec["question"]
        _check(errors, q, "problem", lambda v: isinstance(v, str) and v.strip() != "", "a non-empty string", "question: ")
        _check(errors, q, "ground_truth_answer", lambda v: v is None or isinstance(v, str), "a string or null", "question: ", required=False)
        _check(
            errors, q, "pre_generated_steps",
            lambda v: v is None or (isinstance(v, list) and all(isinstance(s, str) for s in v)),
            "a list of strings or null", "question: ", required=False,
        )
    if _check(errors, rec, "label", lambda v: isinstance(v, dict), "an object"):
        label = rec["label"]
        _check(errors, label, "finish_reason", lambda v: isinstance(v, str) and v in FINISH_REASONS, f"one of {sorted(FINISH_REASONS)}", "label: ")
        if _check(errors, label, "steps", lambda v: isinstance(v, list), "a list", "label: "):
            for i, step in enumerate(label["steps"]):
                errors.extend(_validate_step(step, f"label.steps[{i}]: "))
    return errors