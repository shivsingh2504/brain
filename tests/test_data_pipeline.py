"""Focused checks for the dataset preparation building blocks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain.data.config import ConfigError, DataConfig, load_config
from brain.data.ids import bucket, normal_text, pref_hash, prob_id, short_hash
from brain.data.leakage import assign_split, jaccard, near_duplicate_ids, shingles
from brain.data.source import MathProblem, SourceLine, index_prm800k
from brain.data.steps import solution_records


def test_normalization_and_ids_are_stable() -> None:
    assert normal_text("  A\n B  ") == "A B"
    assert prob_id("a   b") == prob_id("a b")
    assert short_hash("x", 1) == short_hash("x", 1)
    assert pref_hash("p", ["a"]) == pref_hash("p", ["a"])
    assert 0 <= bucket("salt", "p", 100) < 100


def test_config_reads_project_key_names(tmp_path: Path) -> None:
    path = tmp_path / "data.toml"
    path.write_text(
        '[paths]\nprm800k_data_dir="raw"\nmath_splits_dir="math"\noutput_dir="out"\n'
        '[split]\nval_percent=10\n', encoding="utf-8"
    )
    cfg = load_config(path)
    assert cfg.prm800k_data_dir == Path("raw")
    assert cfg.output_dir == Path("out")
    with pytest.raises(ConfigError):
        DataConfig(Path("raw"), Path("math"), Path("out"), val_percent=100)


def test_near_duplicate_uses_character_shingles() -> None:
    assert jaccard(shingles("abcdef", 3), shingles("abcdef", 3)) == 1
    cfg = DataConfig(Path("raw"), Path("math"), Path("out"), near_duplicate_threshold=0.8)
    assert near_duplicate_ids({"new": "same problem text"}, {"old": "same problem text"}, cfg) == {"new"}


def test_split_reserves_math_and_prm_test_problems() -> None:
    cfg = DataConfig(Path("raw"), Path("math"), Path("out"))
    math = {"test-id": MathProblem("test", None, None, None, "test")}
    assert assign_split("test-id", set(), set(), math, cfg) == "test"
    assert assign_split("prm-id", set(), {"prm-id"}, {}, cfg) == "test"


def test_phase2_first_negative_step_and_unlabeled_tail() -> None:
    record = {
        "labeler": "L1", "timestamp": "2023-01-01T00:00:00", "generation": 1,
        "is_quality_control_question": False, "is_initial_screening_question": False,
        "question": {"problem": "sample problem"},
        "label": {"finish_reason": "found_error", "steps": [
            {"completions": [{"text": "start", "rating": 1, "flagged": False}], "chosen_completion": 0},
            {"completions": [{"text": "bad step", "rating": -1, "flagged": False}], "chosen_completion": None},
            {"completions": [{"text": "tail", "rating": None}], "chosen_completion": None},
        ]},
    }
    src = SourceLine("phase2_train.jsonl", 2, "train", 1, "hash", record)
    rows, _ = solution_records(src, "train")
    error = next(row for row in rows if row["text"] == "bad step")
    tail = next(row for row in rows if row["text"] == "tail")
    assert error["is_on_path"] and error["is_first_error"]
    assert error["risk_target"] == 1
    assert tail["exclusion_reason"] == "unlabeled"
    assert tail["risk_target"] is None


def test_index_reports_lfs_pointer(tmp_path: Path) -> None:
    for name in ("phase1_train.jsonl", "phase1_test.jsonl", "phase2_train.jsonl", "phase2_test.jsonl"):
        (tmp_path / name).write_text("", encoding="utf-8")
    (tmp_path / "phase1_train.jsonl").write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
    with pytest.raises(Exception, match="Git LFS pointer"):
        index_prm800k(tmp_path)


def test_jsonl_writer_inputs_are_serializable() -> None:
    assert json.dumps({"problem_id": prob_id("p"), "split": "train"})
