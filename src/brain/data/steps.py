"""Turn PRM800K solution records into labeled step rows."""

from __future__ import annotations

from collections import Counter
from typing import Any

from brain.data.ids import pref_hash, short_hash, sol_id
from brain.data.source import SourceLine, human_flagged, human_text


def solution_records(src: SourceLine, split: str) -> tuple[list[dict[str, Any]], Counter]:
    rec = src.record
    pid = __import__("brain.data.ids", fromlist=["prob_id"]).prob_id(rec["question"]["problem"])
    sid = sol_id(rec["labeler"], rec["timestamp"], pid)
    label = rec["label"]
    steps = label["steps"]
    chosen_path: list[str] = []
    rows: list[dict[str, Any]] = []
    counts: Counter = Counter()
    first_error = None
    for i, item in enumerate(steps):
        comps = item.get("completions") or []
        choice = item.get("chosen_completion")
        for j, comp in enumerate(comps):
            text = comp.get("text", "")
            rating = comp.get("rating")
            chosen = j == choice
            on_path = chosen or (rating == -1 and choice is None)
            exclusion = None
            if rec.get("is_initial_screening_question") or rec.get("generation") == -1:
                exclusion = "screening"
            elif label.get("finish_reason") == "bad_problem":
                exclusion = "bad_problem"
            elif comp.get("flagged") is True:
                exclusion = "flagged"
            elif rating is None:
                exclusion = "unlabeled"
            elif first_error is not None and src.phase == 2:
                exclusion = "unlabeled_tail"
            if on_path and rating == -1 and first_error is None:
                first_error = i
            rows.append({
                "step_id": short_hash(sid, i, j), "problem_id": pid, "solution_id": sid,
                "split": split, "phase": src.phase, "source_file": src.file_name,
                "source_line": src.line_no, "step_index": i, "completion_index": j,
                "is_chosen": chosen, "is_on_path": on_path, "num_siblings": len(comps),
                "prefix_hash": pref_hash(pid, chosen_path), "parent_step_id": None,
                "text": text, "rating_raw": rating, "label3": rating if exclusion is None else None,
                "risk_target": int(rating == -1) if exclusion is None else None,
                "flagged": comp.get("flagged"), "exclusion_reason": exclusion,
                "is_first_error": on_path and rating == -1 and first_error == i,
                "finish_reason": label.get("finish_reason"),
            })
            if exclusion:
                counts[exclusion] += 1
        if choice is not None and choice < len(comps):
            chosen_path.append(comps[choice].get("text", ""))
        human = item.get("human_completion")
        if human:
            text = human_text(human)
            rows.append({"step_id": short_hash(sid, i, "h"), "problem_id": pid, "solution_id": sid,
                         "split": split, "phase": src.phase, "source_file": src.file_name,
                         "source_line": src.line_no, "step_index": i, "completion_index": "h",
                         "is_chosen": False, "is_on_path": False, "num_siblings": len(comps),
                         "prefix_hash": pref_hash(pid, chosen_path), "parent_step_id": None,
                         "text": text, "rating_raw": 1, "label3": 1,
                         "risk_target": 0 if not human_flagged(human) else None,
                         "flagged": human_flagged(human), "exclusion_reason": "human_completion",
                         "is_first_error": False, "finish_reason": label.get("finish_reason")})
    return rows, counts
