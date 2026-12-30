8. src/brain/monitor/monitor.py
The pipeline: text, then steps, then verifier risk, then map telemetry, then the record. The verifier scores each step before the map runs and never sees map output. The index hash is checked before and after each run. compare_steps is the map-isolation check used in replay.

"""Phase 4 pipeline: model text -> complete steps -> verifier risk -> map telemetry -> run record.

The four stages only meet here, and each one gets just what it needs:
- generation yields text and knows nothing about scoring;
- the segmenter turns text into steps;
- the verifier scores each step's text on its own, before and independently of the map;
- map telemetry places the same text on the Phase 3 map and lists train neighbors, read-only.
"""

from __future__ import annotations

import platform
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from brain.data.ids import short_hash
from brain.monitor.llm import LLMError, StreamEnd, TextDelta
from brain.monitor.protocol import ANSWER_REMINDER, PROTOCOL_VERSION, SYSTEM_PROMPT, Step, StepSegmenter
from brain.monitor.record import RunRecorder
from brain.retrieval.config import RetrievalConfig
from brain.retrieval.index import INDEX_FILE
from brain.retrieval.telemetry import MapTelemetry
from brain.retrieval.vectors import file_sha256
from brain.verifier.model import StepRiskScorer

RISK_MEANING = ("risk = calibrated probability that a PRM800K labeler would rate this step text -1, judged from the step "
                "text alone. It is not a correctness check and not a general hallucination detector.")


def replay_source(text: str, piece: int = 24, delay_s: float = 0.0) -> Iterator[TextDelta | StreamEnd]:
    """Feed saved model output back in small pieces, so replay exercises the same segmenter as a live run."""
    for start in range(0, len(text), piece):
        if delay_s:
            time.sleep(delay_s)
        yield TextDelta(text[start:start + piece])
    yield StreamEnd("replay")


class Monitor:
    def __init__(self, retrieval: RetrievalConfig, map_enabled: bool = True) -> None:
        self.retrieval = retrieval
        self.scorer = StepRiskScorer(retrieval.checkpoint_path)
        self.checkpoint_sha256 = file_sha256(retrieval.checkpoint_path)
        self.telemetry = (MapTelemetry(retrieval.index_dir, retrieval.checkpoint_path, k=retrieval.neighbors_shown,
                                       n_probe=retrieval.n_probe) if map_enabled else None)

    def _score(self, step: Step, t0: float, last_t: float, chunks: int) -> tuple[dict[str, Any], Any]:
        done = started = time.perf_counter()
        verifier = self.scorer.score([step.text])[0]  # risk first, from the step text only
        verifier_ms = (time.perf_counter() - started) * 1000
        placed, map_ms = None, None
        if self.telemetry is not None:
            started = time.perf_counter()
            placed = self.telemetry.describe([step.text])[0]  # read-only: the index has no way to add vectors
            map_ms = (time.perf_counter() - started) * 1000
        row = {
            "step": step.index, "text": step.text, "boundary": step.boundary, "lines": step.lines,
            "t_done_s": round(done - t0, 4), "gen_s": round(done - last_t, 4), "chunks": chunks,
            "verifier": verifier, "verifier_ms": round(verifier_ms, 3),
            "map": None if placed is None else {
                "x": placed.x, "y": placed.y, "text_in_train": placed.text_in_train,
                "neighbors": [{k: n[k] for k in ("index_id", "label3", "distance", "same_text", "counts", "text")}
                              for n in placed.neighbors],
            },
            "map_ms": None if map_ms is None else round(map_ms, 3),
        }
        return row, placed

    def run(
        self, problem: str, source: Iterable[TextDelta | StreamEnd], *, runs_dir: Path, meta: dict[str, Any],
        max_step_chars: int, max_steps: int, cancel: threading.Event | None = None,
        on_event: Callable[[dict[str, Any]], None] = lambda event: None,
    ) -> tuple[dict[str, Any], Path]:
        index_file = self.retrieval.index_dir / INDEX_FILE
        index_sha_before = file_sha256(index_file) if self.telemetry else None
        recorder = RunRecorder(runs_dir, {
            **meta,
            "problem": problem, "problem_key": short_hash(problem.strip()),
            "protocol": PROTOCOL_VERSION, "system_prompt": SYSTEM_PROMPT, "answer_reminder": ANSWER_REMINDER, "risk_meaning": RISK_MEANING,
            "verifier": {"checkpoint_path": str(self.retrieval.checkpoint_path), "checkpoint_sha256": self.checkpoint_sha256,
                         "threshold": self.scorer.threshold, "input": "step_text_only"},
            "map": None if self.telemetry is None else {
                "index_dir": str(self.retrieval.index_dir), "index_entries": self.telemetry.index.refs.n,
                "index_split": self.telemetry.index.provenance["index_split"], "k": self.telemetry.k,
                "n_probe": self.telemetry.n_probe, "index_file_sha256_before": index_sha_before,
            },
            "software": {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform()},
            "status": "running",
        })
        on_event({"type": "start", "run_dir": str(recorder.dir), "meta": recorder.meta})
        segmenter = StepSegmenter(max_chars=max_step_chars)
        t0 = last_t = time.perf_counter()
        first_text_s, chunks, end, status, error = None, 0, None, "completed", None
        iterator = iter(source)

        def emit(steps: list[Step]) -> None:
            nonlocal last_t, chunks
            for step in steps:
                row, placed = self._score(step, t0, last_t, chunks)
                last_t, chunks = time.perf_counter(), 0
                recorder.step(row)
                on_event({"type": "step", "row": row, "telemetry": placed})

        try:
            for event in iterator:
                if cancel is not None and cancel.is_set():
                    status = "cancelled"
                    break
                if isinstance(event, StreamEnd):
                    end = event
                    continue
                if first_text_s is None:
                    first_text_s = time.perf_counter() - t0
                chunks += 1
                recorder.text(event.text)
                emit(segmenter.feed(event.text))
                if len(segmenter.steps) >= max_steps:
                    status = "max_steps"
                    break
            if status == "completed":
                emit(segmenter.finish())
        except LLMError as exc:
            status, error = "error", str(exc)
        except KeyboardInterrupt:
            status = "cancelled"
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()  # stops generation and closes the HTTP connection
        if status in ("cancelled", "error"):
            emit(segmenter.release())  # its line was complete; only a half-received line goes unscored

        index_sha_after = file_sha256(index_file) if self.telemetry else None
        if self.telemetry is not None and index_sha_after != index_sha_before:
            status, error = "error", f"{index_file} changed during the run; the train-only index must be read-only."
        final = {
            "status": status, "error": error,
            "done_reason": end.done_reason if end else None, "usage": end.usage if end else {},
            "timing_s": {"first_text": None if first_text_s is None else round(first_text_s, 4),
                         "total": round(time.perf_counter() - t0, 4)},
            "final_answer": segmenter.answer, "answer_source": segmenter.answer_source,
            "counts": segmenter.counts(), "partial_text": segmenter.unfinished(),
            "trailing_lines": segmenter.trailing_lines,
            "index_file_sha256_after": index_sha_after,
        }
        recorder.close(**final)
        on_event({"type": "done", "run_dir": str(recorder.dir), "meta": recorder.meta})
        return recorder.meta, recorder.dir


def compare_steps(saved: list[dict[str, Any]], replayed: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay check: the same text must give the same steps and bit-for-bit the same verifier output."""
    same_text = [a["text"] for a in saved] == [b["text"] for b in replayed]
    fields = ("risk", "p_minus1", "p_zero", "p_plus1", "high_risk")
    same_scores = same_text and all(a["verifier"][f] == b["verifier"][f] for a, b in zip(saved, replayed) for f in fields)
    diffs = [abs(a["verifier"]["risk"] - b["verifier"]["risk"]) for a, b in zip(saved, replayed)]
    return {"steps_saved": len(saved), "steps_replayed": len(replayed), "same_step_texts": same_text,
            "identical_verifier_output": same_scores, "max_abs_risk_diff": max(diffs, default=0.0)}
