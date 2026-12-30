7. src/brain/monitor/record.py
Writes each run to its own folder under artifacts/monitor/runs/: run.json, steps.jsonl, and output.txt. Replay reads that folder back.

"""Run records under runs_dir/<run_id>/: run.json (settings and outcome), steps.jsonl (one scored step per line),
and output.txt (the model's raw visible text, which replay feeds back through the same pipeline)."""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_FILE, STEPS_FILE, OUTPUT_FILE = "run.json", "steps.jsonl", "output.txt"


class RunRecorder:
    def __init__(self, runs_dir: Path, meta: dict[str, Any]) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.dir = runs_dir / f"{stamp}-{secrets.token_hex(3)}"
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = {"run_id": self.dir.name, "started_at": datetime.now(timezone.utc).isoformat(), **meta}
        self._steps = (self.dir / STEPS_FILE).open("w", encoding="utf-8", newline="\n")
        self._output = (self.dir / OUTPUT_FILE).open("w", encoding="utf-8", newline="\n")
        self.save()

    def text(self, chunk: str) -> None:
        self._output.write(chunk)
        self._output.flush()

    def step(self, row: dict[str, Any]) -> None:
        self._steps.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._steps.flush()

    def save(self, **updates: Any) -> None:
        self.meta.update(updates)
        (self.dir / RUN_FILE).write_text(json.dumps(self.meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def close(self, **updates: Any) -> None:
        self._steps.close()
        self._output.close()
        self.save(finished_at=datetime.now(timezone.utc).isoformat(), **updates)


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    if not (run_dir / RUN_FILE).is_file():
        raise FileNotFoundError(f"{run_dir} has no {RUN_FILE}; pass a folder under the monitor's runs_dir.")
    meta = json.loads((run_dir / RUN_FILE).read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (run_dir / STEPS_FILE).read_text(encoding="utf-8").splitlines() if line.strip()]
    return meta, steps, (run_dir / OUTPUT_FILE).read_text(encoding="utf-8")
