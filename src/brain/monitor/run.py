10. src/brain/monitor/run.py
The command line. It supports a runtime check, a live run that prints to the terminal, the --serve page, and replay. Replay with --no-map exits with code 1 if the verifier output differs. Exit code 2 means a config error.

"""Phase 4 entry point.

  python -m brain.monitor.run --check-runtime                 confirm the local server runs and has the model
  python -m brain.monitor.run --problem "What is 2+3*4?"     solve live, print each step as it is scored
  python -m brain.monitor.run --problem-file p.txt --serve    the same in a live Dash page
  python -m brain.monitor.run --replay <run dir> [--serve]   rerun a saved output without the model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from brain.monitor.config import MonitorConfigError, load_config
from brain.monitor.llm import LLMError, make_client
from brain.monitor.monitor import RISK_MEANING, Monitor, compare_steps, replay_source
from brain.monitor.protocol import build_messages
from brain.monitor.record import RUN_FILE, load_run
from brain.retrieval.config import RetrievalConfigError
from brain.retrieval.config import load_config as load_retrieval_config
from brain.verifier.data import DataError


def _short(text: str, n: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def print_event(event: dict[str, Any]) -> None:
    if event["type"] == "start":
        print(f"Recording to {event['run_dir']}\n", flush=True)
    elif event["type"] == "step":
        row = event["row"]
        v = row["verifier"]
        print(f"step {row['step'] + 1:>2}  risk {v['risk']:.3f}{' HIGH' if v['high_risk'] else '     '}  "
              f"({row['gen_s']:.2f} s)  {_short(row['text'])}", flush=True)
        if row["map"]:
            near = "  ".join(f"{'+1' if n['label3'] == 1 else n['label3']} d={n['distance']:.2f}"
                             for n in row["map"]["neighbors"][:5])
            seen = "  [this exact text is in train]" if row["map"]["text_in_train"] else ""
            print(f"         map ({row['map']['x']:+.3f}, {row['map']['y']:+.3f})  nearest train: {near}{seen}", flush=True)
    elif event["type"] == "done":
        m = event["meta"]
        u = m["usage"]
        print(f"\nstatus: {m['status']}" + (f"  error: {m['error']}" if m["error"] else ""))
        print(f"final answer: {m['final_answer']!r}  (source: {m['answer_source'] or 'none found'})")
        print(f"tokens: prompt {u.get('prompt_tokens', 'n/a')}, output {u.get('completion_tokens', 'n/a')}  "
              f"first text {m['timing_s']['first_text']} s, total {m['timing_s']['total']} s")
        if m["partial_text"]:
            print(f"unfinished text (not scored): {_short(m['partial_text'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4: monitor a local LLM's solution step by step.")
    parser.add_argument("--config", type=Path, default=Path("configs/monitor.toml"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--problem", help="Problem text.")
    source.add_argument("--problem-file", type=Path, help="UTF-8 file holding the problem text.")
    source.add_argument("--replay", type=Path, help="A run folder to replay without calling the model.")
    parser.add_argument("--check-runtime", action="store_true", help="Check the local server and model, then exit.")
    parser.add_argument("--no-map", action="store_true", help="Score steps without retrieval or the map.")
    parser.add_argument("--delay", type=float, default=0.0, help="Replay: seconds between text pieces, to watch it stream.")
    parser.add_argument("--serve", action="store_true", help="Open the live Dash page instead of printing.")
    parser.add_argument("--port", type=int, default=8051)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        retrieval = load_retrieval_config(cfg.retrieval_config)
        client = make_client(cfg.provider, cfg.base_url, cfg.model, cfg.options(), cfg.timeout_s)
        if args.check_runtime:
            print(client.check())
            return 0
        problem = args.problem_file.read_text(encoding="utf-8") if args.problem_file else (args.problem or "")
        map_enabled = cfg.enabled and not args.no_map
        if args.serve:
            from brain.monitor.ui import serve
            serve(cfg, retrieval, map_enabled, args.port, problem, args.replay)
            return 0
        if args.replay:
            meta0, saved, output = load_run(args.replay)
            problem, stream = meta0["problem"], replay_source(output, delay_s=args.delay)
            meta = {"mode": "replay", "replay_of": meta0["run_id"], "model": meta0.get("model")}
        else:
            if not problem.strip():
                parser.error("pass --problem, --problem-file, or --replay")
            print(client.check())
            stream = client.stream(build_messages(problem))
            meta = {"mode": "live", "model": {"provider": cfg.provider, "base_url": cfg.base_url, "name": cfg.model,
                                              "options": cfg.options()}}
        monitor = Monitor(retrieval, map_enabled)
    except (MonitorConfigError, RetrievalConfigError, LLMError, DataError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(RISK_MEANING + "\n")
    rows: list[dict[str, Any]] = []

    def on_event(event: dict[str, Any]) -> None:
        if event["type"] == "step":
            rows.append(event["row"])
        print_event(event)

    final, run_dir = monitor.run(problem, stream, runs_dir=cfg.runs_dir, meta=meta, max_step_chars=cfg.max_step_chars,
                                 max_steps=cfg.max_steps, on_event=on_event)
    if args.replay:
        check = compare_steps(saved, rows)
        final["replay_check"] = check
        (run_dir / RUN_FILE).write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        verdict = "identical" if check["identical_verifier_output"] else "DIFFERENT"
        print(f"replay check: {check['steps_replayed']} of {check['steps_saved']} steps, verifier output {verdict} "
              f"(max risk diff {check['max_abs_risk_diff']:.3g})")
        if not check["identical_verifier_output"]:
            return 1
    print(f"run saved to {run_dir}")
    return 0 if final["status"] in ("completed", "max_steps") else 1


if __name__ == "__main__":
    sys.exit(main())
