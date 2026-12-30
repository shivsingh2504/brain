9. src/brain/monitor/ui.py
A Dash page. The model runs in a background thread and the page refreshes every 0.6 seconds. It reuses the Phase 3 figure and neighbor table, and has Start and Cancel buttons.

"""Live Dash view: type a problem, watch steps arrive with verifier risk, train neighbors, and map position.

The model runs in a background thread; the page polls every 0.6 s and redraws with the Phase 3 figure code.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from brain.monitor.config import MonitorConfig
from brain.monitor.llm import LLMError, make_client
from brain.monitor.monitor import RISK_MEANING, Monitor, replay_source
from brain.monitor.protocol import build_messages
from brain.monitor.record import load_run
from brain.retrieval.config import RetrievalConfig
from brain.retrieval.demo import DISCLAIMER, build_figure, neighbor_table, reference_sample


class Session:
    """What the background run has produced so far. The lock keeps the page from reading a half-updated list."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.steps: list[dict[str, Any]] = []
        self.version = 0
        self.status = "idle"
        self.detail = ""
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def on_event(self, event: dict[str, Any]) -> None:
        with self.lock:
            if event["type"] == "start":
                self.status, self.detail = "running", f"recording to {event['run_dir']}"
            elif event["type"] == "step":
                row = event["row"]
                self.steps.append({"step": row["step"], "text": row["text"], "verifier": row["verifier"],
                                   "map": event["telemetry"]})
            elif event["type"] == "done":
                m = event["meta"]
                tokens = m["usage"].get("completion_tokens")
                self.status = m["status"]
                self.detail = (f"answer: {m['final_answer']!r} ({m['answer_source'] or 'none found'}) · "
                               f"{tokens if tokens is not None else 'n/a'} output tokens · {m['timing_s']['total']:.1f} s · "
                               f"{event['run_dir']}" + (f" · error: {m['error']}" if m["error"] else ""))
            self.version += 1

    def fail(self, message: str) -> None:
        with self.lock:
            self.status, self.detail = "error", message
            self.version += 1


def serve(cfg: MonitorConfig, retrieval: RetrievalConfig, map_enabled: bool, port: int,
          problem: str = "", replay_dir: Path | None = None) -> None:
    try:
        from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
    except ImportError:
        raise SystemExit('Dash is not installed. Run: python -m pip install -e ".[viz]"') from None

    monitor = Monitor(retrieval, map_enabled)
    index = monitor.telemetry.index if monitor.telemetry else None
    sample = reference_sample(index, retrieval.points_per_label, retrieval.seed) if index else None
    session = Session()
    if replay_dir is not None:
        problem = load_run(replay_dir)[0]["problem"]

    def work(text: str) -> None:
        try:
            if replay_dir is not None:
                meta0, _, output = load_run(replay_dir)
                source = replay_source(output, delay_s=0.05)
                meta = {"mode": "replay", "replay_of": meta0["run_id"], "model": meta0.get("model")}
            else:
                client = make_client(cfg.provider, cfg.base_url, cfg.model, cfg.options(), cfg.timeout_s)
                client.check()
                source = client.stream(build_messages(text))
                meta = {"mode": "live", "model": {"provider": cfg.provider, "base_url": cfg.base_url, "name": cfg.model,
                                                  "options": cfg.options()}}
            monitor.run(text, source, runs_dir=cfg.runs_dir, meta=meta, max_step_chars=cfg.max_step_chars,
                        max_steps=cfg.max_steps, cancel=session.cancel, on_event=session.on_event)
        except (LLMError, FileNotFoundError) as exc:
            session.fail(str(exc))

    app = Dash(__name__, title="Live step monitor")
    app.layout = html.Div([
        html.H3("Live step monitor"),
        html.P(RISK_MEANING, style={"color": "#555"}),
        dcc.Textarea(id="problem", value=problem, placeholder="Type a math problem", style={"width": "80%", "height": 80},
                     readOnly=replay_dir is not None),
        html.Div([
            html.Button("Replay saved run" if replay_dir else "Solve and monitor", id="start", n_clicks=0),
            html.Button("Cancel", id="cancel", n_clicks=0, style={"marginLeft": "8px"}),
            html.Span(id="status", style={"marginLeft": "12px"}),
        ], style={"margin": "8px 0"}),
        dcc.Graph(id="figure", style={"minWidth": "1350px"}),  # the Phase 3 figure needs this width for its titles
        html.Div(id="neighbors", children=html.P("Click a step on the map or in the risk panel to list its train neighbors.")),
        dcc.Store(id="drawn", data=-1),
        dcc.Interval(id="tick", interval=600),
    ], style={"fontFamily": "sans-serif", "margin": "16px"})

    @app.callback(Output("status", "children", allow_duplicate=True), Input("start", "n_clicks"), Input("cancel", "n_clicks"),
                  State("problem", "value"), prevent_initial_call=True)
    def control(_: int, __: int, text: str | None):
        if ctx.triggered_id == "cancel":
            session.cancel.set()
            return "cancelling…"
        if session.running():
            return "a run is already in progress"
        if not (text or "").strip():
            return "type a problem first"
        with session.lock:
            session.steps, session.status, session.detail = [], "starting", ""
            session.cancel = threading.Event()
            session.version += 1
        session.thread = threading.Thread(target=work, args=(text.strip(),), daemon=True)
        session.thread.start()
        return "starting…"

    @app.callback(Output("figure", "figure"), Output("status", "children"), Output("drawn", "data"),
                  Input("tick", "n_intervals"), State("drawn", "data"))
    def refresh(_: int, drawn: int):
        with session.lock:
            if session.version == drawn:
                return no_update, no_update, no_update
            steps, version = list(session.steps), session.version
            status = f"{session.status} · {len(steps)} steps · {session.detail}"
        fig = build_figure(steps, [None] * len(steps), monitor.scorer.threshold, index, sample)
        fig.update_layout(title={"text": f"Live steps: verifier risk and train map<br><sup>{DISCLAIMER}</sup>"})
        return fig, status, version

    @app.callback(Output("neighbors", "children"), Input("figure", "clickData"), prevent_initial_call=True)
    def show(click: dict | None):
        point = (click or {}).get("points", [{}])[0]
        if "customdata" not in point:
            return html.P("Click a step, not a reference point.")
        with session.lock:
            i = int(point["customdata"])
            step = session.steps[i] if i < len(session.steps) else None
        return neighbor_table(step) if step else html.P("That step is no longer shown.")

    app.run(debug=False, port=port)
