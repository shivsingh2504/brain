"""Phase 3 demo: the train reference map with a sample trajectory, and verifier risk in its own panel.

Writes a self-contained HTML file with Plotly. With --serve, runs a small Dash app where you can click a step to
see its train neighbors and type new live steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from brain.retrieval.config import RetrievalConfig, RetrievalConfigError, load_config
from brain.retrieval.index import ReferenceIndex
from brain.retrieval.telemetry import MapTelemetry, annotate_steps
from brain.verifier.data import DataError, iter_rows
from brain.verifier.model import StepRiskScorer

LABEL_STYLE = {  # label: (name, color, marker); shape differs too, so the labels stay apart without color
    1: ("+1 (human rated good)", "#1f77b4", "circle"),
    0: ("0 (human rated neutral)", "#e6a100", "diamond"),
    -1: ("-1 (human rated wrong)", "#d62728", "x"),
}  # drawn in this order, so the rarer -1 and 0 points sit on top of +1
DISCLAIMER = ("Map distance is telemetry, not evidence of correctness. Risk scores come from the verifier alone and do "
              "not change when the map changes or is turned off.")


def _short(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def load_trajectory(steps_path: Path, split: str, solution_id: str | None, min_steps: int = 4) -> list[dict[str, Any]]:
    """On-path steps of one solution, in step order. Without solution_id: the first solution in split, in file order,
    with at least min_steps steps and at least one step humans rated -1."""
    if split == "test":
        raise ValueError("The demo does not read test trajectories; test stays frozen after Phase 2.")

    def pick(rows: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        by_step: dict[int, dict[str, Any]] = {}
        for row in rows:
            if row.get("is_on_path"):
                by_step.setdefault(int(row["step_index"]), row)
        steps = [by_step[i] for i in sorted(by_step)]
        if not steps:
            return None
        if solution_id is not None or (len(steps) >= min_steps and any(s["label3"] == -1 for s in steps)):
            return steps
        return None

    current, rows = None, []
    for _, row in iter_rows(steps_path):
        sid = row.get("solution_id")
        if sid != current:
            if rows and (found := pick(rows)):
                return found
            current, rows = sid, []
        if row["split"] == split and (solution_id is None or sid == solution_id):
            rows.append(row)
    if rows and (found := pick(rows)):
        return found
    raise DataError(f"No {split} solution matched (solution_id={solution_id!r}, min_steps={min_steps}).")


def reference_sample(index: ReferenceIndex, per_label: int, seed: int) -> dict[int, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    out = {}
    for label in LABEL_STYLE:
        ids = (index.refs.label3 == label).nonzero().squeeze(1)
        out[label] = ids[torch.randperm(len(ids), generator=generator)[:per_label]]
    return out


def build_figure(steps: list[dict[str, Any]], human_labels: list[int | None], threshold: float,
                 index: ReferenceIndex | None, sample: dict[int, torch.Tensor] | None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    show_map = index is not None
    fig = make_subplots(
        rows=1, cols=2 if show_map else 1, column_widths=[0.62, 0.38] if show_map else None, horizontal_spacing=0.08,
        subplot_titles=(["Train reference map (PCA of verifier hidden layer)"] if show_map else [])
        + [f"Verifier risk per step (step text only; dashed line = threshold {threshold:.3f})"],
    )
    risk_col = 2 if show_map else 1
    if show_map:
        for label, (name, color, symbol) in LABEL_STYLE.items():
            ids = sample[label]
            label_count = int((index.refs.label3 == label).sum())
            label_share = label_count / index.refs.n
            xy = index.train_xy[ids]
            counts = index.refs.counts[ids].tolist()
            fig.add_trace(go.Scattergl(
                x=xy[:, 0].tolist(), y=xy[:, 1].tolist(), mode="markers",
                name=f"{name[:-1]}; {label_share:.1%} of index; {len(ids):,} shown)",
                marker={"color": color, "symbol": symbol, "size": 6, "opacity": 0.45},
                text=[f"train ref {int(i)}: {_short(index.refs.texts[int(i)])}<br>rows -1/0/+1: {c[0]}/{c[1]}/{c[2]}"
                      for i, c in zip(ids, counts)],
                hoverinfo="text",
            ), row=1, col=1)
        hover = []
        for s in steps:
            lines = [f"<b>step {s['step'] + 1}</b>: {_short(s['text'])}", f"verifier risk {s['verifier']['risk']:.3f}",
                     "nearest train references:"]
            for n in s["map"].neighbors:
                label = "+1" if n["label3"] == 1 else str(n["label3"])
                same = " (same text)" if n["same_text"] else ""
                lines.append(f"  {label}  d={n['distance']:.3f}{same}  {_short(n['text'], 60)}")
            hover.append("<br>".join(lines))
        fig.add_trace(go.Scattergl(  # WebGL draws above SVG, so the trajectory must be WebGL to stay on top
            x=[s["map"].x for s in steps], y=[s["map"].y for s in steps], mode="lines+markers+text",
            name="sample trajectory", text=[str(s["step"] + 1) for s in steps], textposition="middle center",
            textfont={"size": 12, "color": "black"}, line={"color": "black", "width": 2},
            marker={"color": "white", "size": 20, "line": {"color": "black", "width": 2}},
            hovertext=hover, hoverinfo="text", customdata=[s["step"] for s in steps],
        ), row=1, col=1)
    names = [f"step {s['step'] + 1}" + ("" if h is None else f" (human {'+1' if h == 1 else h})")
             for s, h in zip(steps, human_labels)]
    risks = [s["verifier"]["risk"] for s in steps]
    fig.add_trace(go.Bar(
        x=names, y=risks, name="verifier risk", showlegend=False, customdata=[s["step"] for s in steps],
        marker={"color": ["#ff7f0e" if s["verifier"]["high_risk"] else "#bdbdbd" for s in steps]},
        text=[f"{r:.2f}" for r in risks], textposition="outside",
    ), row=1, col=risk_col)
    fig.add_hline(y=threshold, line_dash="dash", line_color="#ff7f0e", row=1, col=risk_col)
    fig.update_yaxes(range=[0, 1.05], title_text="P(step rated -1)", row=1, col=risk_col)
    fig.update_xaxes(tickangle=-40, row=1, col=risk_col)
    fig.update_layout(
        title={"text": f"Reference-step map and verifier risk<br><sup>{DISCLAIMER}</sup>"},
        height=760, template="plotly_white", legend={"orientation": "h", "y": -0.2}, margin={"b": 140},
    )
    return fig


def neighbor_table(step: dict[str, Any]):
    from dash import html

    if step["map"] is None:
        return html.P("Map disabled.")
    cell = {"padding": "3px 12px", "textAlign": "left", "verticalAlign": "top"}
    header = html.Tr([html.Th(h, style=cell) for h in ("Label", "Distance", "Same text", "Rows -1/0/+1", "Train text")])
    rows = [html.Tr([html.Td(value, style=cell) for value in (
        "+1" if n["label3"] == 1 else str(n["label3"]), f"{n['distance']:.3f}", "yes" if n["same_text"] else "no",
        f"{n['counts']['-1']}/{n['counts']['0']}/{n['counts']['+1']}", n["text"],
    )]) for n in step["map"].neighbors]
    return html.Div([
        html.P([html.B(f"Step {step['step'] + 1}: "), step["text"]]),
        html.P(f"Verifier risk {step['verifier']['risk']:.3f} (from step text only; the neighbors below do not change it)."),
        html.Table([header, *rows], style={"fontSize": "13px", "borderCollapse": "collapse"}),
    ])


def serve(texts: list[str], labels: list[int | None], scorer: StepRiskScorer, telemetry: MapTelemetry | None,
          sample: dict[int, torch.Tensor] | None, port: int) -> None:
    try:
        from dash import Dash, Input, Output, State, dcc, html
    except ImportError:
        raise SystemExit("Dash is not installed. Run: python -m pip install \"dash>=2.16\"") from None
    index = telemetry.index if telemetry else None
    app = Dash(__name__, title="Reference-step map")
    app.layout = html.Div([
        dcc.Store(id="steps", data={"texts": texts, "labels": labels}),
        dcc.Graph(id="figure"),
        html.Div([
            dcc.Textarea(id="new-step", placeholder="Type a new live step and press Add step", style={"width": "70%", "height": 60}),
            html.Button("Add step", id="add", n_clicks=0),
        ]),
        html.Div(id="neighbors", children=html.P("Click a step on the map or in the risk panel to list its train neighbors.")),
    ], style={"fontFamily": "sans-serif", "margin": "16px"})

    @app.callback(Output("steps", "data"), Output("new-step", "value"), Input("add", "n_clicks"),
                  State("new-step", "value"), State("steps", "data"), prevent_initial_call=True)
    def add_step(_: int, text: str | None, data: dict[str, list]):
        if text and text.strip():
            data = {"texts": data["texts"] + [text.strip()], "labels": data["labels"] + [None]}
        return data, ""

    @app.callback(Output("figure", "figure"), Input("steps", "data"))
    def draw(data: dict[str, list]):
        steps = annotate_steps(data["texts"], scorer, telemetry)
        return build_figure(steps, data["labels"], scorer.threshold, index, sample)

    @app.callback(Output("neighbors", "children"), Input("figure", "clickData"), State("steps", "data"),
                  prevent_initial_call=True)
    def show(click: dict | None, data: dict[str, list]):
        point = (click or {}).get("points", [{}])[0]
        if "customdata" not in point:
            return html.P("Click a trajectory step, not a reference point.")
        i = int(point["customdata"])
        return neighbor_table(annotate_steps(data["texts"][i:i + 1], scorer, telemetry)[0] | {"step": i})

    app.run(debug=False, port=port)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show the Phase 3 reference map with a sample trajectory.")
    parser.add_argument("--config", type=Path, default=Path("configs/retrieval.toml"))
    parser.add_argument("--solution-id", help="A solution in eval.query_split to draw; default: the first with a -1 step.")
    parser.add_argument("--steps-file", type=Path, help="JSON list of step strings to draw as a live trajectory instead.")
    parser.add_argument("--no-map", action="store_true", help="Score the trajectory without loading the map.")
    parser.add_argument("--out", type=Path, help="HTML output; default: <report_dir>/map_demo.html")
    parser.add_argument("--serve", action="store_true", help="Run the interactive Dash app instead of only writing HTML.")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args(argv)
    try:
        cfg: RetrievalConfig = load_config(args.config)
        if args.steps_file:
            texts = json.loads(args.steps_file.read_text(encoding="utf-8"))
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                raise DataError(f"{args.steps_file} must hold a JSON list of strings.")
            labels: list[int | None] = [None] * len(texts)
        else:
            rows = load_trajectory(cfg.steps_path, cfg.query_split, args.solution_id)
            texts = [row["text"] for row in rows]
            labels = [row["label3"] for row in rows]
        scorer = StepRiskScorer(cfg.checkpoint_path)
        telemetry = None if args.no_map else MapTelemetry(cfg.index_dir, cfg.checkpoint_path, cfg.neighbors_shown, cfg.n_probe)
    except (RetrievalConfigError, DataError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sample = reference_sample(telemetry.index, cfg.points_per_label, cfg.seed) if telemetry else None
    if args.serve:
        serve(texts, labels, scorer, telemetry, sample, args.port)
        return 0
    try:
        import plotly  # noqa: F401
    except ImportError:
        print("error: Plotly is not installed. Run: python -m pip install \"plotly>=5.20\"", file=sys.stderr)
        return 2
    steps = annotate_steps(texts, scorer, telemetry)
    out = args.out or cfg.report_dir / "map_demo.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    build_figure(steps, labels, scorer.threshold, telemetry.index if telemetry else None, sample).write_html(
        out, include_plotlyjs=True, full_html=True)
    for s, h in zip(steps, labels):
        flag = " HIGH" if s["verifier"]["high_risk"] else ""
        seen = " [text in train]" if s["map"] and s["map"].text_in_train else ""
        print(f"step {s['step'] + 1}: risk {s['verifier']['risk']:.3f}{flag} human {h}{seen} | {_short(s['text'], 70)}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
