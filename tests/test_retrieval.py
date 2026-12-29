"""Phase 3 checks on synthetic Phase 1 rows and a tiny randomly initialized checkpoint."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from brain.retrieval import build, check  # noqa: E402
from brain.retrieval.config import RetrievalConfig, RetrievalConfigError  # noqa: E402
from brain.retrieval.index import ReferenceIndex, exact_search, ivf_search  # noqa: E402
from brain.retrieval.projection import Projection2D  # noqa: E402
from brain.retrieval.telemetry import MapTelemetry, annotate_steps  # noqa: E402
from brain.retrieval.vectors import StepEncoder  # noqa: E402
from brain.verifier.model import StepRiskModel, StepRiskScorer, save_checkpoint  # noqa: E402

WORDS = "add subtract multiply divide square root factor prime sum product equation solve both sides".split()


def _row(split: str, pid: str, text: str, label: int | None, *, n: int = 0, exclusion: str | None = None) -> dict:
    return {
        "step_id": f"{pid}-{n}", "solution_id": f"sol-{pid}", "problem_id": pid, "split": split, "text": text,
        "label3": None if exclusion else label, "risk_target": None if exclusion or label is None else int(label == -1),
        "exclusion_reason": exclusion, "prefix_hash": f"{pid}-prefix-{n}", "phase": 2, "step_index": n, "is_on_path": True,
    }


def _setup(tmp_path: Path) -> RetrievalConfig:
    rows, manifest = [], {}
    for i in range(40):  # 40 train problems, one distinct step each, labels cycling -1, 0, +1
        pid = f"t{i}"
        manifest[pid] = "train"
        text = f"We {WORDS[i % len(WORDS)]} {WORDS[(3 * i + 1) % len(WORDS)]} to get {i}."
        rows.append(_row("train", pid, text, (i % 3) - 1))
    manifest.update({"t-dup": "train", "t-tie": "train", "t-excl": "train"})
    rows += [
        # "We add subtract to get 0." already has -1 from t0; two +1 copies in another problem make +1 the majority.
        _row("train", "t-dup", "We  add subtract to get 0.", 1),
        _row("train", "t-dup", "We add subtract to get 0.", 1, n=1),
        _row("train", "t-tie", "A tied step.", -1),
        _row("train", "t-tie", "A tied step.", 1, n=1),
        _row("train", "t-excl", "Excluded flagged step.", -1, exclusion="flagged"),
    ]
    for split, pid in (("val_select", "v1"), ("val_calibrate", "c1"), ("test", "x1")):
        manifest[pid] = split
        rows += [_row(split, pid, f"Only in {split} step {k}.", 0, n=k) for k in range(2)]
    rows.append(_row("test", "x1", "We divide equation to get 3.", -1, n=2))  # same text as train problem t3
    steps = tmp_path / "reference_steps.jsonl.gz"
    with gzip.open(steps, "wt", encoding="utf-8") as stream:
        stream.writelines(json.dumps(r) + "\n" for r in rows)
    (tmp_path / "split_manifest.jsonl").write_text(
        "".join(json.dumps({"problem_id": p, "split": s}) + "\n" for p, s in manifest.items()), encoding="utf-8")
    torch.manual_seed(0)
    model = StepRiskModel(num_buckets=4096, embed_dim=8, hidden_dim=16, dropout=0.0)
    save_checkpoint(tmp_path / "verifier.pt", model, max_features=64, temperature=1.3, threshold=0.5)
    return RetrievalConfig(
        steps_path=steps, manifest_path=tmp_path / "split_manifest.jsonl", checkpoint_path=tmp_path / "verifier.pt",
        index_dir=tmp_path / "index", report_dir=tmp_path / "report", n_lists=4, kmeans_sample=8, kmeans_iters=5,
        n_queries=10, k=3, n_probe=2, n_probe_sweep=(1, 4), points_per_label=5, neighbors_shown=3,
    )


def test_index_holds_train_texts_only_with_majority_labels(tmp_path: Path) -> None:
    cfg = _setup(tmp_path)
    result = build.run(cfg)
    index = ReferenceIndex.load(cfg.index_dir)
    texts = index.refs.texts
    assert len(texts) == 40 and len(set(texts)) == 40
    assert not any(t.startswith(("Only in", "A tied", "Excluded")) for t in texts)
    dup = texts.index("We add subtract to get 0.")
    assert int(index.refs.label3[dup]) == 1 and index.refs.counts[dup].tolist() == [1, 0, 2]
    assert int(index.refs.n_problems[dup]) == 2
    # Index ID i is row i of the vectors and of references.jsonl.gz.
    assert torch.allclose(StepEncoder(cfg.checkpoint_path).encode(texts), index.vectors, atol=1e-6)
    assert result["data"]["index_ties_dropped"] == 1
    test = result["data"]["cross_split_text_overlap"]["test"]
    assert test["units"] == 3 and test["units_with_text_in_train"] == pytest.approx(1 / 3, abs=1e-4)
    assert result["data"]["cross_split_text_overlap"]["val_select"]["units_with_text_in_train"] == 0
    assert result["checkpoint_unchanged"]


def test_ivf_probing_all_lists_matches_exact_and_projection_reloads(tmp_path: Path) -> None:
    cfg = _setup(tmp_path)
    build.run(cfg)
    index = ReferenceIndex.load(cfg.index_dir)
    queries = StepEncoder(cfg.checkpoint_path).encode(["We add square to get 7.", "Something new entirely."])
    exact_d, exact_i = exact_search(index.vectors, queries, 5)
    ivf_d, ivf_i = ivf_search(index.vectors, index.ivf, queries, 5, n_probe=len(index.ivf.centroids))
    assert torch.allclose(exact_d, ivf_d, atol=1e-6) and torch.equal(exact_i, ivf_i)
    projection = Projection2D.load(cfg.index_dir / "projection.pt")
    assert torch.allclose(projection.transform(index.vectors), index.train_xy, atol=1e-5)
    neighbors = MapTelemetry(cfg.index_dir, cfg.checkpoint_path, k=3).describe(["We divide equation to get 3."])
    assert neighbors[0].neighbors[0]["same_text"] and neighbors[0].neighbors[0]["distance"] == pytest.approx(0, abs=1e-6)


def test_map_on_changed_or_off_leaves_risk_unchanged(tmp_path: Path) -> None:
    cfg = _setup(tmp_path)
    build.run(cfg)
    result = check.run(cfg)
    assert result["passed"] and len(result["checks"]) == 5
    texts = ["We add square to get 7.", "Something new entirely."]
    scorer = StepRiskScorer(cfg.checkpoint_path)
    off = annotate_steps(texts, scorer, None)
    on = annotate_steps(texts, scorer, MapTelemetry(cfg.index_dir, cfg.checkpoint_path, k=2, n_probe=1))
    assert [r["verifier"] for r in on] == [r["verifier"] for r in off]
    assert off[0]["map"] is None and on[0]["map"] is not None


def test_config_refuses_test_queries(tmp_path: Path) -> None:
    with pytest.raises(RetrievalConfigError, match="test stays frozen"):
        RetrievalConfig(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, query_split="test")
i told codex this - i need you to make a list of concepts used in phase 1-3 like IT SHOULD HAVE EACH AND EVERY TOPIC MAJOR OR NICHE i need to know cuz interivewers can ask any fukcing thing so i need to stay ready is the list correct cross check analyse do everything u need to fucking do and tell me if the list covers everything if not then add it
Codex's list doesn't cover everything. Most of its definitions are right, but 11 claims are wrong about your code and it leaves out about 60 topics. I checked it against the code on origin/main and the PRM800K README. The corrected full list, with missing topics marked (new), is in Phase 1–3 interview concepts, artifact.

The most dangerous errors, because an interviewer who opens your repo will find them:

Near-duplicate detection is never run. The shingle and Jaccard code exists and has tests, but prepare.py never calls it.
Phase 1 doesn't deduplicate. It detects duplicate lines but still writes them. Merging into units, majority vote, and dropping ties all happen in Phase 2.
Quality-control questions aren't excluded. Only the screening questions are.
Temperature scaling only calibrates the binary risk score. The three-class probabilities are uncalibrated.
ECE uses equal-mass bins, not the usual equal-width bins.
Phase 3 is only config on origin/main. There's no embedding, index, or map code yet. Your new config will also fail once you write a loader, because the TOML keys don't match the dataclass fields (checkpoint_path vs check_path, neighbors vs neighbor, ef_construction vs ef_con). It also has no manifest path to enforce a train-only index.
UMAP doesn't need the parametric version to place new points. Plain UMAP has transform(), and parametric UMAP runs on TensorFlow, not PyTorch.
The biggest gap is the paper context. Codex never mentions "Let's Verify Step by Step", process vs outcome reward models (PRM vs ORM), best-of-N reranking, or how Phase 2 data was collected with active learning. The document also adds HNSW internals, how to measure recall when neighbors tie, the kNN-baseline gate you haven't run yet, and 14 likely interview questions with two-sentence answers.

Check two numbers in your report.md before quoting them: best epoch = 1 and neutral recall = 0.012. That file isn't in the repo, so I couldn't confirm them.
