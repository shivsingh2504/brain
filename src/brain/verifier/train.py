"""Phase 2 entry point: train, calibrate, and evaluate the text-only step-risk verifier."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import random
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from brain.verifier.config import VerifierConfig, VerifierConfigError, load_config
from brain.verifier.data import SPLITS, DataError, SplitData, load_splits
from brain.verifier.metrics import (
    average_precision, best_f1_threshold, binary_summary, multiclass_report, problem_bootstrap, quantiles, roc_auc,
)
from brain.verifier.model import StepRiskModel, save_checkpoint
from brain.verifier.report import render_report


class RerunError(RuntimeError):
    """Test metrics already exist in the output directory."""


def _log(message: str) -> None:
    print(message, flush=True)


@torch.no_grad()
def predict(model: StepRiskModel, data: SplitData, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    risk, classes = [], []
    for start in range(0, data.n, batch_size):
        r, c = model(*data.batch(torch.arange(start, min(start + batch_size, data.n))))
        risk.append(r)
        classes.append(c)
    return torch.cat(risk), torch.cat(classes)


def train_model(cfg: VerifierConfig, splits: dict[str, SplitData]) -> tuple[StepRiskModel, list[dict[str, Any]], int]:
    train, val = splits["train"], splits["val_select"]
    model = StepRiskModel(cfg.num_buckets, cfg.embed_dim, cfg.hidden_dim, cfg.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    generator = torch.Generator().manual_seed(cfg.seed)
    val_labels = val.y_bin.int().tolist()
    best_ap, best_state, best_epoch, stale = -1.0, None, 0, 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        started, total = time.time(), 0.0
        order = torch.randperm(train.n, generator=generator)
        for start in range(0, train.n, cfg.batch_size):
            index = order[start:start + cfg.batch_size]
            risk, classes = model(*train.batch(index))
            loss = F.binary_cross_entropy_with_logits(risk, train.y_bin[index])
            loss = loss + cfg.aux_weight * F.cross_entropy(classes, train.y3[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        val_probs = torch.sigmoid(predict(model, val, cfg.batch_size)[0]).tolist()
        ap, auc = average_precision(val_probs, val_labels), roc_auc(val_probs, val_labels)
        history.append({"epoch": epoch, "train_loss": total / train.n, "val_select_auprc": ap,
                        "val_select_auroc": auc, "seconds": round(time.time() - started, 1)})
        _log(f"epoch {epoch}: train loss {total / train.n:.4f}, val_select AUPRC {ap:.4f}, AUROC {auc:.4f}")
        if ap > best_ap:
            best_ap, best_state, best_epoch, stale = ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp())


def fit_heuristic(train: SplitData) -> Callable[[SplitData], torch.Tensor]:
    """Logistic regression on step length, step position, and number count (Phase 0 baseline 2)."""
    mean, std = train.heuristics.mean(0), train.heuristics.std(0).clamp_min(1e-6)
    x = (train.heuristics - mean) / std
    weight, bias = torch.zeros(3, requires_grad=True), torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ weight + bias, train.y_bin)
        loss.backward()
        return loss

    optimizer.step(closure)
    w, b = weight.detach(), bias.detach()
    return lambda data: torch.sigmoid(((data.heuristics - mean) / std) @ w + b)


def run(cfg: VerifierConfig, force: bool = False) -> dict[str, Any]:
    metrics_path = cfg.output_dir / "metrics.json"
    if metrics_path.exists() and not force:
        raise RerunError(
            f"{metrics_path} exists. The test split is evaluated once per frozen configuration: use a new "
            "paths.output_dir for a changed configuration, or pass --force to overwrite on purpose."
        )
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)

    _log(f"Loading {cfg.steps_path}")
    splits, data_summary = load_splits(cfg.steps_path, cfg.manifest_path, cfg.num_buckets, cfg.max_features)
    for split in SPLITS:
        _log(f"{split}: {splits[split].n} labeled units")

    model, history, best_epoch = train_model(cfg, splits)

    calib = splits["val_calibrate"]
    calib_labels = calib.y_bin.int().tolist()
    calib_logits = predict(model, calib, cfg.batch_size)[0]
    temperature = fit_temperature(calib_logits, calib.y_bin)
    calib_probs = torch.sigmoid(calib_logits / temperature).tolist()
    threshold = best_f1_threshold(calib_probs, calib_labels)
    heuristic = fit_heuristic(splits["train"])
    heuristic_threshold = best_f1_threshold(heuristic(calib).tolist(), calib_labels)
    prior = float(splits["train"].y_bin.mean())

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(cfg.output_dir / "verifier.pt", model, max_features=cfg.max_features,
                    temperature=temperature, threshold=threshold)

    # Every choice above is frozen and saved. The test split is scored once, below.
    test = splits["test"]
    labels = test.y_bin.int().tolist()
    test_logits, test_class_logits = predict(model, test, cfg.batch_size)
    probs = torch.sigmoid(test_logits / temperature).tolist()
    raw_probs = torch.sigmoid(test_logits).tolist()
    heuristic_probs = heuristic(test).tolist()
    probs3 = torch.softmax(test_class_logits, dim=-1)
    true3, pred3 = test.y3.tolist(), probs3.argmax(dim=-1).tolist()
    phases = test.phase.tolist()
    groups: dict[str, list[int]] = {}
    for i, pid in enumerate(test.problems):
        groups.setdefault(pid, []).append(i)

    model_summary = binary_summary(probs, labels, threshold, cfg.ece_bins)
    bootstrap = (
        problem_bootstrap(list(groups.values()), probs, heuristic_probs, labels, cfg.bootstrap_resamples, cfg.seed)
        if cfg.bootstrap_resamples else None
    )
    test_results = {
        "constant_prior": binary_summary([prior] * len(labels), labels, None, cfg.ece_bins),
        "heuristic": binary_summary(heuristic_probs, labels, heuristic_threshold, cfg.ece_bins),
        "model": model_summary,
        "model_uncalibrated": binary_summary(raw_probs, labels, None, cfg.ece_bins, reliability=False),
        "three_class": multiclass_report(pred3, true3),
        "risk_by_true_class": {
            str(label): quantiles([p for p, t in zip(probs, true3) if t == label + 1]) for label in (-1, 0, 1)
        },
        "by_phase": {
            f"phase{phase}": binary_summary(
                [p for p, x in zip(probs, phases) if x == phase], [y for y, x in zip(labels, phases) if x == phase],
                threshold, cfg.ece_bins, reliability=False,
            )
            for phase in sorted(set(phases))
        },
        "bootstrap": bootstrap,
    }
    gates = {
        "test AUROC >= 0.80 (provisional)": model_summary["auroc"] >= 0.80,
        "test ECE <= 0.05 after calibration": model_summary["ece"] <= 0.05,
        "beats heuristic AUROC, 95% CI of difference above 0": (
            bootstrap["auroc_minus_heuristic"]["low"] > 0 if bootstrap and bootstrap["auroc_minus_heuristic"] else None
        ),
        "beats kNN baseline": None,
    }
    result = {
        "phase": "2-verifier",
        "input": "step text only; no problem text and no earlier steps",
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "data": data_summary,
        "training": {"history": history, "best_epoch": best_epoch, "selected_on": "val_select AUPRC"},
        "calibration": {
            "method": "temperature scaling on val_calibrate",
            "temperature": temperature,
            "threshold": threshold,
            "threshold_rule": "max F1 on val_calibrate after calibration",
            "train_prior": prior,
            "val_calibrate": binary_summary(calib_probs, calib_labels, threshold, cfg.ece_bins, reliability=False),
        },
        "test": test_results,
        "gates": gates,
    }

    with gzip.open(cfg.output_dir / "test_predictions.jsonl.gz", "wt", encoding="utf-8") as stream:
        p3 = probs3.tolist()
        for i in range(test.n):
            stream.write(json.dumps({
                "problem_id": test.problems[i], "phase": phases[i], "n_votes": int(test.n_votes[i]),
                "label3": true3[i] - 1, "risk": round(probs[i], 6), "p_minus1": round(p3[i][0], 6),
                "p_zero": round(p3[i][1], 6), "p_plus1": round(p3[i][2], 6), "heuristic_risk": round(heuristic_probs[i], 6),
            }) + "\n")
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (cfg.output_dir / "report.md").write_text(render_report(result), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train, calibrate, and evaluate the Phase 2 step-risk verifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/verifier.toml"))
    parser.add_argument("--force", action="store_true", help="Overwrite existing test metrics in paths.output_dir.")
    args = parser.parse_args(argv)
    try:
        result = run(load_config(args.config), force=args.force)
    except (VerifierConfigError, DataError, RerunError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    m = result["test"]["model"]
    print(f"Test AUROC {m['auroc']:.4f}, AUPRC {m['auprc']:.4f}, ECE {m['ece']:.4f}. "
          f"Report: {Path(result['config']['output_dir']) / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
