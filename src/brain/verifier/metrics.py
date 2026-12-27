"""Evaluation metrics in plain Python, so every number can be checked by hand."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any


def _ranks(scores: Sequence[float]) -> list[float]:
    """1-based ranks; tied scores share their average rank."""
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    rank_sum = sum(rank for rank, y in zip(_ranks(scores), labels) if y)
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Area under the precision-recall curve as a step function; tied scores enter together."""
    positives = sum(labels)
    if positives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    previous_recall = total = 0.0
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            if labels[order[j]]:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / positives
        total += (recall - previous_recall) * tp / (tp + fp)
        previous_recall = recall
        i = j
    return total


def brier(probs: Sequence[float], labels: Sequence[int]) -> float | None:
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels) if labels else None


def log_loss(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-7) -> float | None:
    if not labels:
        return None
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, eps), 1 - eps)
        total -= math.log(p) if y else math.log(1 - p)
    return total / len(labels)


def calibration_bins(probs: Sequence[float], labels: Sequence[int], bins: int) -> tuple[float | None, list[dict[str, Any]]]:
    """Expected calibration error over equal-mass bins, plus each bin's mean probability and -1 rate."""
    n = len(labels)
    if n == 0:
        return None, []
    order = sorted(range(n), key=probs.__getitem__)
    ece, out = 0.0, []
    for b in range(bins):
        chunk = order[b * n // bins:(b + 1) * n // bins]
        if not chunk:
            continue
        mean_prob = sum(probs[i] for i in chunk) / len(chunk)
        rate = sum(labels[i] for i in chunk) / len(chunk)
        ece += abs(mean_prob - rate) * len(chunk) / n
        out.append({"mean_prob": round(mean_prob, 6), "positive_rate": round(rate, 6), "count": len(chunk)})
    return ece, out


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def operating_point(probs: Sequence[float], labels: Sequence[int], threshold: float) -> dict[str, Any]:
    tp = sum(1 for p, y in zip(probs, labels) if p >= threshold and y)
    fp = sum(1 for p, y in zip(probs, labels) if p >= threshold and not y)
    fn = sum(1 for p, y in zip(probs, labels) if p < threshold and y)
    tn = len(labels) - tp - fp - fn
    precision, recall, f1 = _prf(tp, fp, fn)
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_f1_threshold(probs: Sequence[float], labels: Sequence[int]) -> float:
    """The score at which predicting -1 for p >= score maximizes F1."""
    positives = sum(labels)
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    tp = fp = 0
    best_f1, best_threshold = -1.0, 0.5
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and probs[order[j]] == probs[order[i]]:
            if labels[order[j]]:
                tp += 1
            else:
                fp += 1
            j += 1
        f1 = 2 * tp / (2 * tp + fp + (positives - tp)) if positives else 0.0
        if f1 > best_f1:
            best_f1, best_threshold = f1, probs[order[i]]
        i = j
    return best_threshold


def binary_summary(
    probs: Sequence[float], labels: Sequence[int], threshold: float | None, bins: int, reliability: bool = True
) -> dict[str, Any]:
    n, positives = len(labels), sum(labels)
    ece, bins_out = calibration_bins(probs, labels, bins)
    out: dict[str, Any] = {
        "n": n,
        "positives": positives,
        "positive_rate": positives / n if n else None,
        "auroc": roc_auc(probs, labels),
        "auprc": average_precision(probs, labels),
        "brier": brier(probs, labels),
        "log_loss": log_loss(probs, labels),
        "ece": ece,
    }
    if reliability:
        out["reliability"] = bins_out
    if threshold is not None:
        out.update(operating_point(probs, labels, threshold))
    return out


def multiclass_report(pred: Sequence[int], true: Sequence[int], names: Sequence[int] = (-1, 0, 1)) -> dict[str, Any]:
    """Class indices in pred and true; rows of the confusion matrix are true classes."""
    k = len(names)
    matrix = [[0] * k for _ in range(k)]
    for p, t in zip(pred, true):
        matrix[t][p] += 1
    per_class = {}
    for c in range(k):
        tp = matrix[c][c]
        fp = sum(matrix[r][c] for r in range(k)) - tp
        fn = sum(matrix[c]) - tp
        precision, recall, f1 = _prf(tp, fp, fn)
        per_class[str(names[c])] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(matrix[c])}
    total = sum(map(sum, matrix))
    return {
        "accuracy": sum(matrix[c][c] for c in range(k)) / total if total else None,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / k,
        "per_class": per_class,
        "confusion": {"labels": list(names), "rows_true_columns_predicted": matrix},
    }


def quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def quantiles(values: Sequence[float]) -> dict[str, float | None]:
    return {
        "p10": quantile(values, 0.1), "p50": quantile(values, 0.5), "p90": quantile(values, 0.9),
        "mean": sum(values) / len(values) if values else None, "n": len(values),
    }


def problem_bootstrap(
    groups: list[list[int]], probs: Sequence[float], baseline_probs: Sequence[float], labels: Sequence[int],
    resamples: int, seed: int,
) -> dict[str, dict[str, Any] | None]:
    """95% percentile intervals from resampling problems with replacement (Phase 0, Section 6.4)."""
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {"auroc": [], "auprc": [], "auroc_minus_heuristic": []}
    k = len(groups)
    for _ in range(resamples):
        idx = [i for _ in range(k) for i in groups[rng.randrange(k)]]
        y = [labels[i] for i in idx]
        p = [probs[i] for i in idx]
        auc = roc_auc(p, y)
        base = roc_auc([baseline_probs[i] for i in idx], y)
        if auc is None or base is None:
            continue
        draws["auroc"].append(auc)
        draws["auprc"].append(average_precision(p, y))
        draws["auroc_minus_heuristic"].append(auc - base)
    return {
        name: {"low": quantile(values, 0.025), "high": quantile(values, 0.975), "resamples": len(values)} if values else None
        for name, values in draws.items()
    }
