"""Markdown report for a Phase 2 verifier run."""

from __future__ import annotations

from typing import Any


def _f(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}"


def _ci(entry: dict[str, Any] | None) -> str:
    return "n/a" if not entry else f"{_f(entry['low'])} to {_f(entry['high'])}"


def render_report(r: dict[str, Any]) -> str:
    t, d, c = r["test"], r["data"], r["calibration"]
    out = [
        "# Step-risk verifier report", "",
        "**The verifier reads step text only.** The prepared rows have a prefix hash but no prefix text, so the model "
        "never sees the problem or the earlier steps. Its score estimates how likely PRM800K labelers were to rate "
        "similar step text -1. It is not prefix-conditioned and says nothing about hallucination outside "
        "PRM800K-style math.", "",
        "## Test results", "",
        "The test split was scored once, after the model, temperature, and threshold were frozen.", "",
        "| Scorer | AUROC | AUPRC | Brier | Log loss | ECE | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in (
        ("Constant prior", "constant_prior"),
        ("Heuristic: length, position, numbers", "heuristic"),
        ("Verifier, calibrated", "model"),
        ("Verifier, uncalibrated", "model_uncalibrated"),
    ):
        m = t[key]
        out.append(
            f"| {name} | {_f(m['auroc'])} | {_f(m['auprc'])} | {_f(m['brier'])} | {_f(m['log_loss'])} | {_f(m['ece'])} "
            f"| {_f(m.get('precision'))} | {_f(m.get('recall'))} | {_f(m.get('f1'))} |"
        )
    m = t["model"]
    out += ["", f"Test units: {m['n']}, of which {m['positives']} are -1 (rate {_f(m['positive_rate'])}). "
                f"Threshold {_f(c['threshold'])}, chosen by max F1 on val_calibrate. Temperature {_f(c['temperature'])}, "
                "fitted on val_calibrate."]
    b = t["bootstrap"]
    if b:
        out += ["", f"Problem-level bootstrap 95% intervals: AUROC {_ci(b['auroc'])}; AUPRC {_ci(b['auprc'])}; "
                    f"AUROC minus heuristic {_ci(b['auroc_minus_heuristic'])}."]

    three = t["three_class"]
    out += ["", "## Three-class results (argmax of the 3-class head)", "",
            f"Accuracy {_f(three['accuracy'])}, macro-F1 {_f(three['macro_f1'])}.", "",
            "| True label | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for label, v in three["per_class"].items():
        out.append(f"| {label} | {_f(v['precision'])} | {_f(v['recall'])} | {_f(v['f1'])} | {v['support']} |")
    out += ["", "Confusion matrix (rows true -1, 0, +1; columns predicted -1, 0, +1): "
                f"{three['confusion']['rows_true_columns_predicted']}.", "",
            "| True label | Risk p10 | Risk median | Risk p90 | Mean risk | Units |", "|---|---:|---:|---:|---:|---:|"]
    for label, q in t["risk_by_true_class"].items():
        out.append(f"| {label} | {_f(q['p10'])} | {_f(q['p50'])} | {_f(q['p90'])} | {_f(q['mean'])} | {q['n']} |")
    out += ["", "Rating 0 counts as not -1 in the binary target. A low risk score does not mean a step is sound."]

    out += ["", "## Test results by PRM800K phase", "", "| Phase | Units | -1 rate | AUROC | AUPRC | ECE |", "|---|---:|---:|---:|---:|---:|"]
    for phase, v in t["by_phase"].items():
        out.append(f"| {phase} | {v['n']} | {_f(v['positive_rate'])} | {_f(v['auroc'])} | {_f(v['auprc'])} | {_f(v['ece'])} |")

    splits = list(d["units"])
    out += ["", "## Data", "",
            "| Split | Rows | Problems | Eligible rows | Labeled units | Units with 2+ votes | Non-unanimous | Ties dropped | -1 | 0 | +1 |",
            "|---|" + "---:|" * 10]
    for s in splits:
        u, labels = d["units"][s], d["units"][s]["labels"]
        eligible = sum(d["eligible_rows_by_split_label"].get(s, {}).values())
        out.append(
            f"| {s} | {d['rows_by_split'].get(s, 0)} | {d['problems_by_split'].get(s, 0)} | {eligible} | {u['kept']} "
            f"| {u['multi_vote']} | {u['non_unanimous']} | {u['ties_dropped']} | {labels.get('-1', 0)} | {labels.get('0', 0)} | {labels.get('1', 0)} |"
        )
    reasons = sorted({reason for by_reason in d["excluded_rows"].values() for reason in by_reason})
    all_splits = sorted(d["rows_by_split"])
    out += ["", "Rows excluded from targets:", "", "| Reason | " + " | ".join(all_splits) + " |", "|---|" + "---:|" * len(all_splits)]
    for reason in reasons:
        out.append(f"| {reason} | " + " | ".join(str(d["excluded_rows"].get(s, {}).get(reason, 0)) for s in all_splits) + " |")
    out += ["", f"Test units whose normalized step text also appears in train: {_f(d['test_units_with_text_in_train'])}. "
                "A text-only model can score these partly from memory.",
            "Units are rows sharing split, prefix hash, and normalized text; the majority label wins and ties are dropped. "
            "Phase 1 did not deduplicate, so quality-control repeats are merged here."]

    out += ["", "## Training", "", f"Best epoch {r['training']['best_epoch']}, selected by val_select AUPRC.", "",
            "| Epoch | Train loss | val_select AUPRC | val_select AUROC | Seconds |", "|---:|---:|---:|---:|---:|"]
    for h in r["training"]["history"]:
        out.append(f"| {h['epoch']} | {_f(h['train_loss'])} | {_f(h['val_select_auprc'])} | {_f(h['val_select_auroc'])} | {_f(h['seconds'])} |")

    out += ["", "## Phase 0 verifier gates", ""]
    out += [f"- {name}: {_f(value)}" for name, value in r["gates"].items()]
    return "\n".join(out) + "\n"
