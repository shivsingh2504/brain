"""Markdown report for a Phase 3 retrieval build."""

from __future__ import annotations

from typing import Any

from brain.verifier.report import _f


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _mb(value: int) -> str:
    return f"{value / 2**20:.1f} MB"


def render_report(r: dict[str, Any]) -> str:
    d, e, idx, b, m = r["data"], r["eval"], r["index"], r["build_seconds"], r["memory_bytes"]
    labels = d["index_labels"]
    out = [
        "# Reference retrieval and map report", "",
        f"**The index holds {idx['entries']} train reference steps and nothing from validation or test.** Each entry is "
        "one distinct normalized step text with the majority label of its eligible train rows. Vectors come from the "
        "frozen Phase 2 verifier's hidden layer, so neighbors are steps the verifier represents similarly. A small "
        "distance does not show that a step is correct, and the map never changes a risk score.", "",
        "## Index", "",
        f"Labels: -1 {labels['-1']}, 0 {labels['0']}, +1 {labels['+1']}. Train rows: {d['eligible_rows_by_split'].get('train', 0)} "
        f"eligible, {d['train_distinct_texts']} distinct texts; tied-label texts dropped: {d['index_ties_dropped']}. "
        f"{d['index_entries_from_2plus_rows']} entries merge 2+ rows, {d['index_entries_with_label_disagreement']} of "
        f"those with disagreeing labels, and {d['index_entries_in_2plus_problems']} occur in 2+ problems.", "",
        f"Dimension {idx['dim']}, {idx['n_lists']} IVF lists (sizes {idx['list_size']['min']} to {idx['list_size']['max']}, "
        f"median {idx['list_size']['median']:g}), {idx['zero_vectors']} zero vectors.", "",
        "## Exact vs approximate search", "",
        f"Queries: {e['queries']} distinct {e['query_split']} step texts, single-query latency on CPU. Recall@{e['k']} counts "
        f"an approximate result as found when it is at least as close as the exact {e['k']}th neighbor.", "",
        f"| Search | Recall@{e['k']} | p50 ms | p95 ms | Index memory | Build seconds |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Exact (brute force) | 1.000 | {_f(e['exact']['latency_ms']['p50'])} | {_f(e['exact']['latency_ms']['p95'])} "
        f"| {_mb(m['exact_index'])} | {_f(b['exact_index_total'])} |",
    ]
    for s in e["ivf_sweep"]:
        default = " (default)" if s["n_probe"] == e["default_n_probe"] else ""
        out.append(f"| IVF, n_probe {s['n_probe']}{default} | {_f(s['recall_at_k'])} | {_f(s['latency_ms']['p50'])} "
                   f"| {_f(s['latency_ms']['p95'])} | {_mb(m['ivf_index'])} | {_f(b['ivf_index_total'])} |")
    out += [
        "", f"Encoding one step adds p50 {_f(e['encode_latency_ms']['p50'])} ms, p95 {_f(e['encode_latency_ms']['p95'])} ms. "
        f"Build time splits into loading rows {_f(b['load_rows'])} s, encoding train {_f(b['encode_train'])} s, "
        f"IVF k-means and assignment {_f(b['ivf_kmeans_and_assign'])} s. "
        f"Process RSS after the build: {'n/a (psutil not installed)' if m['process_rss_mb'] is None else _f(m['process_rss_mb']) + ' MB'}.",
        "",
        "## Duplicate step text across splits", "",
        "Equal normalized texts get equal vectors, so the index keeps one entry per text. A query whose text is in the "
        "index finds that entry at distance 0, flagged same_text: the verifier saw that exact text in training, so the "
        "neighbor and the risk score partly repeat memory rather than generalize.", "",
        "| Split | Units | Units with text in train | Distinct texts | Distinct texts in train | Distinct texts in index |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, o in d["cross_split_text_overlap"].items():
        out.append(f"| {split} | {o['units']} | {_pct(o['units_with_text_in_train'])} | {o['distinct_texts']} "
                   f"| {_pct(o['distinct_texts_in_train'])} | {_pct(o['distinct_texts_in_index'])} |")
    out += [
        "", "Units use the Phase 2 definition (prefix hash plus normalized text), so the test row should match the Phase 2 "
        f"report. The test split contributes text sets to this table only. {_pct(e['queries_with_same_text_in_index'])} of "
        "the evaluation queries have their own text in the index.", "",
        "## Map", "",
        f"PCA fitted on {r['projection']['n_fit']} train vectors only; the two axes explain "
        f"{_pct(r['projection']['explained_variance_ratio'][0])} and {_pct(r['projection']['explained_variance_ratio'][1])} "
        "of their variance. New steps use the saved transform, which is exact and deterministic. Points close on the map "
        "can be far apart in the full space, so use the neighbor list, not the map, to judge similarity.", "",
        f"Checkpoint unchanged by this build (sha256 {r['provenance']['checkpoint_sha256'][:16]}): {_f(r['checkpoint_unchanged'])}.",
    ]
    return "\n".join(out) + "\n"
