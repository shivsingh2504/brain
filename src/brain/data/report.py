"""Write compact data-quality reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = ["# Data quality report", "", "Counts", ""]
    for key, value in sorted(report.get("counts", {}).items()):
        lines.append(f"- **{key}:** {value}")
    lines.extend(["", "Checks", ""])
    for check in report.get("checks", []):
        lines.append(f"- {'PASS' if check.get('passed') else 'FAIL'} — {check.get('name')}: {check.get('detail')}")
    (out_dir / "data_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
