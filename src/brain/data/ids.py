"""Normalization and stable identifiers for dataset records."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable


def normal_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def prob_id(prob_text: str) -> str:
    return hashlib.sha256(normal_text(prob_text).encode("utf-8")).hexdigest()[:16]


def short_hash(*parts: object) -> str:
    payload = json.dumps(list(parts), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def sol_id(labeler: str, timestamp: str, pid: str) -> str:
    return short_hash(labeler, timestamp, pid)


def pref_hash(pid: str, path_text: Iterable[str]) -> str:
    return short_hash(pid, *(normal_text(text) for text in path_text))


def bucket(salt: str, pid: str, modu: int) -> int:
    return int(hashlib.sha256((salt + pid).encode("utf-8")).hexdigest(), 16) % modu
