"""Deterministic hashed n-gram features for the PyTorch step verifier."""

from __future__ import annotations

import re
import zlib

from brain.data.ids import normal_text

_TOKEN = re.compile(r"\\[A-Za-z]+|[A-Za-z]+|\d+|[^\sA-Za-z\d]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN.findall(normal_text(text))]


def hash_features(text: str, num_buckets: int, max_features: int) -> list[int]:
    if num_buckets < 2 or max_features < 1:
        raise ValueError("num_buckets must be >= 2 and max_features must be positive")
    tokens = tokenize(text)
    grams = tokens[:]
    grams.extend(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
    grams.extend(f"{a} {b} {c}" for a, b, c in zip(tokens, tokens[1:], tokens[2:]))
    # Keep first occurrence order deterministic while removing repeated grams.
    unique = list(dict.fromkeys(grams))[:max_features]
    return [1 + zlib.crc32(gram.encode("utf-8")) % (num_buckets - 1) for gram in unique] or [0]


def count_num(text: str) -> int:
    return len(_NUMBER.findall(text))


# Compatibility names used by the earlier Phase 2 modules.
count_number = count_num
hashed_features = hash_features
