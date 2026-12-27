from __future__ import annotations
import gzip
import json
import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from brain.data.ids import normal_text
from brain.verifier.features import count_num, hash_features


SPLITS = ("train", "val_select", "val_calibrate", "test")
LABELS = (-1, 0, 1)
REQUIRED_FIELDS = (
    "problem_id", "split", "text", "label3", "risk_target", "exclusion_reason", "prefix_hash", "phase", "step_index",
)
