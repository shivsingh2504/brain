from __future__ import anntations
import torch
import torch.nn as nn
from pathlib import Path
from typing import Any
from collections.abc import Sequence
from brain.verifier.features import hash_features


FEATURE_VERSION = "tokens-1to3gram-crc32-v1"

