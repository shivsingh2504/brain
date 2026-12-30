from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class TextDelta:
  """One visible piece of text from the local model."""
  text:str
  
@dataclass(frozen=True)
class StreamEnd:
  """End of generation and any usage data reported by the model runtime."""
  reason:str
  usage: dict[str,Any]
  
@dataclass(frozen=True)
class StepBoundary:
  """A completed reasoning step ready for scoring."""
  text:str
  boundary:str
  line_count : int
  
  