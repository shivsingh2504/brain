from __future__ import annotations
import json
import unicodedata
from collections.abc import Iterable
def normal_text(text:str)->str:
  return " ".join(unicodedata.normalize("NFKC",text).split())
