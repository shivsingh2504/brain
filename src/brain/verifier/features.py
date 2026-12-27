import re
import zlib

from brain.data.ids import normal_text

_TOKEN = re.compile(r"\\[A-Za-z]+|[A-Za-z]+|\d+|[^\sA-Za-z\d]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")

def tokenize(text:str)->list[str]:
  return (token.lower() for token in _TOKEN.findall(normal_text(text)))

def hash_features(text:str,num_buc:int,max_feature:int)->list[int]:
  tokens = tokenize(text)
  grams = {tokens+ [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]+ [f"{a} {b} {c}" for a, b, c in zip(tokens, tokens[1:], tokens[2:])]}
  ids = [1 + zlib.crc32(gram.encode("utf-8")) % (num_buc- 1) for gram in grams[:max_feature]]
  return ids or [0]

def count_num(text:str)->int:
  return len(_NUMBER.findall(text))

