from __future__ import annaotations
import json
import time
from collections.abc import Iterator
from typing import Any
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen
from brain.monitor.protocol import StreamEnd,TextDelta

