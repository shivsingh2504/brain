from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


class MonitorConfigError(ValueError):


@dataclass(frozen=True)
class MonitorConfig:
    ret_config: Path
    runs_dir: Path
    prov: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2-math:1.5b"
    temp: float = 0.0
    seed: int = 1234
    max_tokens: int = 1024
    num_ctx: int = 4096
    timeout_s: int = 120
    max_step_chars: int = 1500
    max_steps: int = 40
    map_enabled: bool = True

    def __post_init__(self) -> None:
        if self.prov not in {"ollama", "openai_compatible"}:
            raise MonitorConfigError("model.provider must be ollama or openai_compatible")
        parsed = urlparse(self.base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise MonitorConfigError("model.base_url must use local HTTP on this machine")
        if self.max_tokens < 1 or self.num_ctx < 1 or self.timeout_s < 1:
            raise MonitorConfigError("model token limits and timeout must be positive")
        if self.max_step_chars < 20 or self.max_steps < 1:
            raise MonitorConfigError("step limits must be positive")


def load_config(path: Path) -> MonitorConfig:
    try:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise MonitorConfigError(f"Cannot read config {path}: {exc}") from exc

    allowed = {
        "paths": {"retrieval_config", "runs_dir"},
        "model": {"provider", "base_url", "model", "temperature", "seed", "max_tokens", "num_ctx", "timeout_s"},
        "steps": {"max_step_chars", "max_steps"},
        "map": {"enabled"},
    }
    values: dict[str, object] = {}
    for table, entries in raw.items():
        if table not in allowed or not isinstance(entries, dict):
            raise MonitorConfigError(f"Unknown or invalid config table [{table}]")
        unknown = set(entries) - allowed[table]
        if unknown:
            raise MonitorConfigError(f"Unknown keys in [{table}]: {', '.join(sorted(unknown))}")
        values.update(entries)

    required = allowed["paths"] - values.keys()
    if required:
        raise MonitorConfigError(f"Missing path settings: {', '.join(sorted(required))}")

    values["retrieval_config"] = Path(values["retrieval_config"])
    values["runs_dir"] = Path(values["runs_dir"])
    return MonitorConfig(**values)