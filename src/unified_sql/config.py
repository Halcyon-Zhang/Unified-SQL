"""Configuration shared by the command line and inference client."""

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib
from urllib.parse import urlsplit


@dataclass(frozen=True)
class Config:
    model: str
    endpoints: tuple[str, ...]
    temperature: float
    top_p: float
    top_k: int
    max_output_tokens: int
    exploration_turns: int
    finalization_turns: int
    concurrency_per_endpoint: int
    request_timeout: float
    query_timeout: int
    retained_rows: int
    sqlite_workers: int
    record_thinking: bool


def load_config(path: Path) -> Config:
    with path.open("rb") as stream:
        source = tomllib.load(stream)
    model, run = source["model"], source["run"]
    override = os.environ.get("UNIFIED_SQL_ENDPOINTS")
    endpoints = tuple(
        x.strip().rstrip("/")
        for x in (override.split(",") if override else model["endpoints"])
        if x.strip()
    )
    if not endpoints or len(set(endpoints)) != len(endpoints):
        raise ValueError("Provide distinct OpenAI-compatible endpoints")
    for endpoint in endpoints:
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "Endpoints must be HTTP(S) URLs without embedded credentials"
            )
    config = Config(
        model=model["name"],
        endpoints=endpoints,
        temperature=float(model["temperature"]),
        top_p=float(model["top_p"]),
        top_k=int(model["top_k"]),
        max_output_tokens=int(model["max_output_tokens"]),
        **run,
    )
    if (
        min(
            config.exploration_turns,
            config.finalization_turns,
            config.concurrency_per_endpoint,
            config.sqlite_workers,
            config.max_output_tokens,
            config.query_timeout,
            config.request_timeout,
        )
        < 1
    ):
        raise ValueError("Budgets, concurrency and timeouts must be positive")
    if config.retained_rows < 30:
        raise ValueError("retained_rows must be at least 30")
    return config
