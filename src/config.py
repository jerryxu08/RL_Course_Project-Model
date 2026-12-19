"""Configuration helpers for the protocol skeleton.

Usage:
    from src.config import load_config
    cfg = load_config("configs/protocol.yaml")
    cfg = load_config()  # defaults only; no YAML needed

PyYAML is optional here: if it is not installed, the defaults are returned so
the CPU/mock tests still run.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "protocol": {
        "roles": ["A", "B"],
        "max_rounds": 2,
        "max_tokens": {
            "thinking": 768,
            "message": 512,
            "plan": 768,
            "confirm": 30,
            "confirm_reason": 128,
            "execute": 768,
        },
        "communication_budget": 400,
        "lambda_comm": 0.1,
        "total_token_budget": 3000,
        "parse_retries": 1,
        "output_format": "plain",
        "force_tag_prefix": True,
        "writer_rotation": "problem_round",
    },
    "decoding": {
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": 0,
    },
}


def _deep_update(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config and merge it over defaults.

    If ``path`` is None, or PyYAML is unavailable, return the defaults.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is None:
        return cfg

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    try:
        import yaml  # type: ignore
    except ImportError:
        # Keep the skeleton runnable in a bare Python environment.
        return cfg

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return _deep_update(cfg, data)
