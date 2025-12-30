from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def _repo_root() -> Path:
    """Return repository root assuming this file lives in <root>/src."""
    return Path(__file__).resolve().parents[1]


def default_config_path() -> Path:
    """Resolve config path.

    Order:
      1) $KBQA_CONFIG if set
      2) <repo>/config.json if exists
      3) <repo>/config.example.json
    """
    env_path = os.environ.get("KBQA_CONFIG")
    if env_path:
        return Path(env_path).expanduser().resolve()

    root = _repo_root()
    p = root / "config.json"
    if p.exists():
        return p
    return root / "config.example.json"


def load_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Load JSON config.

    If path is None, uses default_config_path().
    """
    cfg_path = Path(path).expanduser().resolve() if path else default_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found at: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def cfg_get(cfg: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Get a nested value from config using a dotted key.

    Example: cfg_get(cfg, "generation.temperature", 0.2)
    """
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
