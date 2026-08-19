"""Settings loader. Reads config/settings.yaml; values are [RULE]/[DEFAULT] as
annotated in that file."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


@lru_cache(maxsize=4)
def load_settings(path: str | None = None) -> dict:
    p = Path(path) if path else CONFIG_DIR / "settings.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def config_hash(settings: dict | None = None) -> str:
    s = settings if settings is not None else load_settings()
    return hashlib.sha256(json.dumps(s, sort_keys=True, default=str).encode()).hexdigest()[:16]
