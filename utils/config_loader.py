from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config" / "project_config.yaml"
    config_path = Path(config_path)
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def fq(database: str, schema: str, name: str) -> str:
    return f"{database}.{schema}.{name}"
