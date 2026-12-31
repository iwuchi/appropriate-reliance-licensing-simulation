from __future__ import annotations
"""Load the project configuration."""
from pathlib import Path
import yaml


def load_config(path: str | Path = "config/default.yaml") -> dict:
    """Load YAML config into a plain Python dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
